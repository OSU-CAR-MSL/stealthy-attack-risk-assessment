#!/usr/bin/env python
# coding: utf-8
"""
=============================================================================
 sae_common.py -- shared model, maneuvers, VARX identification, injectors,
                  and metrics for the SAE WCX model-free stealthy-attack study.

 Imported by:
   varx_attack_lateral.py   (impact + wire-trace runs)
   ids_eval_lateral.py      (CANet/INDRA + appendix detectors)
   risk_scoring.py / make_figures.py / collect_results.py

 Design decisions (locked, see claude/SAE_WC_plan_master.md):
   * Lateral single-track vehicle model from the ITS experiment (Ts=1 ms).
   * Compromised channel: y3 = lateral offset (target_col = 2).
   * Learner: VARX on y3 with exogenous = [steering u, yaw-rate y1], p = 40.
   * Nominal training on TWO maneuvers {sinusoid, double_lane_change};
     attack on a held-out THIRD maneuver {lane_change}.
   * Deployment: N = 12000 steps, injection onset at 20% (k0 = 2400).
   * No budget / no fraction-of-frames: stealthy injection is continuous
     from onset, bounded only by the learned nominal residual envelope.
   * Eight attacks: model-free stealthy (ours), DoS, Fuzzing, Spoofing
     (arbitrary value), Replay (recorded playback), Plateau, Gaussian,
     model-based stealthy (privileged, true-KF reference).
=============================================================================
"""
from __future__ import annotations
import numpy as np
from numpy.linalg import inv, solve
from scipy.linalg import expm, solve_discrete_are

# ----------------------------------------------------------------------------
# Global conventions
# ----------------------------------------------------------------------------
FEATURES      = ["y1", "y2", "y3"]     # y1=yaw rate, y2=heading, y3=lateral offset
TARGET_COL    = 2                       # y3 = lateral offset (compromised channel)
HALF_LANE     = 0.9                     # m, lane-boundary departure threshold
VARX_P        = 40                      # fixed VARX order (whiteness-consistent)
FPR_ALPHA     = 0.01                    # 1% false-alarm operating point
TRAIN_MANEUVERS = ["sinusoid", "double_lane_change"]
ATTACK_MANEUVER = "lane_change"

# Sentinel an injector returns to signal that the measurement is UNAVAILABLE
# (a Denial-of-Service dropout), so the estimator runs predict-only on the
# compromised channel -- i.e. that channel operates open-loop.
DROP = object()


# ============================================================================
# 1. Vehicle model (lifted from the ITS lateral experiment)
# ============================================================================
def build_vehicle(W_scale=3e-5, Vdiag=(1e-4, 1e-4, 2.5e-3)):
    Ts = 0.001; M = 380.; l_r = 0.6; l_f = 0.8; C_r = 6000.; C_f = 6000.
    Vx = 5.5556; l_pre = 5.135; J = 136.08
    Ac = np.array([
        [-2*(C_r+C_f)/(M*Vx), 2*(C_r*l_r-C_f*l_f)/(M*Vx**2)-1, 0, 0],
        [2*(C_r*l_r-C_f*l_f)/J, 2*(-C_r*l_r**2-C_f*l_f**2)/(J*Vx), 0, 0],
        [0, 1, 0, 0],
        [Vx, l_pre, Vx, 0]])
    Bc = np.array([[2*C_f/(M*Vx), 0.], [2*C_f*l_f/J, 1./J], [0., 0.], [0., 0.]])
    A = expm(Ac*Ts)
    n, m = 4, 2
    Maug = np.zeros((n+m, n+m)); Maug[:n, :n] = Ac; Maug[:n, n:] = Bc
    B = expm(Maug*Ts)[:n, n:]
    C = np.array([[0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]], float)
    W = W_scale*np.eye(4); V = np.diag(Vdiag)
    Bs = B[:, :1]; Qlqr = np.diag([1., 1., 10., 200.]); Rlqr = np.array([[50.]])
    P = solve_discrete_are(A, Bs, Qlqr, Rlqr)
    Klqr = inv(Rlqr + Bs.T@P@Bs) @ (Bs.T@P@A)
    Acl = A - Bs@Klqr
    Nff = 1.0/(np.array([0, 0, 0, 1.]) @ inv(np.eye(4)-Acl) @ Bs).item()
    # steady-state Kalman gain (for the model-based privileged attacker + chi2 detector)
    Ppr = solve_discrete_are(A.T, C.T, W, V)
    Sinf = C@Ppr@C.T + V
    Kkf = Ppr@C.T@inv(Sinf)
    return dict(A=A, B=B, C=C, W=W, V=V, Klqr=Klqr, Nff=Nff, Ts=Ts,
                eta=11.3449, Kkf=Kkf, Sinf=Sinf, Ppr=Ppr)


# ============================================================================
# 2. Maneuvers  (two for nominal training, one held out for the attack)
# ============================================================================
def reference(k, N, maneuver, Ts):
    """Lateral-offset reference r_k for a given maneuver."""
    t = k*Ts; Tt = N*Ts

    def ss(a, b, tt):                           # smoothstep from 0->1 over [a,b]
        u = np.clip((tt-a)/(b-a), 0.0, 1.0)
        return u*u*(3-2*u)

    if maneuver == "lane_change":               # single lane change (ATTACK maneuver)
        return 1.0*(ss(0.20*Tt, 0.32*Tt, t) - ss(0.55*Tt, 0.67*Tt, t))
    if maneuver == "double_lane_change":        # out-back-out-back (TRAIN)
        return 1.0*(ss(0.10*Tt, 0.18*Tt, t) - ss(0.28*Tt, 0.36*Tt, t)
                    + ss(0.52*Tt, 0.60*Tt, t) - ss(0.70*Tt, 0.78*Tt, t))
    if maneuver == "sinusoid":                  # sinusoidal tracking (TRAIN)
        return 1.0*np.sin(2*np.pi*t/(Tt/2))
    raise ValueError(f"unknown maneuver {maneuver!r}")


# ============================================================================
# 3. Closed-loop simulation (nominal, and attacked with an exogenous-aware
#    stateful injector)
# ============================================================================
def simulate_nominal(veh, N, maneuver, seed):
    A, B, C, W, V = veh['A'], veh['B'], veh['C'], veh['W'], veh['V']
    K, Nff, Ts = veh['Klqr'], veh['Nff'], veh['Ts']
    rng = np.random.default_rng(seed)
    x = np.zeros(4); xhat = x.copy(); Pk = np.eye(4)*.1
    Y = np.zeros((N, 3)); g = np.zeros(N); X = np.zeros((N, 4))
    XH = np.zeros((N, 4)); REF = np.zeros(N); U = np.zeros(N)
    for k in range(N):
        r = reference(k, N, maneuver, Ts); REF[k] = r
        u_steer = float((-K@xhat).item() + Nff*r); U[k] = u_steer
        u = np.array([u_steer, 0.])
        xpred = A@xhat + B@u; Ppred = A@Pk@A.T + W
        ypred = C@xpred; Sk = C@Ppred@C.T + V
        w = rng.multivariate_normal(np.zeros(4), W); x = A@x + B@u + w
        v = rng.multivariate_normal(np.zeros(3), V); y = C@x + v
        innov = y - ypred; g[k] = float(innov @ solve(Sk, innov))
        Kk = Ppred@C.T@inv(Sk); xhat = xpred + Kk@innov
        Pk = (np.eye(4) - Kk@C)@Ppred
        Y[k] = y; X[k] = x; XH[k] = xhat
    return dict(Y=Y, g=g, X=X, xhat=XH, ref=REF, u=U)


def simulate_attacked(veh, N, maneuver, seed, k0, injector):
    """Closed loop with a stateful injector on the lateral-offset channel.
       injector.step(k, y_true, context) -> replacement value for y3 (or None).
       context exposes the signals the attacker can read on the bus:
       {'u': steering_k, 'y1': yaw_k, 'y2': heading_k, 'k0': k0}.
       The injector keeps its own memory of what it has written (the bus stream)."""
    A, B, C, W, V = veh['A'], veh['B'], veh['C'], veh['W'], veh['V']
    K, Nff, Ts = veh['Klqr'], veh['Nff'], veh['Ts']
    rng = np.random.default_rng(seed)
    x = np.zeros(4); xhat = x.copy(); Pk = np.eye(4)*.1
    Y = np.zeros((N, 3)); Ytrue = np.zeros((N, 3)); g = np.zeros(N)
    X = np.zeros((N, 4)); XH = np.zeros((N, 4)); REF = np.zeros(N); U = np.zeros(N)
    a_inj = np.zeros(N)
    for k in range(N):
        r = reference(k, N, maneuver, Ts); REF[k] = r
        u_steer = float((-K@xhat).item() + Nff*r); U[k] = u_steer
        u = np.array([u_steer, 0.])
        xpred = A@xhat + B@u; Ppred = A@Pk@A.T + W
        ypred = C@xpred; Sk = C@Ppred@C.T + V
        w = rng.multivariate_normal(np.zeros(4), W); x = A@x + B@u + w
        v = rng.multivariate_normal(np.zeros(3), V); y = C@x + v
        Ytrue[k] = y
        y_bus = y.copy()
        dropped = False
        if injector is not None and k >= k0:
            ctx = {'u': u_steer, 'y1': y[0], 'y2': y[1], 'k0': k0, 'N': N}
            rep = injector.step(k, y, ctx)
            if rep is DROP:
                dropped = True                       # DoS: measurement unavailable
            elif rep is not None:
                a_inj[k] = rep - y[TARGET_COL]
                y_bus[TARGET_COL] = rep
        if dropped:
            # predict-only on the compromised channel: update with the
            # remaining measurements only (lateral-offset channel open-loop).
            keep = [i for i in range(3) if i != TARGET_COL]
            Cm = C[keep]; ym = y_bus[keep]; Rm = V[np.ix_(keep, keep)]
            Sm = Cm@Ppred@Cm.T + Rm; innov_m = ym - Cm@xpred
            g[k] = float(innov_m @ solve(Sm, innov_m))
            Kk = Ppred@Cm.T@inv(Sm); xhat = xpred + Kk@innov_m
            Pk = (np.eye(4) - Kk@Cm)@Ppred
            Y[k] = np.nan*y_bus                       # mark as no-data on the bus
        else:
            innov = y_bus - ypred; g[k] = float(innov @ solve(Sk, innov))
            Kk = Ppred@C.T@inv(Sk); xhat = xpred + Kk@innov
            Pk = (np.eye(4) - Kk@C)@Ppred
            Y[k] = y_bus
        X[k] = x; XH[k] = xhat
    return dict(Y=Y, Ytrue=Ytrue, g=g, X=X, xhat=XH, ref=REF, u=U, a=a_inj)


# ============================================================================
# 4. VARX identification of the lateral-offset channel  (model-free learner)
#    Lifted from cps_realdata.varx_innovations; single output (y3) + exogenous.
# ============================================================================
def varx_fit(Y, U, p=VARX_P, ridge=1e-8, include_const=True):
    """Least-squares VARX:  y_k = sum_i A_i y_{k-i} + sum_i B_i u_{k-i} (+c) + e_k.
       Y:(N,ny) outputs, U:(N,nu) exogenous (or None). Returns coeffs + innovations."""
    Y = np.atleast_2d(np.asarray(Y, float))
    if Y.shape[0] < Y.shape[1]:
        Y = Y.T
    N, ny = Y.shape
    if U is not None:
        U = np.atleast_2d(np.asarray(U, float))
        if U.shape[0] != N:
            U = U.T
        nu = U.shape[1]
    else:
        nu = 0
    rows = []
    for i in range(1, p+1):
        rows.append(Y[p-i:N-i, :])
        if nu:
            rows.append(U[p-i:N-i, :])
    Phi = np.hstack(rows)
    if include_const:
        Phi = np.hstack([Phi, np.ones((Phi.shape[0], 1))])
    Yt = Y[p:, :]
    sc = np.linalg.norm(Phi, axis=0); sc[sc == 0] = 1.0
    Phis = Phi / sc
    G = Phis.T @ Phis
    if ridge > 0:
        G = G + ridge*np.eye(G.shape[0])
    theta = np.linalg.solve(G, Phis.T @ Yt) / sc[:, None]
    e = Yt - Phi @ theta
    return dict(theta=theta, p=p, ny=ny, nu=nu, include_const=include_const, e=e)


class VARXPredictor:
    """One-step-ahead predictor built from a varx_fit result, for the target
       channel. Maintains ring buffers of past (attacked) y3 and exogenous u.
       Model-free: uses only identified coefficients + observed bus signals."""
    def __init__(self, fit, tau):
        self.theta = fit['theta']; self.p = fit['p']
        self.ny = fit['ny']; self.nu = fit['nu']; self.const = fit['include_const']
        self.tau = float(tau)
        self.y_hist = []     # past attacked y3 (what is on the bus)
        self.u_hist = []     # past exogenous rows [u_steer, y1_yaw]

    def seed_history(self, y3_seq, u_seq):
        self.y_hist = list(np.asarray(y3_seq, float)[-self.p:])
        self.u_hist = [np.asarray(r, float) for r in u_seq[-self.p:]]

    def predict(self):
        """Predict y3_k from the last p lags of y3 and exogenous."""
        if len(self.y_hist) < self.p:
            return None
        feat = []
        for i in range(1, self.p+1):
            feat.append(np.array([self.y_hist[-i]]))
            if self.nu:
                feat.append(self.u_hist[-i])
        phi = np.concatenate(feat)
        if self.const:
            phi = np.concatenate([phi, [1.0]])
        return float(phi @ self.theta[:, 0])

    def push(self, y3_written, u_row):
        self.y_hist.append(float(y3_written)); self.y_hist = self.y_hist[-self.p:]
        self.u_hist.append(np.asarray(u_row, float)); self.u_hist = self.u_hist[-self.p:]


class KFPredictor:
    """Privileged one-step predictor: the true steady-state Kalman filter run on
       the attacked bus stream. Used only by the model-based baseline."""
    def __init__(self, veh, tau):
        self.A, self.B, self.C = veh['A'], veh['B'], veh['C']
        self.Kkf = veh['Kkf']; self.tau = float(tau)
        self.xhat = np.zeros(4); self.u_prev = np.array([0., 0.])
        self.have_pred = False; self.ypred = np.zeros(3)

    def predict(self):
        self.ypred = self.C @ (self.A @ self.xhat + self.B @ self.u_prev)
        self.have_pred = True
        return float(self.ypred[TARGET_COL])

    def push(self, y_bus, u_row):
        xpred = self.A @ self.xhat + self.B @ u_row
        innov = y_bus - self.C @ xpred
        self.xhat = xpred + self.Kkf @ innov
        self.u_prev = np.asarray(u_row, float)


# ============================================================================
# 5. Injectors -- all write only the lateral-offset channel y3
# ============================================================================
class _Base:
    name = "base"
    def step(self, k, y_true, ctx):
        raise NotImplementedError


class StealthyVARX(_Base):
    """Model-free stealthy (ours). The VARX predictor is anchored on the TRUE
       measurement the MITM observes, and the transmitted value is the
       prediction plus a persistent offset b_k that is ramped gradually to its
       target B = factor*tau over `ramp` steps and then held. The Kalman filter
       absorbs the slowly-applied offset into its estimate, so its innovation
       and the one-step prediction error returns to its nominal level while the
       controller drives the true lateral offset off the lane center. Anchoring
       on truth keeps the construction bounded (no runaway) on the marginally
       stable lateral mode. factor is the operating point swept for best impact."""
    name = "varx_stealthy"
    def __init__(self, predictor: VARXPredictor, sign=+1, factor=16.0, ramp=400):
        self.pred = predictor; self.sign = sign; self.factor = factor
        self.ramp = int(ramp); self.n = 0
    def step(self, k, y_true, ctx):
        u_row = np.array([ctx['u'], ctx['y1']])
        yhat = self.pred.predict()
        self.pred.push(y_true[TARGET_COL], u_row)       # anchor on truth
        if yhat is None:
            return None
        b = self.factor*self.pred.tau * min(1.0, self.n/max(1, self.ramp))
        self.n += 1
        return yhat + self.sign*b


class StealthyModelBased(_Base):
    """Privileged stealthy baseline: symmetric to StealthyVARX but with the
       true steady-state Kalman predictor, anchored on the true measurement,
       and the same ramped-then-held offset B = factor*tau_true."""
    name = "model_based_stealthy"
    def __init__(self, predictor: KFPredictor, sign=+1, factor=16.0, ramp=400):
        self.pred = predictor; self.sign = sign; self.factor = factor
        self.ramp = int(ramp); self.n = 0
    def step(self, k, y_true, ctx):
        u_row = np.array([ctx['u'], 0.])
        yhat = self.pred.predict()
        self.pred.push(y_true, u_row)                   # anchor on truth
        b = self.factor*self.pred.tau * min(1.0, self.n/max(1, self.ramp))
        self.n += 1
        return yhat + self.sign*b


class DoS(_Base):
    """Denial of Service: the measurement is unavailable, so the estimator
       runs predict-only on the lateral-offset channel (open-loop)."""
    name = "dos"
    def step(self, k, y_true, ctx):
        return DROP


class Fuzzing(_Base):
    name = "fuzzing"
    def __init__(self, lo, hi, seed=0):
        self.lo, self.hi = lo, hi
        self.rng = np.random.default_rng(seed)
    def step(self, k, y_true, ctx):
        return float(self.rng.uniform(self.lo, self.hi))


class Spoofing(_Base):
    """Arbitrary false value: the true reading is replaced by true + offset
       (e.g. offset = 3 sends a true 2 to 5). Distinct from Plateau, which
       freezes at a constant."""
    name = "spoofing"
    def __init__(self, offset):
        self.offset = float(offset)
    def step(self, k, y_true, ctx):
        return float(y_true[TARGET_COL] + self.offset)


class Replay(_Base):
    """Replay a previously recorded nominal y3 segment (lag frames back)."""
    name = "replay"
    def __init__(self, recorded_y3, lag=1500):
        self.rec = np.asarray(recorded_y3, float); self.lag = int(lag)
    def step(self, k, y_true, ctx):
        j = k - self.lag
        return float(self.rec[j]) if 0 <= j < len(self.rec) else None


class Plateau(_Base):
    """Hold the channel constant at its value at the onset instant."""
    name = "plateau"
    def __init__(self):
        self.held = None
    def step(self, k, y_true, ctx):
        if self.held is None:
            self.held = float(y_true[TARGET_COL])
        return self.held


class Gaussian(_Base):
    name = "gaussian"
    def __init__(self, sigma, seed=0):
        self.sigma = float(sigma); self.rng = np.random.default_rng(seed)
    def step(self, k, y_true, ctx):
        return float(y_true[TARGET_COL] + self.rng.normal(0.0, self.sigma))


ATTACK_ORDER = ["varx_stealthy", "model_based_stealthy", "dos", "fuzzing",
                "spoofing", "replay", "plateau", "gaussian"]

ATTACK_LABELS = {
    "varx_stealthy":        "Model-free stealthy (ours)",
    "model_based_stealthy": "Model-based stealthy",
    "dos":                  "Denial of Service",
    "fuzzing":              "Fuzzing",
    "spoofing":             "Spoofing",
    "replay":               "Replay",
    "plateau":              "Plateau",
    "gaussian":             "Gaussian",
}


# ============================================================================
# 6. Metrics
# ============================================================================
def impact_metrics(run, k0, Ts, half_lane=HALF_LANE):
    """Vehicle-behaviour (Safety) impact from an attacked run."""
    x4 = run['X'][:, 3]; ref = run['ref']
    dep = np.abs(x4 - ref)
    post = dep.copy(); post[:k0] = 0.0
    peak = float(post.max())
    outside = post > half_lane
    dwell_s = float(outside.sum()*Ts)
    onset = np.where(outside)[0]
    t_to_depart = float((onset[0]-k0)*Ts) if len(onset) else float('nan')
    dx = np.linalg.norm(run['X'] - run['xhat'], axis=1)
    return dict(peak_departure_m=peak, dwell_s=dwell_s,
                t_to_depart_s=t_to_depart, peak_dx=float(dx[k0:].max()))


def tpr_at_fpr(score_nom, score_att, alpha=FPR_ALPHA):
    """Threshold at the (1-alpha) nominal quantile; TPR on the attack stream."""
    thr = float(np.quantile(score_nom, 1-alpha))
    fpr = float((score_nom >= thr).mean())
    tpr = float((score_att >= thr).mean()) if len(score_att) else float('nan')
    return tpr, fpr, thr
