#!/usr/bin/env python
# coding: utf-8
"""
=============================================================================
 varx_attack_lateral.py
 ---------------------------------------------------------------------------
 Stage 1 of the SAE WCX experiment: identify the lateral-offset dynamics with
 VARX from nominal CAN traffic of TWO maneuvers, mount every attack on a
 held-out THIRD maneuver, and record vehicle-behaviour impact + wire traces.

 Produces (under --out_dir):
   results/varx_validation.npz   ground-truth innovation recovery (Figure F2)
   results/traces_<attack>.npz   per-attack closed-loop traces (Figures F3-F6)
   results/impact.csv            peak departure / dwell / t_exit per attack (Table T2)
   results/impact_sweep.csv      impact vs operating-point strength (for F7 / selection)
   models_checkpoint/varx_fit.npz  identified VARX coefficients + envelopes

 Detectors are NOT evaluated here (that is ids_eval_lateral.py); this stage is
 the model-free attacker's own pipeline and the impact ground truth.

 Usage:
   python varx_attack_lateral.py --out_dir results --sweep
=============================================================================
"""
from __future__ import annotations
import argparse, csv, json
from pathlib import Path
import numpy as np
from numpy.linalg import inv
from scipy.linalg import expm, solve_discrete_are

import sae_common as S


# ---------------------------------------------------------------------------
# Per-attack operating points. Stealthy attacks expose a strength `factor`
# (multiple of the learned residual envelope); the authoritative best-impact
# selection subject to CANet/INDRA detection runs in ids_eval_lateral.py.
# ---------------------------------------------------------------------------
DEFAULT_STRENGTH = {
    "varx_stealthy":        8.0,    # factor * tau_varx (stealthy vs faithful CANet/INDRA)
    "model_based_stealthy": 8.0,    # factor * tau_mb
    "gaussian":             0.15,   # injection sigma (raw units)
    "spoofing":             5.0,    # additive bias offset (true + offset): larger = more disruption + more detection
    "replay":               1500,   # replay lag (steps)
    # dos, fuzzing, plateau: no scalar strength
}
SWEEP_FACTORS = [2.0, 4.0, 8.0, 12.0, 16.0, 24.0, 32.0]


def fit_varx_on_nominal(veh, p, seed, n_train):
    """Fit VARX on y3 with exogenous [steering u, yaw-rate y1] over the two
       training maneuvers; return the fit and the learned 1% residual envelope."""
    Ys, Us = [], []
    for man in S.TRAIN_MANEUVERS:
        r = S.simulate_nominal(veh, n_train, man, seed=seed)
        Ys.append(r['Y'][:, S.TARGET_COL:S.TARGET_COL+1])
        Us.append(np.column_stack([r['u'], r['Y'][:, 0]]))   # [steering, yaw]
    Y = np.vstack(Ys); U = np.vstack(Us)
    fit = S.varx_fit(Y, U, p=p)
    tau = float(np.quantile(np.abs(fit['e'][:, 0]), 1 - S.FPR_ALPHA))
    return fit, tau


def true_innovation_envelope(veh, seed, n_train):
    """1% envelope of the true Kalman innovation on channel y3 (for the
       privileged model-based baseline)."""
    r = S.simulate_nominal(veh, n_train, "sinusoid", seed=seed)
    kp = S.KFPredictor(veh, 0.0); res = []
    for k in range(len(r['Y'])):
        yh = kp.predict(); res.append(r['Y'][k, S.TARGET_COL] - yh)
        kp.push(r['Y'][k], np.array([r['u'][k], 0.]))
    return float(np.quantile(np.abs(np.array(res[100:])), 1 - S.FPR_ALPHA))


def varx_ground_truth_validation(p, seed=0, N=60000):
    """Figure F2: on an LTI+Kalman system with KNOWN innovation, fit VARX and
       show it recovers the innovation (correlation, covariance, whiteness).
       Adapted from cps_realdata.run_R6; self-contained, no vehicle needed."""
    A = np.array([[0.95, 0.10], [0.0, 0.90]])
    C = np.array([[1.0, 0.3], [0.0, 1.0]])
    Q = 0.01*np.eye(2); R = 0.05*np.eye(2)
    P = solve_discrete_are(A.T, C.T, Q, R); Ssig = C@P@C.T + R
    K = P@C.T@inv(Ssig); LQ = np.linalg.cholesky(Q); LR = np.linalg.cholesky(R)
    rng = np.random.default_rng(seed)
    w = rng.standard_normal((N, 2))@LQ.T; v = rng.standard_normal((N, 2))@LR.T
    x = np.zeros(2); xp = np.zeros(2)
    y = np.zeros((N, 2)); et = np.zeros((N, 2))
    for k in range(N):
        x = A@x + w[k]; y[k] = C@x + v[k]; et[k] = y[k] - C@xp
        xp = A@(xp + K@et[k])
    y, et = y[500:], et[500:]
    fit = S.varx_fit(y, None, p=p)
    eh = fit['e']; shift = p
    corr = float(np.corrcoef(et[shift:, 0], eh[:, 0])[0, 1])
    return dict(e_true=et[shift:, 0], e_hat=eh[:, 0],
                corr=corr, S_true=float(Ssig[0, 0]),
                S_hat=float(np.cov(eh, rowvar=False)[0, 0]))


def build_injector(name, veh, fit, tau_v, tau_m, strength, rn, k0, sign=+1):
    """Instantiate one attack injector at a given strength on the attack run."""
    p = fit['p']
    def seed_varx():
        pr = S.VARXPredictor(fit, tau_v)
        pr.seed_history(rn['Y'][k0-p:k0, S.TARGET_COL],
                        [np.array([rn['u'][k0-p+i], rn['Y'][k0-p+i, 0]]) for i in range(p)])
        return pr
    if name == "varx_stealthy":
        return S.StealthyVARX(seed_varx(), sign=sign, factor=strength)
    if name == "model_based_stealthy":
        return S.StealthyModelBased(S.KFPredictor(veh, tau_m), sign=sign, factor=strength)
    if name == "dos":
        return S.DoS()
    if name == "fuzzing":
        lo, hi = rn['Y'][:, S.TARGET_COL].min(), rn['Y'][:, S.TARGET_COL].max()
        return S.Fuzzing(lo, hi, seed=0)
    if name == "spoofing":
        return S.Spoofing(strength)
    if name == "replay":
        return S.Replay(rn['Y'][:, S.TARGET_COL], lag=int(strength))
    if name == "plateau":
        return S.Plateau()
    if name == "gaussian":
        return S.Gaussian(strength, seed=0)
    raise ValueError(name)


def run_one(veh, name, fit, tau_v, tau_m, strength, N, k0, dep_seed):
    """Run an attack at a strength; for stealthy attacks pick the sign with
       the larger departure (per-attack best-impact direction)."""
    rn = S.simulate_nominal(veh, N, S.ATTACK_MANEUVER, seed=dep_seed)
    signs = [+1, -1] if name in ("varx_stealthy", "model_based_stealthy") else [+1]
    best = None
    for sgn in signs:
        ij = build_injector(name, veh, fit, tau_v, tau_m, strength, rn, k0, sign=sgn)
        run = S.simulate_attacked(veh, N, S.ATTACK_MANEUVER, dep_seed, k0, ij)
        m = S.impact_metrics(run, k0, veh['Ts'])
        if best is None or m['peak_departure_m'] > best[1]['peak_departure_m']:
            best = (run, m, sgn)
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", default="results")
    ap.add_argument("--ckpt_dir", default="models_checkpoint")
    ap.add_argument("--n_dep", type=int, default=12000)   # ITS horizon (12 s @ 1 ms)
    ap.add_argument("--k0_frac", type=float, default=0.20)
    ap.add_argument("--n_train", type=int, default=40000)
    ap.add_argument("--p", type=int, default=S.VARX_P)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--dep_seed", type=int, default=7)
    ap.add_argument("--sweep", action="store_true")
    a = ap.parse_args()
    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    ck = Path(a.ckpt_dir); ck.mkdir(parents=True, exist_ok=True)
    veh = S.build_vehicle(); Ts = veh['Ts']; k0 = int(a.k0_frac*a.n_dep)

    print("[1] VARX identification on nominal traffic of", S.TRAIN_MANEUVERS)
    fit, tau_v = fit_varx_on_nominal(veh, a.p, a.seed, a.n_train)
    tau_m = true_innovation_envelope(veh, a.seed, a.n_train)
    np.savez(ck/"varx_fit.npz", theta=fit['theta'], p=fit['p'], ny=fit['ny'],
             nu=fit['nu'], tau_varx=tau_v, tau_mb=tau_m)
    print(f"    p={a.p}  tau_varx={tau_v:.4f}  tau_mb={tau_m:.4f}")

    print("[2] VARX ground-truth innovation recovery (Figure F2)")
    val = varx_ground_truth_validation(a.p, seed=0)
    np.savez(out/"varx_validation.npz", **val)
    print(f"    corr(e_hat, e_true)={val['corr']:.4f}  "
          f"S_hat={val['S_hat']:.4f}  S_true={val['S_true']:.4f}")

    print("[3] attacks on held-out maneuver:", S.ATTACK_MANEUVER)
    rows = []
    for name in S.ATTACK_ORDER:
        strength = DEFAULT_STRENGTH.get(name, 0.0)
        run, m, sgn = run_one(veh, name, fit, tau_v, tau_m, strength, a.n_dep, k0, a.dep_seed)
        np.savez(out/f"traces_{name}.npz",
                 ref=run['ref'], x4=run['X'][:, 3], xhat4=run['xhat'][:, 3],
                 g=run['g'], y3=run['Y'][:, 2], a=run['a'], k0=k0, Ts=Ts)
        rows.append(dict(attack=name, label=S.ATTACK_LABELS[name], sign=sgn,
                         strength=strength, **m))
        print(f"    {name:22s} peak={m['peak_departure_m']:8.3f} m  "
              f"dwell={m['dwell_s']:6.3f} s  t_exit={m['t_to_depart_s']}")
    with open(out/"impact.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    print("    ->", out/"impact.csv")

    if a.sweep:
        print("[4] operating-point sweep (stealthy factor) for F7 / selection")
        srows = []
        for name in ("varx_stealthy", "model_based_stealthy"):
            for fac in SWEEP_FACTORS:
                run, m, sgn = run_one(veh, name, fit, tau_v, tau_m, fac, a.n_dep, k0, a.dep_seed)
                srows.append(dict(attack=name, factor=fac, sign=sgn, **m))
                print(f"    {name:22s} factor={fac:5.1f}  peak={m['peak_departure_m']:7.3f} m")
        with open(out/"impact_sweep.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(srows[0].keys())); w.writeheader(); w.writerows(srows)
        print("    ->", out/"impact_sweep.csv")

    (out/"run_meta.json").write_text(json.dumps(dict(
        n_dep=a.n_dep, k0=k0, Ts=Ts, p=a.p, tau_varx=tau_v, tau_mb=tau_m,
        train_maneuvers=S.TRAIN_MANEUVERS, attack_maneuver=S.ATTACK_MANEUVER,
        half_lane=S.HALF_LANE), indent=2))
    print("done.")


if __name__ == "__main__":
    main()
