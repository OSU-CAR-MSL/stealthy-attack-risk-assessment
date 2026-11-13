#!/usr/bin/env python
# coding: utf-8
"""
=============================================================================
 ids_eval_lateral.py   (faithful multi-signal CANet / INDRA)
 ---------------------------------------------------------------------------
 Stage 2: train the in-vehicle IDSs on NOMINAL traffic of the two training
 maneuvers, then evaluate detection of every attack mounted on the held-out
 maneuver, selecting each attack's best-impact operating point.

 IMPORTANT (fidelity to the original papers):
   CANet [Hanselmann et al., 2020] and INDRA [Kukkala et al., 2020] are
   MULTI-SIGNAL RECONSTRUCTION AUTOENCODERS: they ingest ALL signals of a
   message and reconstruct them jointly, detecting an attack on one signal via
   the broken cross-signal dependency. A single-signal next-step predictor is
   the weak "Predictive Baseline" those papers show FAILING on plateau/replay/
   spoofing. This script implements the faithful multi-signal versions:

     CANet : LSTM(f) -> joint latent (bottleneck) -> FC decoder -> reconstruct
             the current f-signal message.                    (StandardScaler)
     INDRA : Linear(f,128) -> GRU(128,64) -> GRU(64,128) -> Linear(128,f),
             a recurrent autoencoder reconstructing the window.(MinMax 0-1)
   Anomaly score = MIS = max over signals of the per-signal reconstruction
   squared error (INDRA's message intrusion score), thresholded at 1% nominal
   false-alarm. Appendix detectors (NeuroCAN, DL-LSTM, DL-CNNLSTM) are further
   multi-signal reconstruction models.

 Also reported: ChiSq (classical residual monitor g_k) and Liveness
 (availability / missing-message monitor, for DoS).

 Produces:
   results/ids_results.csv       TPR@1%FPR, AUROC, AUPRC, delay  (Table T1)
   results/operating_points.csv  selected strength + impact per attack
   results/ids_tpr_matrix.csv    IDS x attack TPR matrix

 Usage (OSC):
   python ids_eval_lateral.py --out_dir results --ids_epochs 30 --full_detectors
=============================================================================
"""
from __future__ import annotations
import argparse, csv
from pathlib import Path
import numpy as np

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader
from sklearn.preprocessing import StandardScaler, MinMaxScaler

import sae_common as S
from varx_attack_lateral import (fit_varx_on_nominal, true_innovation_envelope,
                                 build_injector, DEFAULT_STRENGTH, SWEEP_FACTORS)

SEQ_LEN = 50
F_SIG = 3                      # signals per message: y1 (yaw rate), y2 (heading), y3 (lateral offset)


# ===========================================================================
#  Faithful multi-signal reconstruction detectors
#  mode "current": model(X)->(B,f) reconstructs the current (last) message
#  mode "window" : model(X)->(B,L,f) reconstructs the whole subsequence
# ===========================================================================
class CANet(nn.Module):
    """Per-ID LSTM -> joint latent (bottleneck) -> FC autoencoder -> reconstruct
       all f signals of the current message. Single message ID with f signals."""
    def __init__(self, f=F_SIG, h=64, z=4):
        super().__init__()
        self.lstm = nn.LSTM(f, h, batch_first=True)
        self.enc = nn.Linear(h, z)
        self.dec = nn.Sequential(nn.Linear(z, h), nn.ELU(),
                                 nn.Linear(h, max(4, h // 2)), nn.ELU(),
                                 nn.Linear(max(4, h // 2), f))
        self.mode = "current"
    def forward(self, x):                         # x: (B,L,f)
        o, _ = self.lstm(x)
        return self.dec(self.enc(o[:, -1, :]))    # (B,f)


class INDRA(nn.Module):
    """Recurrent autoencoder: Linear(f,128) -> GRU(128,64) -> GRU(64,128) ->
       Linear(128,f). Reconstructs the subsequence (message context vector)."""
    def __init__(self, f=F_SIG, h1=128, h2=64):
        super().__init__()
        self.el = nn.Linear(f, h1)
        self.enc = nn.GRU(h1, h2, batch_first=True)
        self.dec = nn.GRU(h2, h1, batch_first=True)
        self.ol = nn.Linear(h1, f)
        self.mode = "window"
    def forward(self, x):                         # x: (B,L,f)
        L = x.size(1)
        z = torch.tanh(self.el(x))
        _, h = self.enc(z)                        # message context vector
        ctx = h[-1].unsqueeze(1).repeat(1, L, 1)
        d, _ = self.dec(ctx)
        return self.ol(d)                         # (B,L,f)


class NeuroCAN(nn.Module):
    """Embedding + LSTM + sigmoid reconstruction of all f signals (appendix)."""
    def __init__(self, f=F_SIG, d=16, h=32):
        super().__init__()
        self.embed = nn.Sequential(nn.Linear(f, d), nn.Sigmoid())
        self.lstm = nn.LSTM(d, h, batch_first=True)
        self.out = nn.Sequential(nn.Linear(h, f), nn.Sigmoid())
        self.mode = "current"
    def forward(self, x):
        h, _ = self.lstm(self.embed(x)); return self.out(h[:, -1, :])


class DeepCAV_LSTM(nn.Module):
    def __init__(self, f=F_SIG, h=32):
        super().__init__(); self.lstm = nn.LSTM(f, h, batch_first=True); self.fc = nn.Linear(h, f); self.mode = "current"
    def forward(self, x):
        o, _ = self.lstm(x); return self.fc(o[:, -1, :])


class DeepCAV_CNNLSTM(nn.Module):
    def __init__(self, f=F_SIG, h=32, cc=8, k=5):
        super().__init__()
        self.conv = nn.Conv1d(1, cc, k, padding=k // 2)
        self.lstm = nn.LSTM(f * cc, h, batch_first=True)
        self.fc1 = nn.Linear(h, 16); self.fc2 = nn.Linear(16, f); self.relu = nn.ReLU(); self.mode = "current"
    def forward(self, x):
        B, T, d = x.shape
        zz = self.relu(self.conv(x.reshape(B * T, 1, d))).reshape(B, T, -1)
        o, _ = self.lstm(zz); return self.fc2(self.relu(self.fc1(o[:, -1, :])))


# ----------------------------- windowing -----------------------------------
def make_windows(arr, seq_len, stride=1):
    Xs, I = [], []
    for t in range(seq_len, len(arr), stride):
        Xs.append(arr[t - seq_len:t]); I.append(t)
    return np.asarray(Xs, np.float32), np.asarray(I)


def train_ae(model, X, device, epochs, patience, bs=256, lr=1e-3, tag=""):
    """Reconstruction training. Target is the window (mode 'window') or the
       current message (mode 'current', the last step of the window)."""
    model.to(device); opt = torch.optim.Adam(model.parameters(), lr=lr); lf = nn.L1Loss()
    Xt = torch.from_numpy(X)
    ntr = int(0.8 * len(Xt))
    tr = DataLoader(TensorDataset(Xt[:ntr]), batch_size=bs, shuffle=True)
    va = DataLoader(TensorDataset(Xt[ntr:]), batch_size=bs)
    best = float("inf"); bad = 0; best_sd = None
    for ep in range(1, epochs + 1):
        model.train()
        for (xb,) in tr:
            xb = xb.to(device); opt.zero_grad()
            out = model(xb)
            tgt = xb if model.mode == "window" else xb[:, -1, :]
            lf(out, tgt).backward(); opt.step()
        model.eval(); vs = n = 0
        with torch.no_grad():
            for (xv,) in va:
                xv = xv.to(device); out = model(xv)
                tgt = xv if model.mode == "window" else xv[:, -1, :]
                vs += lf(out, tgt).item() * len(xv); n += len(xv)
        vl = vs / max(n, 1)
        if vl < best - 1e-9:
            best = vl; bad = 0; best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    if best_sd:
        model.load_state_dict(best_sd)
    return model


@torch.no_grad()
def score_ae(model, Yraw, scaler, device):
    """MIS = max over signals of the per-signal reconstruction squared error on
       the current (last) sample."""
    z = scaler.transform(Yraw).astype(np.float32)
    X, I = make_windows(z, SEQ_LEN, 1)
    outs = []
    for i in range(0, len(X), 512):
        outs.append(model(torch.from_numpy(X[i:i + 512]).to(device)).cpu().numpy())
    R = np.concatenate(outs, 0)
    rec_last = R[:, -1, :] if model.mode == "window" else R
    true_last = X[:, -1, :]
    err = (rec_last - true_last) ** 2
    return err.max(1), I                           # max over signals


def det_metrics(s_nom, s_att, I_att, k0, Ts, alpha=S.FPR_ALPHA):
    from sklearn.metrics import roc_auc_score, average_precision_score
    thr = float(np.quantile(s_nom, 1 - alpha))
    mask = I_att >= k0; sa = s_att[mask]; ia = I_att[mask]
    fpr = float((s_nom >= thr).mean()); tpr = float((sa >= thr).mean()) if len(sa) else float("nan")
    y = np.concatenate([np.zeros(len(s_nom)), np.ones(len(sa))]); sc = np.concatenate([s_nom, sa])
    auroc = float(roc_auc_score(y, sc)) if len(sa) else float("nan")
    auprc = float(average_precision_score(y, sc)) if len(sa) else float("nan")
    fired = np.where(sa >= thr)[0]; delay = float((ia[fired[0]] - k0) * Ts) if len(fired) else float("nan")
    return dict(TPR=tpr, FPR=fpr, AUROC=auroc, AUPRC=auprc, delay_s=delay)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", default="results")
    ap.add_argument("--n_train", type=int, default=40000)
    ap.add_argument("--n_dep", type=int, default=12000)
    ap.add_argument("--k0_frac", type=float, default=0.20)
    ap.add_argument("--p", type=int, default=S.VARX_P)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--dep_seed", type=int, default=7)
    ap.add_argument("--ids_epochs", type=int, default=30)
    ap.add_argument("--patience", type=int, default=6)
    ap.add_argument("--det_margin", type=float, default=0.02)
    ap.add_argument("--full_detectors", action="store_true")
    a = ap.parse_args()
    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    veh = S.build_vehicle(); Ts = veh["Ts"]; k0 = int(a.k0_frac * a.n_dep)
    print(f"device={device}  k0={k0}  (faithful multi-signal CANet/INDRA)")

    # attacker's VARX for the stealthy injectors
    fit, tau_v = fit_varx_on_nominal(veh, a.p, a.seed, a.n_train)
    tau_m = true_innovation_envelope(veh, a.seed, a.n_train)

    # nominal training data (all 3 signals), two maneuvers
    Ytr = np.vstack([S.simulate_nominal(veh, a.n_train, m, seed=a.seed)["Y"] for m in S.TRAIN_MANEUVERS])
    sc_std = StandardScaler().fit(Ytr)
    sc_mm01 = MinMaxScaler((0, 1)).fit(Ytr)

    def train_windows(scaler):
        z = scaler.transform(Ytr).astype(np.float32)
        return make_windows(z, SEQ_LEN, 5)[0]

    print("training multi-signal reconstruction detectors on 2-maneuver nominal ...")
    specs = {}   # name -> (model, scaler)
    specs["CANet"] = (train_ae(CANet(), train_windows(sc_std), device, a.ids_epochs, a.patience, tag="CANet"), sc_std)
    specs["INDRA"] = (train_ae(INDRA(), train_windows(sc_mm01), device, a.ids_epochs, a.patience, tag="INDRA"), sc_mm01)
    if a.full_detectors:
        specs["NeuroCAN"] = (train_ae(NeuroCAN(), train_windows(sc_mm01), device, a.ids_epochs, a.patience, tag="NeuroCAN"), sc_mm01)
        specs["DL LSTM"] = (train_ae(DeepCAV_LSTM(), train_windows(sc_std), device, a.ids_epochs, a.patience, tag="DL-LSTM"), sc_std)
        specs["DL CNNLSTM"] = (train_ae(DeepCAV_CNNLSTM(), train_windows(sc_std), device, a.ids_epochs, a.patience, tag="DL-CNNLSTM"), sc_std)

    # nominal attack-maneuver stream for FPR calibration
    rn_nom = S.simulate_nominal(veh, a.n_dep, S.ATTACK_MANEUVER, seed=a.dep_seed)
    nom_scores = {nm: score_ae(m, rn_nom["Y"], s, device)[0] for nm, (m, s) in specs.items()}
    g_nom = rn_nom["g"]; g_thr = float(np.quantile(g_nom, 1 - S.FPR_ALPHA))

    def ffill(Y):
        Y = Y.copy()
        for j in range(Y.shape[1]):
            col = Y[:, j]; last = 0.0
            for i in range(len(col)):
                if np.isnan(col[i]): col[i] = last
                else: last = col[i]
        return Y

    def chi_metrics(run):
        g_att = run["g"][k0:]
        fpr = float((g_nom >= g_thr).mean()); tpr = float((g_att >= g_thr).mean())
        fired = np.where(g_att >= g_thr)[0]; delay = float(fired[0] * Ts) if len(fired) else float("nan")
        return dict(TPR=tpr, FPR=fpr, AUROC=float("nan"), AUPRC=float("nan"), delay_s=delay)

    def liveness_metrics(run):
        miss = np.isnan(run["Y"][:, S.TARGET_COL])
        tpr = float(miss[k0:].mean()); fpr = float(miss[:k0].mean())
        fired = np.where(miss[k0:])[0]; delay = float(fired[0] * Ts) if len(fired) else float("nan")
        return dict(TPR=tpr, FPR=fpr, AUROC=float("nan"), AUPRC=float("nan"), delay_s=delay)

    def eval_run(run):
        res = {}
        Yc = ffill(run["Y"]) if np.isnan(run["Y"]).any() else run["Y"]
        for nm, (m, s) in specs.items():
            s_att, I_att = score_ae(m, Yc, s, device)
            res[nm] = det_metrics(nom_scores[nm], s_att, I_att, k0, Ts)
        res["ChiSq"] = chi_metrics(run)
        res["Liveness"] = liveness_metrics(run)
        return res

    print("selecting operating points and scoring ...")
    rows, op_rows, tpr_mat = [], [], {}
    for name in S.ATTACK_ORDER:
        candidates = SWEEP_FACTORS if name in ("varx_stealthy", "model_based_stealthy") else [DEFAULT_STRENGTH.get(name, 0.0)]
        best = None
        for strength in candidates:
            rn = S.simulate_nominal(veh, a.n_dep, S.ATTACK_MANEUVER, seed=a.dep_seed)
            signs = [+1, -1] if name in ("varx_stealthy", "model_based_stealthy") else [+1]
            for sgn in signs:
                ij = build_injector(name, veh, fit, tau_v, tau_m, strength, rn, k0, sign=sgn)
                run = S.simulate_attacked(veh, a.n_dep, S.ATTACK_MANEUVER, a.dep_seed, k0, ij)
                m = S.impact_metrics(run, k0, Ts); det = eval_run(run)
                stealthy = max(det["CANet"]["TPR"], det["INDRA"]["TPR"]) <= S.FPR_ALPHA + a.det_margin
                key = (stealthy, m["peak_departure_m"])
                if best is None or key > best[0]:
                    best = (key, strength, sgn, m, det)
        _, strength, sgn, m, det = best
        op_rows.append(dict(attack=name, label=S.ATTACK_LABELS[name], strength=strength, sign=sgn, **m))
        for nm in list(specs) + ["ChiSq", "Liveness"]:
            rows.append(dict(IDS=nm, attack=name, label=S.ATTACK_LABELS[name], strength=strength,
                             **det[nm], peak_departure_m=m["peak_departure_m"], dwell_s=m["dwell_s"]))
            tpr_mat.setdefault(nm, {})[name] = det[nm]["TPR"]
        print(f"  {name:22s} strength={strength:<6} peak={m['peak_departure_m']:7.3f} m  "
              f"CANet TPR={det['CANet']['TPR']:.3f}  INDRA TPR={det['INDRA']['TPR']:.3f}")

    with open(out / "ids_results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    with open(out / "operating_points.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(op_rows[0].keys())); w.writeheader(); w.writerows(op_rows)
    with open(out / "ids_tpr_matrix.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["IDS"] + S.ATTACK_ORDER)
        for nm in list(specs) + ["ChiSq", "Liveness"]:
            w.writerow([nm] + [f"{tpr_mat[nm][c]:.3f}" for c in S.ATTACK_ORDER])
    print("->", out / "ids_results.csv")


if __name__ == "__main__":
    main()
