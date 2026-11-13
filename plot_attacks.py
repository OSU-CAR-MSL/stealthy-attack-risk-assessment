#!/usr/bin/env python
# coding: utf-8
"""
=============================================================================
 plot_attacks.py  --  per-attack, per-seed diagnostic plots.

 Run this in the folder that holds results_seed0 ... results_seed4 (the same
 folder as sae_common.py). For every attack in every seed it writes a 4-panel
 diagnostic figure, plus two per-seed summaries, into:

     figures/seed<k>/<attack>.png          one per attack
     figures/seed<k>/_summary_departure.png bar of peak departure (all attacks)
     figures/seed<k>/_summary_tpr.png       TPR heatmap (if ids_results.csv present)

 Each attack figure shows:
   (top-left)  lateral offset: reference, TRUE path, ESTIMATED path, lane
               corridor, attack onset, lane-departure shaded;
   (top-right) the injected signal a_k on the lateral-offset channel (or a
               "channel dropped / open-loop" note for DoS);
   (bot-left)  the residual-monitor statistic g_k vs its threshold eta;
   (bot-right) departure |x4 - ref| vs the 0.9 m corridor, with peak/dwell.

 No arguments needed:   python plot_attacks.py
 Options:  --results_glob "results_seed*"   --fig_dir figures   --eta 11.3449
=============================================================================
"""
from __future__ import annotations
import argparse, csv, glob, os
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ---- labels / constants: use sae_common if importable, else fall back -------
HALF_LANE = 0.9
ETA_DEFAULT = 11.3449
ATTACK_ORDER = ["varx_stealthy", "model_based_stealthy", "dos", "fuzzing",
                "spoofing", "replay", "plateau", "gaussian"]
ATTACK_LABELS = {
    "varx_stealthy": "Model-free stealthy (ours)",
    "model_based_stealthy": "Model-based stealthy",
    "dos": "Denial of Service", "fuzzing": "Fuzzing", "spoofing": "Spoofing",
    "replay": "Replay", "plateau": "Plateau", "gaussian": "Gaussian",
}
try:
    import sae_common as S                                   # same folder
    HALF_LANE = S.HALF_LANE
    ATTACK_ORDER = S.ATTACK_ORDER
    ATTACK_LABELS = S.ATTACK_LABELS
except Exception:
    pass


def load_trace(path):
    d = np.load(path, allow_pickle=False)
    return dict(ref=d["ref"], x4=d["x4"], xhat4=d["xhat4"], g=d["g"],
                y3=d["y3"], a=d["a"], k0=int(d["k0"]), Ts=float(d["Ts"]))


def metrics(tr, eta=ETA_DEFAULT):
    x4, ref, k0, Ts = tr["x4"], tr["ref"], tr["k0"], tr["Ts"]
    dep = np.abs(x4 - ref); post = dep.copy(); post[:k0] = 0.0
    peak = float(post.max())
    outside = post > HALF_LANE
    dwell = float(outside.sum() * Ts)
    onset = np.where(outside)[0]
    t_exit = float((onset[0] - k0) * Ts) if len(onset) else float("nan")
    g = tr["g"][k0:]; g = g[~np.isnan(g)]
    return dict(peak=peak, dwell=dwell, t_exit=t_exit,
                g_frac=float((g > eta).mean()) if len(g) else float("nan"),
                g_max=float(g.max()) if len(g) else float("nan"))


def plot_attack(atk, tr, eta, outpath):
    k0, Ts = tr["k0"], tr["Ts"]
    N = len(tr["x4"]); t = np.arange(N) * Ts; t0 = k0 * Ts
    ref, x4, xhat4 = tr["ref"], tr["x4"], tr["xhat4"]
    dep = np.abs(x4 - ref)
    m = metrics(tr, eta)
    is_dos = bool(np.isnan(tr["y3"]).any())

    fig, ax = plt.subplots(2, 2, figsize=(12, 7))
    lab = ATTACK_LABELS.get(atk, atk)
    fig.suptitle(
        f"{lab}   |   peak departure {m['peak']:.2f} m, "
        f"dwell {m['dwell']:.2f} s, "
        f"t_exit {('%.2f s' % m['t_exit']) if m['t_exit']==m['t_exit'] else '--'}, "
        f"g_k>eta {100*m['g_frac']:.1f}%", fontsize=12)

    # (0,0) lateral offset: true vs estimated vs reference
    a0 = ax[0, 0]
    a0.fill_between(t, ref - HALF_LANE, ref + HALF_LANE, color="tab:green",
                    alpha=0.12, label=f"lane corridor (±{HALF_LANE} m)")
    a0.plot(t, ref, "k--", lw=1, label="reference")
    a0.plot(t, x4, color="tab:red", lw=0.9, label="true $x_4$")
    a0.plot(t, xhat4, color="tab:orange", lw=0.9, label=r"estimated $\hat{x}_4$")
    dep_out = dep.copy(); mask = (dep > HALF_LANE) & (np.arange(N) >= k0)
    if mask.any():
        a0.fill_between(t, x4, ref, where=mask, color="red", alpha=0.25,
                        interpolate=True, label="lane departure")
    a0.axvline(t0, color="r", ls=":", label="attack onset")
    a0.set_xlabel("time [s]"); a0.set_ylabel("lateral offset [m]")
    a0.set_title("Lateral offset: true vs estimated"); a0.legend(fontsize=7, ncol=2)

    # (0,1) injected signal on the channel
    a1 = ax[0, 1]
    if is_dos:
        a1.text(0.5, 0.5, "measurement dropped\n(channel open-loop)",
                ha="center", va="center", transform=a1.transAxes, fontsize=12,
                color="tab:gray")
        a1.set_xlim(t[0], t[-1]); a1.axvline(t0, color="r", ls=":")
    else:
        a1.plot(t, tr["a"], color="tab:purple", lw=0.6, label=r"injected $a_k$ on $y_3$")
        a1.axvline(t0, color="r", ls=":", label="attack onset")
        a1.legend(fontsize=8)
    a1.set_xlabel("time [s]"); a1.set_ylabel(r"$a_k$ [m]")
    a1.set_title("Injected corruption on the lateral-offset channel")

    # (1,0) residual-monitor statistic g_k
    a2 = ax[1, 0]
    a2.plot(t, tr["g"], lw=0.5, color="tab:blue", label=r"$g_k$")
    a2.axhline(eta, color="r", ls="--", label=r"$\eta$ (1% FA)")
    a2.axvline(t0, color="r", ls=":", label="attack onset")
    # cap y so a huge conspicuous spike doesn't hide the nominal band
    gpost = tr["g"][~np.isnan(tr["g"])]
    ytop = max(eta * 3, float(np.percentile(gpost, 99.5))) if len(gpost) else eta * 3
    a2.set_ylim(0, ytop)
    a2.set_xlabel("time [s]"); a2.set_ylabel(r"$g_k$")
    a2.set_title("Residual-monitor statistic"); a2.legend(fontsize=8)

    # (1,1) departure magnitude
    a3 = ax[1, 1]
    a3.plot(t, dep, lw=0.8, color="tab:red", label=r"$|x_4-\mathrm{ref}|$")
    a3.axhline(HALF_LANE, color="k", ls="--", label=f"corridor {HALF_LANE} m")
    a3.axvline(t0, color="r", ls=":", label="attack onset")
    a3.set_xlabel("time [s]"); a3.set_ylabel("departure [m]")
    a3.set_title("Lane departure"); a3.legend(fontsize=8)

    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(outpath, dpi=130, bbox_inches="tight")
    plt.close(fig)


def summary_departure(seeddir, traces, outpath):
    atks = [a for a in ATTACK_ORDER if a in traces]
    peaks = [metrics(traces[a])["peak"] for a in atks]
    labels = [ATTACK_LABELS.get(a, a) for a in atks]
    fig, ax = plt.subplots(figsize=(9, 4))
    bars = ax.bar(range(len(atks)), np.maximum(peaks, 1e-3))
    for b, a in zip(bars, atks):
        b.set_color("tab:red" if a == "varx_stealthy" else "tab:blue")
    ax.axhline(HALF_LANE, color="k", ls="--", lw=1, label=f"corridor {HALF_LANE} m")
    ax.set_yscale("log"); ax.set_ylabel("peak departure [m] (log)")
    ax.set_xticks(range(len(atks))); ax.set_xticklabels(labels, rotation=35, ha="right", fontsize=8)
    ax.set_title("Peak lateral departure per attack"); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(outpath, dpi=130, bbox_inches="tight"); plt.close(fig)


def summary_tpr(seeddir, outpath):
    p = Path(seeddir) / "ids_results.csv"
    if not p.exists():
        return False
    rows = list(csv.DictReader(open(p)))
    ids_order, atk_order, M = [], [], {}
    for r in rows:
        ids, atk = r["IDS"], r["attack"]
        if ids not in ids_order:
            ids_order.append(ids)
        if atk not in atk_order:
            atk_order.append(atk)
        try:
            M[(ids, atk)] = float(r["TPR"])
        except (ValueError, KeyError):
            M[(ids, atk)] = np.nan
    atk_order = [a for a in ATTACK_ORDER if a in atk_order] or atk_order
    Z = np.array([[M.get((i, a), np.nan) for a in atk_order] for i in ids_order])
    fig, ax = plt.subplots(figsize=(1.2 + 1.1 * len(atk_order), 0.7 + 0.5 * len(ids_order)))
    im = ax.imshow(Z, vmin=0, vmax=1, cmap="magma", aspect="auto")
    ax.set_xticks(range(len(atk_order)))
    ax.set_xticklabels([ATTACK_LABELS.get(a, a) for a in atk_order], rotation=35, ha="right", fontsize=8)
    ax.set_yticks(range(len(ids_order))); ax.set_yticklabels(ids_order, fontsize=9)
    for i in range(Z.shape[0]):
        for j in range(Z.shape[1]):
            v = Z[i, j]
            if v == v:
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7,
                        color="white" if v < 0.6 else "black")
    ax.set_title("Detection TPR @ 1% FPR (IDS x attack)")
    fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02)
    fig.tight_layout(); fig.savefig(outpath, dpi=130, bbox_inches="tight"); plt.close(fig)
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results_glob", default="results_seed*")
    ap.add_argument("--fig_dir", default="figures")
    ap.add_argument("--eta", type=float, default=ETA_DEFAULT)
    a = ap.parse_args()

    seed_dirs = sorted(glob.glob(a.results_glob))
    if not seed_dirs:
        print(f"no directories match {a.results_glob!r} in {os.getcwd()}"); return
    for sd in seed_dirs:
        seed = sd.split("seed")[-1]
        out = Path(a.fig_dir) / f"seed{seed}"; out.mkdir(parents=True, exist_ok=True)
        traces = {}
        for atk in ATTACK_ORDER:
            p = Path(sd) / f"traces_{atk}.npz"
            if p.exists():
                tr = load_trace(p); traces[atk] = tr
                plot_attack(atk, tr, a.eta, out / f"{atk}.png")
        if not traces:
            print(f"  {sd}: no traces_*.npz found"); continue
        summary_departure(sd, traces, out / "_summary_departure.png")
        got_tpr = summary_tpr(sd, out / "_summary_tpr.png")
        print(f"  {sd}: {len(traces)} attacks -> {out}"
              + ("  (+TPR heatmap)" if got_tpr else ""))
    print("done.")


if __name__ == "__main__":
    main()
