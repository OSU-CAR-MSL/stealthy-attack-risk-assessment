#!/usr/bin/env python
# coding: utf-8
"""
=============================================================================
 analyze_results.py  --  master results + figures routine.

 Run in the folder that holds results_seed0 ... results_seedN (same folder as
 sae_common.py). Produces, with no arguments:

   figures/seed<k>/<attack>.png        per-attack 4-panel diagnostic (per seed)
   figures/seed<k>/_summary_departure.png   peak departure bar (per seed)
   figures/seed<k>/_summary_tpr.png         IDS x attack TPR heatmap (per seed)
   figures/_aggregate/agg_tpr_heatmap.png   mean TPR over seeds
   figures/_aggregate/impact_vs_detection.png
   figures/_aggregate/sweep_impact_vs_factor.png
   RESULTS_ANALYSIS.md                  aggregate report (per-seed check + mean±CI)

 Per-attack diagnostics need the traces_*.npz (present in each results_seed*
 on OSC). Aggregates/heatmaps use operating_points.csv, ids_tpr_matrix.csv /
 ids_results.csv, impact_sweep.csv, run_meta.json. Missing pieces are skipped.

 Usage:  python analyze_results.py
 Options: --results_glob "results_seed*"  --fig_dir figures  --eta 11.3449
=============================================================================
"""
from __future__ import annotations
import argparse, csv, glob, json, math, os
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

HALF_LANE = 0.9
ETA_DEFAULT = 11.3449
ATTACK_ORDER = ["varx_stealthy", "model_based_stealthy", "dos", "fuzzing",
                "spoofing", "replay", "plateau", "gaussian"]
LAB = {"varx_stealthy": "Model-free stealthy (ours)", "model_based_stealthy": "Model-based stealthy",
       "dos": "DoS", "fuzzing": "Fuzzing", "spoofing": "Spoofing", "replay": "Replay",
       "plateau": "Plateau", "gaussian": "Gaussian"}
SHORT = {"varx_stealthy": "Ours", "model_based_stealthy": "Model-based", "dos": "DoS",
         "fuzzing": "Fuzzing", "spoofing": "Spoofing", "replay": "Replay",
         "plateau": "Plateau", "gaussian": "Gaussian"}
try:
    import sae_common as S
    HALF_LANE = S.HALF_LANE; ATTACK_ORDER = S.ATTACK_ORDER; LAB = S.ATTACK_LABELS
except Exception:
    pass


# ----------------------------- loaders -----------------------------
def load_csv(p):
    with open(p) as f:
        return list(csv.DictReader(f))


def load_tpr(seeddir):
    p = Path(seeddir) / "ids_tpr_matrix.csv"
    if not p.exists():
        return None, []
    M, ids = {}, []
    with open(p) as f:
        rd = csv.reader(f); hdr = next(rd); atks = hdr[1:]
        for r in rd:
            ids.append(r[0])
            for a, v in zip(atks, r[1:]):
                M[(r[0], a)] = float(v)
    return M, ids


def load_impact(seeddir):
    p = Path(seeddir) / "operating_points.csv"
    if not p.exists():
        p = Path(seeddir) / "impact.csv"
    if not p.exists():
        return {}
    d = {}
    for r in load_csv(p):
        d[r["attack"]] = dict(peak=float(r["peak_departure_m"]), dwell=float(r["dwell_s"]),
                              strength=r.get("strength", ""))
    return d


def tcrit(n):
    return {2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776, 6: 2.571, 7: 2.447,
            8: 2.365, 9: 2.306, 10: 2.262}.get(n, 2.776)


def agg(vals):
    v = np.array(vals, float)
    m = float(v.mean()); sd = float(v.std(ddof=1)) if len(v) > 1 else 0.0
    ci = tcrit(len(v)) * sd / math.sqrt(len(v)) if len(v) > 1 else 0.0
    return m, sd, ci


# ----------------------------- per-attack diagnostic -----------------------------
def load_trace(path):
    d = np.load(path, allow_pickle=False)
    return dict(ref=d["ref"], x4=d["x4"], xhat4=d["xhat4"], g=d["g"],
                y3=d["y3"], a=d["a"], k0=int(d["k0"]), Ts=float(d["Ts"]))


def metrics(tr, eta):
    x4, ref, k0, Ts = tr["x4"], tr["ref"], tr["k0"], tr["Ts"]
    dep = np.abs(x4 - ref); post = dep.copy(); post[:k0] = 0.0
    peak = float(post.max()); outside = post > HALF_LANE
    dwell = float(outside.sum() * Ts); onset = np.where(outside)[0]
    t_exit = float((onset[0] - k0) * Ts) if len(onset) else float("nan")
    g = tr["g"][k0:]; g = g[~np.isnan(g)]
    return dict(peak=peak, dwell=dwell, t_exit=t_exit,
                g_frac=float((g > eta).mean()) if len(g) else float("nan"))


def plot_attack(atk, tr, eta, outpath):
    k0, Ts = tr["k0"], tr["Ts"]; N = len(tr["x4"]); t = np.arange(N) * Ts; t0 = k0 * Ts
    ref, x4, xhat4 = tr["ref"], tr["x4"], tr["xhat4"]; dep = np.abs(x4 - ref)
    m = metrics(tr, eta); is_dos = bool(np.isnan(tr["y3"]).any())
    fig, ax = plt.subplots(2, 2, figsize=(12, 7))
    fig.suptitle(f"{LAB.get(atk, atk)}   |   peak departure {m['peak']:.2f} m, dwell {m['dwell']:.2f} s, "
                 f"t_exit {('%.2f s' % m['t_exit']) if m['t_exit']==m['t_exit'] else '--'}, "
                 f"g_k>eta {100*m['g_frac']:.1f}%", fontsize=12)
    a0 = ax[0, 0]
    a0.fill_between(t, ref - HALF_LANE, ref + HALF_LANE, color="tab:green", alpha=0.12, label=f"corridor ±{HALF_LANE} m")
    a0.plot(t, ref, "k--", lw=1, label="reference"); a0.plot(t, x4, color="tab:red", lw=0.9, label="true $x_4$")
    a0.plot(t, xhat4, color="tab:orange", lw=0.9, label=r"estimated $\hat{x}_4$")
    mask = (dep > HALF_LANE) & (np.arange(N) >= k0)
    if mask.any():
        a0.fill_between(t, x4, ref, where=mask, color="red", alpha=0.25, interpolate=True, label="lane departure")
    a0.axvline(t0, color="r", ls=":", label="onset"); a0.set_xlabel("time [s]"); a0.set_ylabel("lateral offset [m]")
    a0.set_title("Lateral offset: true vs estimated"); a0.legend(fontsize=7, ncol=2)
    a1 = ax[0, 1]
    if is_dos:
        a1.text(0.5, 0.5, "measurement dropped\n(channel open-loop)", ha="center", va="center",
                transform=a1.transAxes, fontsize=12, color="tab:gray"); a1.set_xlim(t[0], t[-1]); a1.axvline(t0, color="r", ls=":")
    else:
        a1.plot(t, tr["a"], color="tab:purple", lw=0.6, label=r"injected $a_k$ on $y_3$"); a1.axvline(t0, color="r", ls=":"); a1.legend(fontsize=8)
    a1.set_xlabel("time [s]"); a1.set_ylabel(r"$a_k$ [m]"); a1.set_title("Injected corruption on $y_3$")
    a2 = ax[1, 0]; a2.plot(t, tr["g"], lw=0.5, color="tab:blue", label=r"$g_k$"); a2.axhline(eta, color="r", ls="--", label=r"$\eta$ (1% FA)")
    a2.axvline(t0, color="r", ls=":"); gp = tr["g"][~np.isnan(tr["g"])]
    a2.set_ylim(0, max(eta * 3, float(np.percentile(gp, 99.5))) if len(gp) else eta * 3)
    a2.set_xlabel("time [s]"); a2.set_ylabel(r"$g_k$"); a2.set_title("Residual-monitor statistic"); a2.legend(fontsize=8)
    a3 = ax[1, 1]; a3.plot(t, dep, lw=0.8, color="tab:red", label=r"$|x_4-\mathrm{ref}|$"); a3.axhline(HALF_LANE, color="k", ls="--", label=f"corridor {HALF_LANE} m")
    a3.axvline(t0, color="r", ls=":"); a3.set_xlabel("time [s]"); a3.set_ylabel("departure [m]"); a3.set_title("Lane departure"); a3.legend(fontsize=8)
    fig.tight_layout(rect=[0, 0, 1, 0.96]); fig.savefig(outpath, dpi=130, bbox_inches="tight"); plt.close(fig)


def per_seed_summaries(seeddir, traces, tprM, ids_order, outdir, eta):
    atks = [a for a in ATTACK_ORDER if a in traces]
    if atks:
        peaks = [metrics(traces[a], eta)["peak"] for a in atks]
        fig, ax = plt.subplots(figsize=(9, 4))
        bars = ax.bar(range(len(atks)), np.maximum(peaks, 1e-3))
        for b, a in zip(bars, atks):
            b.set_color("tab:red" if a == "varx_stealthy" else "tab:blue")
        ax.axhline(HALF_LANE, color="k", ls="--", lw=1, label=f"corridor {HALF_LANE} m")
        ax.set_yscale("log"); ax.set_ylabel("peak departure [m] (log)")
        ax.set_xticks(range(len(atks))); ax.set_xticklabels([SHORT.get(a, a) for a in atks], rotation=30, ha="right", fontsize=8)
        ax.set_title("Peak departure per attack"); ax.legend(fontsize=8)
        fig.tight_layout(); fig.savefig(outdir / "_summary_departure.png", dpi=130, bbox_inches="tight"); plt.close(fig)
    if tprM is not None and ids_order:
        atk2 = [a for a in ATTACK_ORDER if (ids_order[0], a) in tprM]
        Z = np.array([[tprM[(i, a)] for a in atk2] for i in ids_order])
        fig, ax = plt.subplots(figsize=(1.2 + 1.1 * len(atk2), 0.7 + 0.5 * len(ids_order)))
        im = ax.imshow(Z, vmin=0, vmax=1, cmap="magma", aspect="auto")
        ax.set_xticks(range(len(atk2))); ax.set_xticklabels([SHORT.get(a, a) for a in atk2], rotation=30, ha="right", fontsize=8)
        ax.set_yticks(range(len(ids_order))); ax.set_yticklabels(ids_order, fontsize=9)
        for i in range(Z.shape[0]):
            for j in range(Z.shape[1]):
                ax.text(j, i, f"{Z[i,j]:.2f}", ha="center", va="center", fontsize=7, color="white" if Z[i, j] < 0.6 else "black")
        ax.set_title("Detection TPR @ 1% FPR (IDS x attack)")
        fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02); fig.tight_layout()
        fig.savefig(outdir / "_summary_tpr.png", dpi=130, bbox_inches="tight"); plt.close(fig)


# ----------------------------- aggregate figures -----------------------------
def aggregate_figures(T, I, ids_order, sweeps, aggdir):
    atks = ATTACK_ORDER
    Z = np.array([[np.mean([T[s][(i, a)] for s in range(len(T))]) for a in atks] for i in ids_order])
    fig, ax = plt.subplots(figsize=(1.2 + 1.2 * len(atks), 0.8 + 0.5 * len(ids_order)))
    im = ax.imshow(Z, vmin=0, vmax=1, cmap="magma", aspect="auto")
    ax.set_xticks(range(len(atks))); ax.set_xticklabels([SHORT.get(a, a) for a in atks], rotation=30, ha="right")
    ax.set_yticks(range(len(ids_order))); ax.set_yticklabels(ids_order)
    for i in range(Z.shape[0]):
        for j in range(Z.shape[1]):
            ax.text(j, i, f"{Z[i,j]:.2f}", ha="center", va="center", fontsize=8, color="white" if Z[i, j] < 0.6 else "black")
    ax.set_title(f"Mean detection TPR @ 1% FPR across {len(T)} seeds")
    fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02); fig.tight_layout()
    fig.savefig(aggdir / "agg_tpr_heatmap.png", dpi=140, bbox_inches="tight"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    for a in atks:
        if a not in I[0]:
            continue
        deps = [I[s][a]["peak"] for s in range(len(I))]; dm = np.mean(deps); de = np.std(deps, ddof=1) if len(deps) > 1 else 0
        detv = [max(T[s].get(("CANet", a), 0), T[s].get(("INDRA", a), 0)) for s in range(len(T))]; xm = np.mean(detv)
        mk = "*" if a == "varx_stealthy" else ("s" if a == "model_based_stealthy" else "o")
        ax.errorbar(xm, dm, yerr=de, fmt=mk, ms=16 if a == "varx_stealthy" else 8, capsize=3, zorder=3)
        ax.annotate(SHORT.get(a, a), (xm, dm), fontsize=8, xytext=(6, 4), textcoords="offset points")
    ax.axhline(HALF_LANE, color="k", ls=":", lw=1, label=f"corridor {HALF_LANE} m")
    ax.axvline(0.01, color="r", ls="--", lw=1, label="nominal (1% FPR)")
    ax.set_xlabel("detection: max(CANet, INDRA) TPR @ 1% FPR"); ax.set_ylabel("peak lateral departure [m]")
    ax.set_title(f"Impact vs detection (mean over {len(I)} seeds)"); ax.legend(fontsize=8); fig.tight_layout()
    fig.savefig(aggdir / "impact_vs_detection.png", dpi=140, bbox_inches="tight"); plt.close(fig)

    if sweeps:
        facs = sweeps[0][0]; C = np.array([s[1] for s in sweeps]); m = C.mean(0); sd = C.std(0, ddof=1) if len(C) > 1 else np.zeros_like(m)
        fig, ax = plt.subplots(figsize=(7, 4.5))
        ax.errorbar(facs, m, yerr=sd, fmt="o-", capsize=3, color="tab:red", label="model-free stealthy")
        ax.axhline(HALF_LANE, color="k", ls=":", label=f"corridor {HALF_LANE} m")
        for fac, mm in zip(facs, m):
            ax.annotate(f"{mm:.1f}", (fac, mm), fontsize=7, xytext=(4, 4), textcoords="offset points")
        ax.set_xlabel("operating point (factor × τ)"); ax.set_ylabel("peak departure [m]")
        ax.set_title(f"Stealthy impact vs operating point (mean±std, {len(sweeps)} seeds)"); ax.legend(fontsize=8)
        fig.tight_layout(); fig.savefig(aggdir / "sweep_impact_vs_factor.png", dpi=140, bbox_inches="tight"); plt.close(fig)


# ----------------------------- report -----------------------------
def md_table(headers, rows):
    out = "| " + " | ".join(headers) + " |\n| " + " | ".join(["---"] * len(headers)) + " |\n"
    for r in rows:
        out += "| " + " | ".join(str(x) for x in r) + " |\n"
    return out


def write_report(seeds, T, I, ids_order, meta, path):
    n = len(seeds); names = [os.path.basename(s).replace("results_", "") for s in seeds]
    L = ["# SAE WCX — Results Analysis (auto-generated)\n",
         f"Seeds: {', '.join(names)}  (n = {n}). Aggregates are mean ± 95% CI.\n"]
    if meta:
        L.append("## Setup\n" + md_table(["parameter", "value"], [
            ["horizon N", meta.get("n_dep")], ["onset k0", meta.get("k0")], ["VARX p", meta.get("p")],
            ["τ_varx", round(meta.get("tau_varx", 0), 4)], ["τ_mb", round(meta.get("tau_mb", 0), 4)],
            ["train maneuvers", ", ".join(meta.get("train_maneuvers", []))],
            ["attack maneuver", meta.get("attack_maneuver")], ["corridor", meta.get("half_lane")]]) + "\n")
    # impact table
    rows = []
    for a in ATTACK_ORDER:
        if a not in I[0]:
            continue
        vals = [I[s][a]["peak"] for s in range(n)]; m, sd, ci = agg(vals)
        rows.append([LAB.get(a, a)] + [f"{v:.2f}" for v in vals] + [f"**{m:.2f} ± {ci:.2f}**"])
    L.append("## Peak lateral departure [m]\n" + md_table(["attack"] + names + ["mean ± 95% CI"], rows) + "\n")
    # detection table (mean per IDS x attack)
    rows = []
    for ids in ids_order:
        row = [ids]
        for a in ATTACK_ORDER:
            if (ids, a) not in T[0]:
                row.append("—"); continue
            m, sd, ci = agg([T[s][(ids, a)] for s in range(n)]); row.append(f"{m:.3f}")
        rows.append(row)
    L.append("## Mean detection TPR @ 1% FPR (IDS × attack)\n" + md_table(["IDS"] + [SHORT.get(a, a) for a in ATTACK_ORDER], rows) + "\n")
    # per-seed verification
    rows = []
    for i in range(n):
        od = I[i]["varx_stealthy"]["peak"] if "varx_stealthy" in I[i] else float("nan")
        mb = I[i]["model_based_stealthy"]["peak"] if "model_based_stealthy" in I[i] else float("nan")
        cC = T[i].get(("CANet", "varx_stealthy"), float("nan")); cI = T[i].get(("INDRA", "varx_stealthy"), float("nan"))
        dosL = T[i].get(("Liveness", "dos"), float("nan")); fz = T[i].get(("CANet", "fuzzing"), float("nan"))

        def ok(b):
            return "✓" if b else "**✗**"
        rows.append([names[i], f"{od:.2f} {ok(od > HALF_LANE)}", f"{cC:.3f} {ok(cC <= 0.05)}",
                     f"{cI:.3f} {ok(cI <= 0.05)}", f"{mb:.2f} {ok(mb > HALF_LANE)}",
                     f"{dosL:.2f} {ok(dosL > 0.9)}", f"{fz:.2f} {ok(fz > 0.3)}"])
    L.append("## Per-seed verification (expected pattern)\n" + md_table(
        ["seed", "ours dep>0.9", "ours CANet≈0", "ours INDRA≈0", "mb dep>0.9", "DoS liveness=1", "Fuzz caught"], rows) + "\n")
    L.append("## Figures\n- `figures/seed<k>/<attack>.png` — per-attack diagnostics\n"
             "- `figures/seed<k>/_summary_departure.png`, `_summary_tpr.png`\n"
             "- `figures/_aggregate/agg_tpr_heatmap.png`, `impact_vs_detection.png`, `sweep_impact_vs_factor.png`\n")
    Path(path).write_text("".join(L))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results_glob", default="results_seed*")
    ap.add_argument("--fig_dir", default="figures")
    ap.add_argument("--eta", type=float, default=ETA_DEFAULT)
    ap.add_argument("--report", default="RESULTS_ANALYSIS.md")
    a = ap.parse_args()
    seeds = sorted(glob.glob(a.results_glob))
    if not seeds:
        print(f"no directories match {a.results_glob!r} in {os.getcwd()}"); return
    figroot = Path(a.fig_dir); figroot.mkdir(parents=True, exist_ok=True)

    T, I, ids_sets, sweeps = [], [], [], []
    for sd in seeds:
        name = os.path.basename(sd).replace("results_", "")
        out = figroot / name; out.mkdir(parents=True, exist_ok=True)
        tprM, ids_order = load_tpr(sd); imp = load_impact(sd)
        # per-attack diagnostics
        traces = {}
        for atk in ATTACK_ORDER:
            p = Path(sd) / f"traces_{atk}.npz"
            if p.exists():
                tr = load_trace(p); traces[atk] = tr
                plot_attack(atk, tr, a.eta, out / f"{atk}.png")
        per_seed_summaries(sd, traces, tprM, ids_order, out, a.eta)
        if tprM is not None:
            T.append(tprM); ids_sets.append(ids_order)
        I.append(imp)
        # sweep
        sp = Path(sd) / "impact_sweep.csv"
        if sp.exists():
            rows = [r for r in load_csv(sp) if r["attack"] == "varx_stealthy"]
            if rows:
                sweeps.append(([float(r["factor"]) for r in rows], [float(r["peak_departure_m"]) for r in rows]))
        print(f"  {name}: {len(traces)} attacks plotted -> {out}")

    # aggregate
    meta = {}
    mp = Path(seeds[0]) / "run_meta.json"
    if mp.exists():
        meta = json.loads(mp.read_text())
    if T:
        ids_order = ids_sets[0]
        aggdir = figroot / "_aggregate"; aggdir.mkdir(parents=True, exist_ok=True)
        aggregate_figures(T, I, ids_order, sweeps, aggdir)
        write_report(seeds, T, I, ids_order, meta, a.report)
        print(f"aggregate figures -> {aggdir}")
        print(f"report -> {a.report}")
    print("done.")


if __name__ == "__main__":
    main()
