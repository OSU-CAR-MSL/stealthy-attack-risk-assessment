#!/usr/bin/env python
# coding: utf-8
"""
=============================================================================
 make_figures.py -- paper figures for the SAE WCX model-free stealthy-attack
                    study.
-----------------------------------------------------------------------------
 Run from the directory that holds results_seed0/, results_seed2/, ... :

     python make_figures.py                      # pooled seeds 0,2,4 -> ./figures
     python make_figures.py --seeds 0 1 2 3 4    # pool all five seeds
     python make_figures.py --include_spoofing   # restore the spoofing column
     python make_figures.py --resim              # re-simulate the traces at the
                                                 # exact selected operating point
                                                 # (needs sae_common.py and
                                                 #  varx_attack_lateral.py on the
                                                 #  import path)

 Inputs per seed directory
   operating_points.csv   selected strength/sign + impact per attack   (required)
   ids_results.csv        per-IDS TPR/FPR/AUROC/delay                  (required)
   impact_sweep.csv       impact vs envelope multiple                  (optional)
   traces_<attack>.npz    closed-loop traces, written by
                          varx_attack_lateral.py                       (optional*)
   * without the traces, pass --resim, or the trajectory figures are skipped and
     the CSV-only figures are still produced.

 Outputs (--out, default ./figures), each as PDF and PNG
   fig_trajectory_grid            lateral offset + g_k, one column per attack
   fig_attack_<name>              the same two panels, one figure per attack
   fig_feasibility_impact         attacks in the feasibility-impact plane,
                                  marker shaded by detection rate
   fig_impact_sweep               peak departure vs injected envelope multiple
   fig_ids_heatmap                detector x attack alarm-rate matrix
   figure_values.txt              every number annotated in the figures
=============================================================================
"""
from __future__ import annotations
import argparse
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

# ----------------------------------------------------------------------------
# Conventions shared with the paper
# ----------------------------------------------------------------------------
ATTACK_ORDER = ["varx_stealthy", "model_based_stealthy", "dos", "fuzzing",
                "spoofing", "replay", "plateau", "gaussian"]
LABEL = {"varx_stealthy": "Model-free stealthy\n(ours)",
         "model_based_stealthy": "Model-based\nstealthy",
         "dos": "Denial of Service",
         "fuzzing": "Fuzzing",
         "spoofing": "Spoofing",
         "replay": "Replay",
         "plateau": "Plateau",
         "gaussian": "Gaussian"}
SHORT = {"varx_stealthy": "Model-free stealthy (ours)",
         "model_based_stealthy": "Model-based stealthy",
         "dos": "DoS", "fuzzing": "Fuzzing", "spoofing": "Spoofing",
         "replay": "Replay", "plateau": "Plateau", "gaussian": "Gaussian"}

# Categorical hues in fixed order, validated for colour-vision deficiency
# (worst adjacent pair dE 11.0 deutan); every mark also carries a direct label.
COLOR = {"varx_stealthy": "#0072B2", "model_based_stealthy": "#D55E00",
         "dos": "#009E73", "fuzzing": "#E69F00", "replay": "#CC79A7",
         "plateau": "#6A3D9A", "gaussian": "#56B4E9", "spoofing": "#949494"}
MARKER = {"varx_stealthy": "*", "model_based_stealthy": "D", "dos": "s",
          "fuzzing": "^", "replay": "v", "plateau": "P", "gaussian": "o",
          "spoofing": "X"}

LEARNED_IDS = ["CANet", "INDRA", "NeuroCAN", "DL LSTM", "DL CNNLSTM"]
ALL_IDS = LEARNED_IDS + ["ChiSq", "Liveness"]
FPR_ALPHA = 0.01          # nominal false-alarm operating point
EVADE_MARGIN = 0.03       # alarm rate at or below this is the nominal level
ACTIONABLE = 0.10         # alarm rate at or above this is an actionable alarm
HALF_LANE = 0.9           # m, lane-boundary departure threshold

INK = "#1a1a1a"
MUTED = "#6e6e6e"
FAINT = "#c9c9c9"
COL1, COL2 = 3.45, 7.16   # IEEE single- and double-column widths, inches


def style(base=7.4):
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["DejaVu Serif", "Times New Roman", "STIXGeneral"],
        "mathtext.fontset": "dejavuserif",
        "font.size": base,
        "axes.labelsize": base, "axes.titlesize": base,
        "xtick.labelsize": base - 0.8, "ytick.labelsize": base - 0.8,
        "legend.fontsize": base - 0.8,
        "axes.linewidth": 0.6, "axes.edgecolor": MUTED,
        "axes.labelcolor": INK, "text.color": INK,
        "xtick.color": MUTED, "ytick.color": MUTED,
        "xtick.major.width": 0.5, "ytick.major.width": 0.5,
        "xtick.major.size": 2.2, "ytick.major.size": 2.2,
        "lines.linewidth": 0.9,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": False,
        "legend.frameon": False,
        "figure.dpi": 150, "savefig.bbox": "tight", "savefig.pad_inches": 0.015,
        "pdf.fonttype": 42, "ps.fonttype": 42,
    })


def save(fig, out: Path, name: str, dpi: int):
    out.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(out / f"{name}.{ext}", dpi=dpi)
    plt.close(fig)
    print(f"    -> {out/name}.pdf  (+ .png)")


# ----------------------------------------------------------------------------
# CSV loading
# ----------------------------------------------------------------------------
def _f(x):
    try:
        v = float(x)
        return None if math.isnan(v) else v
    except (TypeError, ValueError):
        return None


def read_csv(path: Path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def load(root: Path, seeds, attacks):
    """Pool operating points, detector results and the sweep over seeds."""
    op, det, sweep, meta = {}, {}, {}, None
    missing = []
    for s in seeds:
        d = root / f"results_seed{s}"
        if not d.is_dir():
            missing.append(str(d))
            continue
        for r in read_csv(d / "operating_points.csv"):
            a = r["attack"]
            if a not in attacks:
                continue
            op.setdefault(a, []).append(dict(
                seed=s, strength=_f(r["strength"]), sign=int(float(r["sign"])),
                peak=_f(r["peak_departure_m"]), dwell=_f(r["dwell_s"]),
                t_dep=_f(r["t_to_depart_s"])))
        for r in read_csv(d / "ids_results.csv"):
            a = r["attack"]
            if a not in attacks:
                continue
            det.setdefault((a, r["IDS"]), []).append(dict(
                seed=s, tpr=_f(r["TPR"]), fpr=_f(r["FPR"]),
                auroc=_f(r["AUROC"]), delay=_f(r["delay_s"])))
        p = d / "impact_sweep.csv"
        if p.is_file():
            for r in read_csv(p):
                if r["attack"] not in attacks:
                    continue
                sweep.setdefault((r["attack"], _f(r["factor"])), []).append(
                    (_f(r["peak_departure_m"]), _f(r["dwell_s"])))
        p = d / "run_meta.json"
        if meta is None and p.is_file():
            meta = json.load(open(p))
    if missing:
        print("  [warn] missing seed directories: " + ", ".join(missing))
    if not op:
        sys.exit("no operating_points.csv found under any results_seed* directory")
    return op, det, sweep, meta


def mean(v):
    v = [x for x in v if x is not None]
    return sum(v) / len(v) if v else None


def tpr_mean(det, a, ids):
    return mean([x["tpr"] for x in det.get((a, ids), [])])


def best_tpr(det, a, pool=ALL_IDS):
    vals = [tpr_mean(det, a, nm) for nm in pool]
    vals = [v for v in vals if v is not None]
    return max(vals) if vals else None


# ----------------------------------------------------------------------------
# Traces: read the recorded npz, or re-simulate at the selected operating point
# ----------------------------------------------------------------------------
def trace_from_npz(root: Path, seed: int, attack: str):
    p = root / f"results_seed{seed}" / f"traces_{attack}.npz"
    if not p.is_file():
        return None
    z = np.load(p, allow_pickle=False)
    return dict(ref=z["ref"], x4=z["x4"], y3=z["y3"], g=z["g"],
                k0=int(z["k0"]), Ts=float(z["Ts"]), source=f"traces_{attack}.npz")


def trace_by_resim(seed: int, attack: str, strength, sign, n_dep, k0,
                   n_train, p_order, fit_seed):
    """Re-run the closed loop at the exact strength and sign that
       ids_eval_lateral.py selected, so figure and table agree sample for
       sample. Requires sae_common.py and varx_attack_lateral.py importable."""
    import sae_common as S
    from varx_attack_lateral import (fit_varx_on_nominal, true_innovation_envelope,
                                     build_injector)
    cache = trace_by_resim.__dict__.setdefault("_cache", {})
    key = (fit_seed, n_train, p_order)
    if key not in cache:
        veh = S.build_vehicle()
        fit, tau_v = fit_varx_on_nominal(veh, p_order, fit_seed, n_train)
        tau_m = true_innovation_envelope(veh, fit_seed, n_train)
        cache[key] = (veh, fit, tau_v, tau_m)
    veh, fit, tau_v, tau_m = cache[key]
    rn = S.simulate_nominal(veh, n_dep, S.ATTACK_MANEUVER, seed=seed)
    ij = build_injector(attack, veh, fit, tau_v, tau_m, strength, rn, k0, sign=sign)
    run = S.simulate_attacked(veh, n_dep, S.ATTACK_MANEUVER, seed, k0, ij)
    return dict(ref=run["ref"], x4=run["X"][:, 3], y3=run["Y"][:, 2], g=run["g"],
                k0=k0, Ts=veh["Ts"], source="re-simulated")


def trace_metrics(tr):
    dep = np.abs(tr["x4"] - tr["ref"])
    post = dep.copy()
    post[:tr["k0"]] = 0.0
    outside = post > HALF_LANE
    onset = np.where(outside)[0]
    return dict(peak=float(post.max()),
                dwell=float(outside.sum() * tr["Ts"]),
                t_dep=(float((onset[0] - tr["k0"]) * tr["Ts"]) if len(onset) else None))


# ----------------------------------------------------------------------------
# Panels
# ----------------------------------------------------------------------------
def _prune(ax, nx=4, ny=4):
    from matplotlib.ticker import MaxNLocator
    ax.xaxis.set_major_locator(MaxNLocator(nbins=nx, prune=None))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=ny))


def panel_offset(ax, tr, attack, show_bus, show_ylabel, title=None, compact=True):
    t = np.arange(len(tr["x4"])) * tr["Ts"]
    t0 = tr["k0"] * tr["Ts"]
    ref, x4 = tr["ref"], tr["x4"]
    ax.fill_between(t, ref - HALF_LANE, ref + HALF_LANE, color=FAINT, alpha=0.5,
                    lw=0, zorder=0, label="lane corridor")
    ax.plot(t, ref, color=MUTED, lw=0.65, ls=(0, (3, 2)), zorder=2, label="commanded")
    if show_bus:
        ax.plot(t, np.asarray(tr["y3"], float), color="#9a9a9a", lw=0.45,
                ls=(0, (1, 1.4)), zorder=3, label="reported on bus")
    ax.plot(t, x4, color=COLOR[attack], lw=1.05, zorder=4, label="true")
    ax.axvline(t0, color=INK, lw=0.5, alpha=0.45, zorder=1)

    lo = min(float(np.nanmin(x4)), float(np.nanmin(ref - HALF_LANE)))
    hi = max(float(np.nanmax(x4)), float(np.nanmax(ref + HALF_LANE)))
    pad = 0.16 * max(hi - lo, 1e-6)
    ax.set_ylim(lo - pad, hi + 1.6 * pad)
    ax.set_xlim(t[0], t[-1])
    _prune(ax)

    m = trace_metrics(tr)
    txt = (f"peak {m['peak']:.2f} m, outside {m['dwell']:.2f} s"
           if m["dwell"] > 0 else f"peak {m['peak']:.2f} m, no departure")
    if show_ylabel:
        ax.set_ylabel("lateral offset [m]")
    if title:
        nlines = title.count("\n") + 1
        ax.text(0.5, 1.015, txt, transform=ax.transAxes, ha="center", va="bottom",
                fontsize=plt.rcParams["font.size"] - 1.4, color=INK)
        ax.set_title(title, color=COLOR[attack], pad=9.5 + 2.0 * (nlines - 1),
                     fontsize=plt.rcParams["font.size"])
    else:
        ax.text(0.5, 1.015, txt, transform=ax.transAxes, ha="center", va="bottom",
                fontsize=plt.rcParams["font.size"] - 1.4, color=INK)
    return m


def panel_gk(ax, tr, attack, g_thr, show_ylabel, show_xlabel, win=200):
    t = np.arange(len(tr["g"])) * tr["Ts"]
    t0 = tr["k0"] * tr["Ts"]
    g = np.asarray(tr["g"], float)
    ax.plot(t, g, color=COLOR[attack], lw=0.35, alpha=0.30, zorder=2)
    if len(g) > win:                       # running mean, 0.2 s window
        k = np.ones(win) / win
        gm = np.convolve(np.nan_to_num(g, nan=0.0), k, mode="same")
        ax.plot(t, gm, color=COLOR[attack], lw=1.0, zorder=3,
                label=r"$g_k$ (0.2 s mean)")
    if g_thr is not None:
        ax.axhline(g_thr, color=INK, lw=0.65, ls=(0, (4, 2)), zorder=4,
                   label="1% threshold")
        post = g[tr["k0"]:]
        post = post[np.isfinite(post)]
        if post.size:
            rate = float((post >= g_thr).mean())
            ax.text(0.03, 0.94, f"{100*rate:.1f}% above", transform=ax.transAxes,
                    ha="left", va="top",
                    fontsize=plt.rcParams["font.size"] - 1.4, color=INK,
                    bbox=dict(fc="white", ec="none", alpha=0.75, pad=0.8))
    ax.axvline(t0, color=INK, lw=0.5, alpha=0.45, zorder=1)
    ax.set_xlim(t[0], t[-1])
    finite = g[np.isfinite(g)]
    if finite.size:
        hi = float(np.quantile(finite, 0.995))
        if hi > 25 * max(g_thr or 1.0, 1e-9):
            ax.set_yscale("log")
            pos = finite[finite > 0]
            ax.set_ylim(max(pos.min() * 0.5, 1e-3) if pos.size else 1e-3,
                        float(finite.max()) * 2.5)
        else:
            ax.set_ylim(0, max(hi, (g_thr or 1.0) * 1.9))
    _prune(ax, ny=3)
    if show_ylabel:
        ax.set_ylabel("$g_k$")
    if show_xlabel:
        ax.set_xlabel("time [s]")


def nominal_gk_threshold(root: Path, seed: int, meta):
    """The chi-square threshold is the (1-alpha) quantile of g_k on the nominal
       run of the attack maneuver. Recover it from a nominal trace if one was
       written; otherwise fall back to the chi-square(3) quantile."""
    for cand in (f"traces_nominal.npz", f"nominal.npz"):
        p = root / f"results_seed{seed}" / cand
        if p.is_file():
            z = np.load(p, allow_pickle=False)
            if "g" in z:
                return float(np.quantile(z["g"], 1 - FPR_ALPHA)), "nominal trace"
    try:
        from scipy.stats import chi2
        return float(chi2.ppf(1 - FPR_ALPHA, df=3)), "chi-square(3) quantile"
    except Exception:
        return 11.3449, "chi-square(3) quantile"


# ----------------------------------------------------------------------------
# Figures
# ----------------------------------------------------------------------------
def fig_trajectory_grid(traces, attacks, g_thr, out, dpi, log, ncol=4):
    """Full-width figure: for each attack, the true lateral offset above its
       residual statistic. Attacks are laid out in blocks of `ncol` columns."""
    have = [a for a in attacks if traces.get(a) is not None]
    if not have:
        print("  [skip] fig_trajectory_grid: no traces available")
        return
    ncol = min(ncol, len(have))
    nblock = int(np.ceil(len(have) / ncol))
    fig, axes = plt.subplots(2 * nblock, ncol,
                             figsize=(COL2, 1.62 * 2 * nblock),
                             gridspec_kw=dict(
                                 height_ratios=[1.30, 1.0] * nblock,
                                 hspace=0.62, wspace=0.34))
    axes = np.atleast_2d(axes)
    for idx, a in enumerate(have):
        b, j = divmod(idx, ncol)
        ax_o, ax_g = axes[2 * b, j], axes[2 * b + 1, j]
        tr = traces[a]
        stealthy = a in ("varx_stealthy", "model_based_stealthy")
        m = panel_offset(ax_o, tr, a, show_bus=stealthy, show_ylabel=(j == 0),
                         title=SHORT[a].replace(" (ours)", "\n(ours)"))
        ax_o.set_xticklabels([])
        panel_gk(ax_g, tr, a, g_thr, show_ylabel=(j == 0),
                 show_xlabel=(b == nblock - 1))
        log.append(f"grid[{a}] peak={m['peak']:.4f} m  dwell={m['dwell']:.3f} s  "
                   f"t_depart={m['t_dep']}  source={tr['source']}")
    for idx in range(len(have), nblock * ncol):      # blank any unused cells
        b, j = divmod(idx, ncol)
        axes[2 * b, j].axis("off")
        axes[2 * b + 1, j].axis("off")
    handles = [
        Line2D([], [], color=INK, lw=1.05, label="true lateral offset"),
        Line2D([], [], color=MUTED, lw=0.65, ls=(0, (3, 2)), label="commanded"),
        Line2D([], [], color="#9a9a9a", lw=0.45, ls=(0, (1, 1.4)),
               label="reported on bus (stealthy attacks)"),
        Line2D([], [], color=FAINT, lw=4, label=r"$\pm$0.9 m lane corridor"),
        Line2D([], [], color=INK, lw=0.65, ls=(0, (4, 2)),
               label="1% false-alarm threshold on $g_k$"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=3,
               bbox_to_anchor=(0.5, -0.055 / nblock), handlelength=1.8,
               columnspacing=1.8)
    save(fig, out, "fig_trajectory_grid", dpi)


def fig_per_attack(traces, attacks, g_thr, out, dpi, log):
    for a in attacks:
        tr = traces.get(a)
        if tr is None:
            continue
        fig, axes = plt.subplots(2, 1, figsize=(COL1, 2.45), sharex=True,
                                 gridspec_kw=dict(height_ratios=[1.35, 1.0],
                                                  hspace=0.16))
        stealthy = a in ("varx_stealthy", "model_based_stealthy")
        m = panel_offset(axes[0], tr, a, show_bus=stealthy, show_ylabel=True,
                         title=SHORT[a])
        axes[0].legend(loc="upper left", ncol=2, handlelength=1.5,
                       columnspacing=1.1, borderaxespad=0.1)
        panel_gk(axes[1], tr, a, g_thr, show_ylabel=True, show_xlabel=True)
        axes[1].legend(loc="upper right", ncol=2, handlelength=1.5,
                       columnspacing=1.1, borderaxespad=0.1)
        save(fig, out, f"fig_attack_{a}", dpi)
        log.append(f"fig_attack_{a}: peak={m['peak']:.4f} m  dwell={m['dwell']:.3f} s  "
                   f"source={tr['source']}")


def fig_feasibility_impact(op, det, ap_sum, attacks, out, dpi, log):
    """The argument-carrying panel: required attack potential (so attack
       feasibility increases leftward) against measured impact. An open marker
       denotes an attack that no monitor flags above its nominal false-alarm
       rate; a filled marker denotes a detected attack. Points are labelled in
       the legend because four of the baselines share one attack-potential
       value and inline labels would overlap."""
    fig, ax = plt.subplots(figsize=(COL1, 2.95))
    ax.axhspan(1e-3, HALF_LANE, color=FAINT, alpha=0.45, lw=0, zorder=0)
    handles = []
    for a_ in attacks:
        if a_ not in ap_sum:
            continue
        pk = mean([r["peak"] for r in op[a_]])
        tpr = best_tpr(det, a_) or 0.0
        detected = tpr >= ACTIONABLE
        face = COLOR[a_] if detected else "none"
        ax.scatter([ap_sum[a_]], [pk], s=135 if a_ == "varx_stealthy" else 48,
                   marker=MARKER[a_], c=face, edgecolors=COLOR[a_],
                   linewidths=1.15, zorder=4)
        handles.append(Line2D([], [], ls="none", marker=MARKER[a_],
                              mfc=face, mec=COLOR[a_], mew=1.0,
                              ms=7.0 if a_ == "varx_stealthy" else 4.6,
                              label=f"{SHORT[a_]}, {100*tpr:.1f}%"))
        log.append(f"plane[{a_}] AP={ap_sum[a_]}  peak={pk:.4f} m  "
                   f"best_alarm={tpr:.4f}  detected={detected}")
    ax.set_yscale("log")
    ax.set_xlabel("required attack potential  (ISO/SAE 21434 Table G.6)")
    ax.set_ylabel("peak lateral departure [m]")
    ax.axhline(HALF_LANE, color=INK, lw=0.65, ls=(0, (4, 2)), zorder=1)
    xs = [ap_sum[a_] for a_ in attacks if a_ in ap_sum]
    ax.set_xlim(min(xs) - 3, max(xs) + 4)
    ax.set_ylim(0.07, 200)
    ax.text(0.015, 0.05, "within lane corridor", transform=ax.transAxes,
            fontsize=6.3, color=MUTED, ha="left", va="center")
    ax.annotate("", xy=(0.40, 0.235), xytext=(0.66, 0.235),
                xycoords="axes fraction",
                arrowprops=dict(arrowstyle="-|>", lw=0.7, color=MUTED))
    ax.text(0.675, 0.235, "higher attack\nfeasibility", transform=ax.transAxes,
            fontsize=6.3, color=MUTED, va="center", ha="left", linespacing=1.2)
    leg = ax.legend(handles=handles, loc="upper center",
                    bbox_to_anchor=(0.5, -0.185), ncol=2, handlelength=1.0,
                    handletextpad=0.5, columnspacing=1.0, labelspacing=0.35,
                    fontsize=6.3,
                    title="peak alarm rate over the monitor battery\n"
                          "(open marker: no monitor above its nominal rate)")
    leg.get_title().set_fontsize(6.3)
    leg.get_title().set_color(MUTED)
    save(fig, out, "fig_feasibility_impact", dpi)


def fig_impact_sweep(sweep, out, dpi, log, op=None):
    """Peak departure against the injected offset expressed as a multiple of
       the learned residual envelope. The two constructions coincide, so the
       model-based curve is drawn dashed over the model-free one."""
    if not sweep:
        print("  [skip] fig_impact_sweep: no impact_sweep.csv")
        return
    fig, ax = plt.subplots(figsize=(COL1, 2.15))
    styles = {"varx_stealthy": dict(ls="-", lw=1.1, ms=4.6, mfc=COLOR["varx_stealthy"]),
              "model_based_stealthy": dict(ls=(0, (3.5, 2.5)), lw=1.0, ms=4.0,
                                           mfc="none")}
    first_exit = None
    for a_ in ("varx_stealthy", "model_based_stealthy"):
        fs = sorted({f for (aa, f) in sweep if aa == a_})
        if not fs:
            continue
        pk = [mean([x[0] for x in sweep[(a_, f)]]) for f in fs]
        dw = [mean([x[1] for x in sweep[(a_, f)]]) for f in fs]
        st = styles[a_]
        ax.plot(fs, pk, color=COLOR[a_], marker=MARKER[a_], mec=COLOR[a_],
                label=SHORT[a_], **st)
        for f, p_, d in zip(fs, pk, dw):
            log.append(f"sweep[{a_}] factor={f:g} peak={p_:.4f} m dwell={d:.3f} s")
        if a_ == "varx_stealthy":
            ex = [f for f, d in zip(fs, dw) if d and d > 0]
            first_exit = min(ex) if ex else None
    ax.axhline(HALF_LANE, color=INK, lw=0.65, ls=(0, (4, 2)), zorder=1)
    ax.text(0.985, HALF_LANE, "lane boundary ", transform=ax.get_yaxis_transform(),
            fontsize=6.3, color=MUTED, va="bottom", ha="right")
    if first_exit is not None:
        ax.axvline(first_exit, color=MUTED, lw=0.6, zorder=0)
        ax.text(first_exit + 1.0, 0.06, "selected operating point: smallest\n"
                "multiple that exits the lane corridor",
                fontsize=6.3, color=MUTED, va="bottom", ha="left", linespacing=1.3)
    ax.set_xlabel(r"injected offset as a multiple of the learned envelope $\tau$")
    ax.set_ylabel("peak departure [m]")
    ax.set_ylim(0, None)
    ax.legend(loc="upper left", handlelength=2.2, borderaxespad=0.25)
    save(fig, out, "fig_impact_sweep", dpi)


def fig_ids_heatmap(det, attacks, out, dpi, log):
    rows = [nm for nm in ALL_IDS if any((a, nm) in det for a in attacks)]
    cols = [a for a in attacks if any((a, nm) in det for nm in rows)]
    if not rows or not cols:
        print("  [skip] fig_ids_heatmap: no detector results")
        return
    M = np.array([[(tpr_mean(det, a, nm) or 0.0) for a in cols] for nm in rows])
    fig, ax = plt.subplots(figsize=(COL1, 1.95))
    im = ax.imshow(M, cmap="Blues", vmin=0.0, vmax=1.0, aspect="auto")
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels([SHORT[a].replace(" (ours)", "\n(ours)") for a in cols],
                       rotation=38, ha="right", fontsize=6.0)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels(rows, fontsize=6.2)
    for i in range(len(rows)):
        for j in range(len(cols)):
            ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=5.6,
                    color=("white" if M[i, j] > 0.55 else INK))
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.tick_params(length=0)
    cb = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
    cb.set_label("alarm rate at 1% nominal false alarm", fontsize=6.2)
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=5.8, length=1.5)
    save(fig, out, "fig_ids_heatmap", dpi)
    log.append("heatmap rows=" + ",".join(rows))
    log.append("heatmap cols=" + ",".join(cols))


# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results_root", default=".",
                    help="directory containing results_seed*/ (default: .)")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 2, 4])
    ap.add_argument("--primary_seed", type=int, default=None,
                    help="seed whose traces are drawn (default: first of --seeds)")
    ap.add_argument("--out", default="figures")
    ap.add_argument("--include_spoofing", action="store_true")
    ap.add_argument("--resim", action="store_true",
                    help="re-simulate traces at the selected operating point")
    ap.add_argument("--n_train", type=int, default=40000, help="with --resim")
    ap.add_argument("--fit_seed", type=int, default=1, help="with --resim")
    ap.add_argument("--dpi", type=int, default=600)
    ap.add_argument("--base_fontsize", type=float, default=7.4)
    ap.add_argument("--grid_cols", type=int, default=4,
                    help="attacks per block in fig_trajectory_grid")
    a = ap.parse_args()

    root = Path(a.results_root).resolve()
    out = Path(a.out).resolve()
    primary = a.primary_seed if a.primary_seed is not None else a.seeds[0]
    attacks = [x for x in ATTACK_ORDER
               if x != "spoofing" or a.include_spoofing]

    style(a.base_fontsize)
    print(f"results root : {root}")
    print(f"seeds pooled : {a.seeds}   trajectory seed: {primary}")
    print(f"attacks      : {', '.join(attacks)}")

    op, det, sweep, meta = load(root, a.seeds, set(attacks))
    n_dep = int(meta["n_dep"]) if meta else 12000
    k0 = int(meta["k0"]) if meta else 2400
    p_order = int(meta["p"]) if meta else 40

    g_thr, g_src = nominal_gk_threshold(root, primary, meta)
    print(f"g_k threshold: {g_thr:.4f}  ({g_src})")

    traces = {}
    for name in attacks:
        tr = None
        if not a.resim:
            tr = trace_from_npz(root, primary, name)
        if tr is None and (a.resim or True):
            if a.resim:
                sel = [r for r in op.get(name, []) if r["seed"] == primary]
                if not sel:
                    print(f"  [warn] no operating point for {name} at seed {primary}")
                else:
                    try:
                        tr = trace_by_resim(primary, name, sel[0]["strength"],
                                            sel[0]["sign"], n_dep, k0,
                                            a.n_train, p_order, a.fit_seed)
                    except Exception as exc:          # noqa: BLE001
                        print(f"  [warn] re-simulation of {name} failed: {exc}")
        traces[name] = tr
        if tr is None:
            print(f"  [warn] no trace for {name}")
        else:
            m = trace_metrics(tr)
            sel = [r for r in op.get(name, []) if r["seed"] == primary]
            if sel and sel[0]["peak"] and abs(m["peak"] - sel[0]["peak"]) > 1e-3:
                print(f"  [note] {name}: trace peak {m['peak']:.3f} m differs from the "
                      f"selected operating point {sel[0]['peak']:.3f} m "
                      f"(the recorded trace uses the best-impact sign); "
                      f"pass --resim for an exact match")

    ap_sum = {"varx_stealthy": 8, "model_based_stealthy": 21, "dos": 1,
              "fuzzing": 1, "spoofing": 4, "replay": 8, "plateau": 1,
              "gaussian": 1}

    log = [f"results_root={root}", f"seeds={a.seeds}", f"primary_seed={primary}",
           f"g_threshold={g_thr:.6f} ({g_src})", ""]
    print("\nfigures:")
    fig_trajectory_grid(traces, attacks, g_thr, out, a.dpi, log, a.grid_cols)
    fig_per_attack(traces, attacks, g_thr, out, a.dpi, log)
    fig_feasibility_impact(op, det, ap_sum, attacks, out, a.dpi, log)
    fig_impact_sweep(sweep, out, a.dpi, log, op)
    fig_ids_heatmap(det, attacks, out, a.dpi, log)

    (out / "figure_values.txt").write_text("\n".join(log) + "\n")
    print(f"\nannotated values -> {out/'figure_values.txt'}")


if __name__ == "__main__":
    main()
