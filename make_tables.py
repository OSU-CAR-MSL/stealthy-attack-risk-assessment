#!/usr/bin/env python
# coding: utf-8
"""
=============================================================================
 make_tables.py -- LaTeX tables and in-text numbers for the SAE WCX
                   model-free stealthy-attack study.
-----------------------------------------------------------------------------
 Run from the directory that holds results_seed0/, results_seed2/, ... :

     python make_tables.py                      # pooled seeds 0,2,4 -> ./tables
     python make_tables.py --seeds 0 1 2 3 4
     python make_tables.py --include_spoofing

 Every number printed in the paper is produced here, so the prose cannot drift
 from the data. Outputs (--out, default ./tables):

   tab_impact.tex             vehicle-behaviour impact per attack
   tab_ids.tex                detector x attack alarm rate at 1% nominal FPR
   tab_attack_potential.tex   ISO/SAE 21434 Table G.6 scores and feasibility
   tab_risk.tex               impact rating, feasibility, risk, residual risk
   values.tex                 \\newcommand macros for every in-text number
   summary.txt                the same content as plain text

 Rating rules, all stated in the paper:
   severity    S0 if the +/-0.9 m corridor is never exited; S2 if it is exited
               for less than 1 s; S3 if the departure is sustained for 1 s or
               more. Mapped to ISO/SAE 21434 impact ratings Negligible / Major
               / Severe.
   feasibility ISO/SAE 21434 Table G.6 per-axis values, summed, mapped by
               Table G.7 (High 0-13, Medium 14-19, Low 20-24, Very low >=25).
   risk        Table H.8 matrix, and the Table H.10 formula R = 1 + I x F.
   detection   an attack is EVADING if no monitor exceeds EVADE_MARGIN, and is
               DETECTED if some monitor reaches ACTIONABLE. No attack in this
               study falls between the two.
=============================================================================
"""
from __future__ import annotations
import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean as _mean

ATTACK_ORDER = ["varx_stealthy", "model_based_stealthy", "dos", "fuzzing",
                "spoofing", "replay", "plateau", "gaussian"]
LABEL = {"varx_stealthy": r"Model-free stealthy (\textbf{ours})",
         "model_based_stealthy": "Model-based stealthy",
         "dos": "Denial of Service", "fuzzing": "Fuzzing",
         "spoofing": "Spoofing", "replay": "Replay",
         "plateau": "Plateau", "gaussian": "Gaussian"}
NARROW = {"varx_stealthy": r"\makecell[l]{Model-free stealthy\\ \textbf{(ours)}}",
          "model_based_stealthy": r"\makecell[l]{Model-based\\ stealthy}",
          "dos": r"\makecell[l]{Denial of\\ service}",
          "fuzzing": "Fuzzing", "spoofing": "Spoofing", "replay": "Replay",
          "plateau": "Plateau", "gaussian": "Gaussian"}

MACRO = {"varx_stealthy": "Mf", "model_based_stealthy": "Mb", "dos": "Dos",
         "fuzzing": "Fuzz", "spoofing": "Spoof", "replay": "Replay",
         "plateau": "Plateau", "gaussian": "Gauss"}
HEAD = {"varx_stealthy": r"Model-free\\ stealthy\\ \textbf{(ours)}",
        "model_based_stealthy": r"Model-based\\ stealthy",
        "dos": r"Denial of\\ service",
        "fuzzing": "Fuzzing", "spoofing": "Spoofing", "replay": "Replay",
        "plateau": "Plateau", "gaussian": "Gaussian"}

IDS_ORDER = ["CANet", "INDRA", "NeuroCAN", "DL LSTM", "DL CNNLSTM",
             "ChiSq", "Liveness"]
IDS_TEX = {"CANet": r"CANet~\cite{hanselmann2020canet}",
           "INDRA": r"INDRA~\cite{kukkala2020indra}",
           "NeuroCAN": r"NeuroCAN~\cite{balaji2021neurocan}",
           "DL LSTM": r"DL-LSTM~\cite{mansourian2023deep}",
           "DL CNNLSTM": r"DL-CNNLSTM~\cite{mansourian2023deep}",
           "ChiSq": r"$\chi^2$ residual monitor",
           "Liveness": "Liveness monitor"}
IDS_MACRO = {"CANet": "CANet", "INDRA": "Indra", "NeuroCAN": "Neuro",
             "DL LSTM": "Dllstm", "DL CNNLSTM": "Dlcnn", "ChiSq": "Chi",
             "Liveness": "Live"}
LEARNED = ["CANet", "INDRA", "NeuroCAN", "DL LSTM", "DL CNNLSTM"]

HALF_LANE = 0.9
FPR_ALPHA = 0.01
EVADE_MARGIN = 0.03
ACTIONABLE = 0.10

# ISO/SAE 21434 Table G.6 scores, with the justification carried in the paper.
AP_SCORE = {
    #                     ET  SE  KoI WoO Eq
    "varx_stealthy":      (1,  3,  0,  4,  0),
    "model_based_stealthy": (4, 6, 7,  4,  0),
    "dos":                (0,  0,  0,  1,  0),
    "fuzzing":            (0,  0,  0,  1,  0),
    "spoofing":           (0,  3,  0,  1,  0),
    "replay":             (1,  3,  0,  4,  0),
    "plateau":            (0,  0,  0,  1,  0),
    "gaussian":           (0,  0,  0,  1,  0),
}
AP_AXES = ["ET", "SE", "KoIC", "WoO", "Eq"]

RISK_H8 = {("Severe", "Very low"): 2, ("Severe", "Low"): 3,
           ("Severe", "Medium"): 4, ("Severe", "High"): 5,
           ("Major", "Very low"): 1, ("Major", "Low"): 2,
           ("Major", "Medium"): 3, ("Major", "High"): 4,
           ("Moderate", "Very low"): 1, ("Moderate", "Low"): 2,
           ("Moderate", "Medium"): 2, ("Moderate", "High"): 3,
           ("Negligible", "Very low"): 1, ("Negligible", "Low"): 1,
           ("Negligible", "Medium"): 1, ("Negligible", "High"): 1}
I_NUM = {"Negligible": 0.0, "Moderate": 1.0, "Major": 1.5, "Severe": 2.0}
F_NUM = {"Very low": 0.0, "Low": 1.0, "Medium": 1.5, "High": 2.0}


def _f(x):
    try:
        v = float(x)
        return None if math.isnan(v) else v
    except (TypeError, ValueError):
        return None


def mean(v):
    v = [x for x in v if x is not None]
    return _mean(v) if v else None


def rd(p):
    with open(p, newline="") as f:
        return list(csv.DictReader(f))


def feas_rating(s):
    if s <= 13:
        return "High"
    if s <= 19:
        return "Medium"
    if s <= 24:
        return "Low"
    return "Very low"


def severity(peak, dwell):
    if peak is None or peak <= HALF_LANE:
        return "S0", "Negligible"
    if dwell is None or dwell < 1.0:
        return "S2", "Major"
    return "S3", "Severe"


def num(x, d=2, dash="--"):
    return dash if x is None else f"{x:.{d}f}"


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results_root", default=".")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 2, 4])
    ap.add_argument("--out", default="tables")
    ap.add_argument("--include_spoofing", action="store_true")
    a = ap.parse_args()

    root = Path(a.results_root).resolve()
    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    attacks = [x for x in ATTACK_ORDER if x != "spoofing" or a.include_spoofing]

    op, det, meta, sweep = {}, {}, None, {}
    for s in a.seeds:
        d = root / f"results_seed{s}"
        if not d.is_dir():
            print(f"  [warn] missing {d}")
            continue
        for r in rd(d / "operating_points.csv"):
            if r["attack"] in attacks:
                op.setdefault(r["attack"], []).append(dict(
                    strength=_f(r["strength"]), sign=int(float(r["sign"])),
                    peak=_f(r["peak_departure_m"]), dwell=_f(r["dwell_s"]),
                    t_dep=_f(r["t_to_depart_s"]), peak_dx=_f(r["peak_dx"])))
        for r in rd(d / "ids_results.csv"):
            if r["attack"] in attacks:
                det.setdefault((r["attack"], r["IDS"]), []).append(dict(
                    tpr=_f(r["TPR"]), fpr=_f(r["FPR"]), auroc=_f(r["AUROC"]),
                    delay=_f(r["delay_s"])))
        p = d / "impact_sweep.csv"
        if p.is_file():
            for r in rd(p):
                if r["attack"] in attacks:
                    sweep.setdefault((r["attack"], _f(r["factor"])), []).append(
                        (_f(r["peak_departure_m"]), _f(r["dwell_s"])))
        p = d / "run_meta.json"
        if meta is None and p.is_file():
            meta = json.load(open(p))
    if not op:
        raise SystemExit("no results found")
    meta = meta or {}

    present_ids = [n for n in IDS_ORDER if any((x, n) in det for x in attacks)]

    # ------------------------------------------------------------------ rows
    R = {}
    for x in attacks:
        o = op[x]
        pk, dw = mean([r["peak"] for r in o]), mean([r["dwell"] for r in o])
        td = mean([r["t_dep"] for r in o])
        sev, imp = severity(pk, dw)
        tpr_all = {n: [v["tpr"] for v in det.get((x, n), []) if v["tpr"] is not None]
                   for n in present_ids}
        tpr = {n: mean(tpr_all[n]) for n in present_ids}
        auroc = {n: mean([v["auroc"] for v in det.get((x, n), [])]) for n in present_ids}
        best = max([v for v in tpr.values() if v is not None] or [0.0])
        best_l = max([tpr[n] for n in LEARNED if tpr.get(n) is not None] or [0.0])
        alarms = [v["delay"] for n in present_ids for v in det.get((x, n), [])
                  if v["tpr"] is not None and v["tpr"] >= ACTIONABLE
                  and v["delay"] is not None]
        first_alarm = min(alarms) if alarms else None
        detected = best >= ACTIONABLE
        interrupted = detected and td is not None and first_alarm is not None \
            and first_alarm < td
        apsum = sum(AP_SCORE[x])
        fr = feas_rating(apsum)
        r_base = RISK_H8[(imp, fr)]
        res_imp = "Negligible" if imp == "Negligible" else (
            "Moderate" if interrupted else imp)
        r_res = RISK_H8[(res_imp, fr)]
        E = max(0.0, 1.0 - best)
        r_det = 1.0 + I_NUM[imp] * F_NUM[fr] * E
        worst_seed = max([v for vs in tpr_all.values() for v in vs] or [0.0])
        best_per_seed = []
        nseed_i = max((len(v) for v in tpr_all.values()), default=0)
        for i in range(nseed_i):
            vals = [tpr_all[n][i] for n in present_ids if len(tpr_all[n]) > i]
            if vals:
                best_per_seed.append(max(vals))
        R[x] = dict(peak=pk, worst_seed=worst_seed,
                    dwell_max=max((r["dwell"] for r in o if r["dwell"] is not None),
                                  default=None), best_per_seed=best_per_seed, peak_lo=min(r["peak"] for r in o),
                    peak_hi=max(r["peak"] for r in o), dwell=dw, t_dep=td,
                    peak_dx=mean([r["peak_dx"] for r in o]),
                    strength=o[0]["strength"], sev=sev, imp=imp, tpr=tpr,
                    auroc=auroc, best=best, best_learned=best_l,
                    first_alarm=first_alarm, detected=detected,
                    interrupted=interrupted, ap=AP_SCORE[x], apsum=apsum,
                    feas=fr, r_base=r_base, res_imp=res_imp, r_res=r_res,
                    E=E, r_det=r_det, nseed=len(o))

    hl = r"\,"      # thin space inside numbers

    # ------------------------------------------------------- Table: impact
    L = [r"% generated by make_tables.py -- do not edit by hand",
         r"\begin{table}[t]", r"\centering",
         r"\caption{Vehicle-behaviour impact on the held-out lane-change "
         r"maneuver, averaged over " + str(len(a.seeds)) + r" deployment seeds. "
         r"Departure is measured against the commanded lateral reference and "
         r"the lane boundary is $\pm$0.9\,m. Severity follows the "
         r"lane-keeping requirement: S0 if the corridor is never exited, S2 "
         r"for an excursion shorter than 1\,s, S3 for a sustained departure. "
         r"Where an attack exits the corridor in some seeds only, the time to "
         r"exit is the mean over the seeds in which it occurs.}",
         r"\label{tab:impact}",
         r"\setlength{\tabcolsep}{3pt}\scriptsize",
         r"\begin{tabular}{lrrrrc}", r"\toprule",
         r"Attack & \makecell[r]{Peak\\ dep.~[m]} & \makecell[r]{Range over\\ seeds [m]} "
         r"& \makecell[r]{Outside\\ corridor [s]} & \makecell[r]{Time to\\ exit [s]} "
         r"& Sev. \\", r"\midrule"]
    for x in attacks:
        d = R[x]
        L.append(f"{NARROW[x]} & {num(d['peak'],2)} & "
                 f"{num(d['peak_lo'],2)}--{num(d['peak_hi'],2)} & "
                 f"{num(d['dwell'],2)} & {num(d['t_dep'],2)} & {d['sev']} \\\\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (out / "tab_impact.tex").write_text("\n".join(L) + "\n")

    # ---------------------------------------------------------- Table: IDS
    L = [r"% generated by make_tables.py -- do not edit by hand",
         r"\begin{table*}[t]", r"\centering",
         r"\caption{Alarm rate of each monitor at the 1\% nominal "
         r"false-alarm operating point, averaged over " + str(len(a.seeds)) +
         r" deployment seeds. Every monitor is trained or calibrated on "
         r"nominal traffic of the two training maneuvers only. An entry at or "
         r"below 0.03 is at the nominal false-alarm level.}",
         r"\label{tab:ids}",
         r"\setlength{\tabcolsep}{4pt}\scriptsize",
         r"\begin{tabular}{l" + "r" * len(attacks) + "}", r"\toprule",
         "Monitor & " + " & ".join(
             r"\makecell[r]{" + HEAD[x] + "}" for x in attacks) + r" \\",
         r"\midrule"]
    for n in present_ids:
        cells = []
        for x in attacks:
            v = R[x]["tpr"].get(n)
            c = num(v, 3)
            if v is not None and v <= EVADE_MARGIN and x == "varx_stealthy":
                c = r"\textbf{" + c + "}"
            cells.append(c)
        L.append(IDS_TEX[n] + " & " + " & ".join(cells) + r" \\")
        if n == LEARNED[-1]:
            L.append(r"\midrule")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    (out / "tab_ids.tex").write_text("\n".join(L) + "\n")

    # ----------------------------------------------- Table: attack potential
    L = [r"% generated by make_tables.py -- do not edit by hand",
         r"\begin{table}[t]", r"\centering",
         r"\caption{Attack potential on the five factors of ISO/IEC 18045 "
         r"with the values of ISO/SAE 21434 Table~G.6, and the attack "
         r"feasibility rating obtained from Table~G.7. A lower sum denotes a "
         r"less capable adversary and therefore a higher feasibility rating.}",
         r"\label{tab:ap}",
         r"\setlength{\tabcolsep}{3.5pt}\scriptsize",
         r"\begin{tabular}{lrrrrrrl}", r"\toprule",
         r"Attack & ET & SE & KoIC & WoO & Eq & Sum & Feasibility \\",
         r"\midrule"]
    for x in attacks:
        d = R[x]
        L.append(f"{NARROW[x]} & " + " & ".join(str(v) for v in d["ap"]) +
                 f" & {d['apsum']} & {d['feas']} \\\\")
    L += [r"\bottomrule", r"\end{tabular}",
          r"\\[2pt]\scriptsize ET elapsed time; SE specialist expertise; "
          r"KoIC knowledge of the item or component; WoO window of "
          r"opportunity; Eq equipment.",
          r"\end{table}"]
    (out / "tab_attack_potential.tex").write_text("\n".join(L) + "\n")

    # --------------------------------------------------------- Table: risk
    L = [r"% generated by make_tables.py -- do not edit by hand",
         r"\begin{table}[t]", r"\centering",
         r"\caption{Risk values. $R$ applies the risk matrix of ISO/SAE 21434 "
         r"Table~H.8 to the measured impact and feasibility ratings and "
         r"ignores detection. $R_{\mathrm{res}}$ applies the same matrix after "
         r"the impact rating is bounded by the lane-keeping requirement "
         r"whenever an actionable alarm precedes the first boundary crossing. "
         r"$R_{\det}$ applies the formula $R=1+I\cdot F\cdot E$ with the "
         r"measured evasion factor $E=1-\max_j \mathrm{TPR}_j$.}",
         r"\label{tab:risk}",
         r"\setlength{\tabcolsep}{3pt}\scriptsize",
         r"\begin{tabular}{llcrcrcr}", r"\toprule",
         r"Attack & Impact & Feas. & $R$ & Det. & $R_{\mathrm{res}}$ & $E$ "
         r"& $R_{\det}$ \\", r"\midrule"]
    for x in attacks:
        d = R[x]
        L.append(f"{NARROW[x]} & {d['imp']} & {d['feas']} & {d['r_base']} & "
                 f"{'yes' if d['detected'] else 'no'} & {d['r_res']} & "
                 f"{d['E']:.2f} & {d['r_det']:.2f} \\\\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (out / "tab_risk.tex").write_text("\n".join(L) + "\n")

    # ------------------------------------------------------ values.tex
    V = [r"% generated by make_tables.py -- every in-text number lives here",
         r"% usage: \input{tables/values} in the preamble, then e.g. \MfPeak"]

    def mac(name, val):
        V.append(r"\newcommand{\%s}{%s}" % (name, val))

    mac("NSeeds", str(len(a.seeds)))
    mac("SeedList", ", ".join(str(s) for s in a.seeds))
    mac("Ndep", str(meta.get("n_dep", "")))
    mac("Konset", str(meta.get("k0", "")))
    mac("Ts", f"{1000*meta.get('Ts', 0.001):.0f}")
    mac("VarxP", str(meta.get("p", "")))
    tv, tm = meta.get("tau_varx"), meta.get("tau_mb")
    if tv and tm:
        mac("TauVarx", f"{tv:.4f}")
        mac("TauKf", f"{tm:.4f}")
        mac("TauGap", f"{100*abs(tv-tm)/tm:.2f}")
        mac("InjOffset", f"{R['varx_stealthy']['strength']*tv:.3f}")
    mac("HalfLane", f"{meta.get('half_lane', HALF_LANE):.1f}")
    mac("HorizonSec", f"{meta.get('n_dep', 12000)*meta.get('Ts', 0.001):.0f}")
    mac("OnsetSec", f"{meta.get('k0', 2400)*meta.get('Ts', 0.001):.1f}")
    mac("PostOnsetSec",
        f"{(meta.get('n_dep',12000)-meta.get('k0',2400))*meta.get('Ts',0.001):.1f}")
    mac("FprPct", f"{100*FPR_ALPHA:.0f}")
    mac("EvadeMargin", f"{EVADE_MARGIN:.2f}")
    mac("Actionable", f"{ACTIONABLE:.2f}")
    for x in attacks:
        d, m = R[x], MACRO[x]
        mac(m + "Peak", num(d["peak"], 2))
        mac(m + "PeakLo", num(d["peak_lo"], 2))
        mac(m + "PeakHi", num(d["peak_hi"], 2))
        mac(m + "Dwell", num(d["dwell"], 2))
        mac(m + "DwellMax", num(d["dwell_max"], 2))
        mac(m + "Texit", num(d["t_dep"], 2))
        mac(m + "Sev", d["sev"])
        mac(m + "Imp", d["imp"])
        mac(m + "APsum", str(d["apsum"]))
        mac(m + "Feas", d["feas"])
        mac(m + "Risk", str(d["r_base"]))
        mac(m + "RiskRes", str(d["r_res"]))
        mac(m + "RiskDet", f"{d['r_det']:.2f}")
        mac(m + "Evade", f"{d['E']:.2f}")
        mac(m + "BestTpr", num(d["best"], 3))
        mac(m + "BestTprPct", num(100 * d["best"], 1))
        mac(m + "WorstSeedPct", num(100 * d["worst_seed"], 1))
        mac(m + "Strength", f"{d['strength']:g}")
        for n in present_ids:
            v = d["tpr"].get(n)
            mac(m + "Tpr" + IDS_MACRO[n], num(v, 3))
            mac(m + "TprPct" + IDS_MACRO[n], num(100 * v if v is not None else None, 1))
        for n in LEARNED:
            v = d["auroc"].get(n)
            mac(m + "Auroc" + IDS_MACRO[n], num(v, 3))
        if d["first_alarm"] is not None:
            mac(m + "FirstAlarm", num(d["first_alarm"], 3))
    # comparisons that the argument rests on
    mf, mb = R["varx_stealthy"], R["model_based_stealthy"]
    mac("MfVsMbPeakPct", f"{abs(100*(mf['peak']-mb['peak'])/mb['peak']):.2f}")
    mac("MfApGap", str(mb["apsum"] - mf["apsum"]))
    ev = [v for x in attacks if not R[x]["detected"] for v in R[x]["best_per_seed"]]
    de = [v for x in attacks if R[x]["detected"] and R[x]["imp"] != "Negligible"
          for v in R[x]["best_per_seed"]]
    if ev and de:
        mac("PartitionLo", num(max(ev), 3))
        mac("PartitionHi", num(min(de), 3))
    succ = [x for x in attacks
            if R[x]["best"] <= EVADE_MARGIN and R[x]["peak"] > HALF_LANE]
    mac("NumSuccessful", str(len(succ)))
    if sweep:
        fs = sorted({f for (x, f) in sweep if x == "varx_stealthy"})
        if fs:
            mac("SweepLo", f"{min(fs):g}")
            mac("SweepHi", f"{max(fs):g}")
            pk_hi = mean([v[0] for v in sweep[("varx_stealthy", max(fs))]])
            mac("SweepPeakHi", num(pk_hi, 2))
    (out / "values.tex").write_text("\n".join(V) + "\n")

    # ------------------------------------------------------------- summary
    S = [f"seeds pooled: {a.seeds}   attacks: {', '.join(attacks)}",
         f"monitors: {', '.join(present_ids)}", ""]
    for x in attacks:
        d = R[x]
        S.append(f"{LABEL[x]}")
        S.append(f"   peak {num(d['peak'],3)} m  (range {num(d['peak_lo'],3)}"
                 f"-{num(d['peak_hi'],3)})   outside {num(d['dwell'],3)} s   "
                 f"exit at {num(d['t_dep'],3)} s   severity {d['sev']} / {d['imp']}")
        S.append("   alarm rates: " + "  ".join(
            f"{n}={num(d['tpr'][n],3)}" for n in present_ids))
        S.append(f"   AP {d['ap']} = {d['apsum']} -> {d['feas']};  "
                 f"detected={d['detected']}  first actionable alarm="
                 f"{num(d['first_alarm'],3)} s  interrupted={d['interrupted']}")
        S.append(f"   R={d['r_base']}   R_res={d['r_res']} (residual impact "
                 f"{d['res_imp']})   E={d['E']:.3f}   R_det={d['r_det']:.2f}")
        S.append("")
    S.append("ranking by R_det: " + " > ".join(
        f"{x}({R[x]['r_det']:.2f})" for x in sorted(attacks,
                                                    key=lambda z: -R[z]['r_det'])))
    (out / "summary.txt").write_text("\n".join(S) + "\n")

    print("\n".join(S))
    for f in ("tab_impact.tex", "tab_ids.tex", "tab_attack_potential.tex",
              "tab_risk.tex", "values.tex", "summary.txt"):
        print(f"-> {out/f}")
    print("\nAdd to the preamble:  \\usepackage{booktabs,makecell}"
          "  and  \\input{tables/values}")


if __name__ == "__main__":
    main()
