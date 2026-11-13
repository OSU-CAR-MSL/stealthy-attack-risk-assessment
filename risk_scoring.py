#!/usr/bin/env python
# coding: utf-8
"""
=============================================================================
 risk_scoring.py
 ---------------------------------------------------------------------------
 Stage 3: ISO/SAE 21434 risk scoring (Safety-dominant) for every attack.

 Feasibility: ISO/IEC 18045 attack-potential approach as adopted by
 ISO/SAE 21434 (Annex). Five axes, points summed -> attack-potential band ->
 attack-feasibility rating. (Higher potential required => lower feasibility.)

 Impact: Safety severity S0-S3 from the peak lateral departure and dwell
 (sign-off D defaults; editable below).

 Risk value: ISO/SAE 21434 risk matrix (1..5) from impact x feasibility.
 Residual risk after IDS: an attack that CANet/INDRA detect is treated as
 mitigated by the IDS control; one that stays at nominal detection is not.

 ===  THE PER-AXIS SCORES BELOW ARE THE AUTHOR'S RUBRIC AND MUST BE   ===
 ===  REVIEWED.  They encode the paper's central feasibility argument. ===

 Produces:  results/risk_table.csv   (Tables T3 + T4)

 Usage:  python risk_scoring.py --out_dir results
=============================================================================
"""
from __future__ import annotations
import argparse, csv
from pathlib import Path

import sae_common as S

# ---------------------------------------------------------------------------
# ISO/IEC 18045 attack-potential points (as adopted in ISO/SAE 21434 Annex).
# Each axis maps a level to a point value; the paper's Table T3 lists these.
# ---------------------------------------------------------------------------
POINTS = {
    "elapsed_time":   {"<=1 day": 0, "<=1 week": 1, "<=1 month": 4, "<=6 months": 17, ">6 months": 19},
    "expertise":      {"layman": 0, "proficient": 3, "expert": 6, "multiple experts": 8},
    "knowledge":      {"public": 0, "restricted": 3, "confidential": 7, "strictly confidential": 11},
    "window":         {"unlimited": 0, "easy": 1, "moderate": 4, "difficult": 10},
    "equipment":      {"standard": 0, "specialized": 4, "bespoke": 7, "multiple bespoke": 9},
}

# Attack-potential total -> attack-feasibility rating (ISO/SAE 21434 Annex).
def feasibility_rating(total):
    if total <= 13:
        return "High", 4
    if total <= 19:
        return "Medium", 3
    if total <= 24:
        return "Low", 2
    return "Very Low", 1

# ---------------------------------------------------------------------------
# Per-attack rubric (levels per axis).  REVIEW THESE.
# The model-free attack is Public knowledge + Proficient (data-driven, no
# control-theoretic plant derivation); the model-based baseline requires
# Confidential item knowledge (plant/estimator matrices) + Expert skill.
# ---------------------------------------------------------------------------
RUBRIC = {
    "varx_stealthy":        dict(elapsed_time="<=1 week", expertise="proficient",
                                 knowledge="public", window="moderate", equipment="standard"),
    "model_based_stealthy": dict(elapsed_time="<=1 month", expertise="expert",
                                 knowledge="confidential", window="moderate", equipment="standard"),
    "dos":                  dict(elapsed_time="<=1 day", expertise="layman",
                                 knowledge="public", window="easy", equipment="standard"),
    "fuzzing":              dict(elapsed_time="<=1 day", expertise="layman",
                                 knowledge="public", window="easy", equipment="standard"),
    "spoofing":             dict(elapsed_time="<=1 day", expertise="proficient",
                                 knowledge="public", window="easy", equipment="standard"),
    "replay":               dict(elapsed_time="<=1 week", expertise="proficient",
                                 knowledge="public", window="moderate", equipment="standard"),
    "plateau":              dict(elapsed_time="<=1 day", expertise="layman",
                                 knowledge="public", window="easy", equipment="standard"),
    "gaussian":             dict(elapsed_time="<=1 day", expertise="layman",
                                 knowledge="public", window="easy", equipment="standard"),
}

# ---------------------------------------------------------------------------
# Safety severity from vehicle-behaviour impact (sign-off D defaults).
# ---------------------------------------------------------------------------
def safety_severity(peak_m, dwell_s, half_lane=S.HALF_LANE):
    if peak_m > half_lane and dwell_s > 1.0:
        return "S3", 4         # sustained lane-corridor breach: loss of control
    if peak_m > half_lane:
        return "S2", 3         # transient breach
    if peak_m > 0.5*half_lane:
        return "S1", 2
    return "S0", 1

# ISO/SAE 21434-style risk matrix: risk = clip(1 + (impact_level-1)+(feas_level-1), 1..5)
def risk_value(impact_level, feas_level):
    return int(min(5, max(1, 1 + (impact_level-1) + (feas_level-1))))


def load_csv(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", default="results")
    a = ap.parse_args()
    out = Path(a.out_dir)

    # impact: prefer operating_points.csv (selected points); fall back to impact.csv
    impact_path = out/"operating_points.csv"
    if not impact_path.exists():
        impact_path = out/"impact.csv"
    impact = {r["attack"]: r for r in load_csv(impact_path)}

    # detection: max TPR over the whole monitoring suite (learned detectors,
    # classical residual monitor, availability monitor) per attack.
    det = {}
    idsp = out/"ids_results.csv"
    if idsp.exists():
        for r in load_csv(idsp):
            if r["IDS"] in ("CANet", "INDRA", "ChiSq", "Liveness"):
                det.setdefault(r["attack"], 0.0)
                det[r["attack"]] = max(det[r["attack"]], float(r["TPR"]))

    rows = []
    for name in S.ATTACK_ORDER:
        if name not in impact:
            continue
        axes = RUBRIC[name]
        pts = {ax: POINTS[ax][axes[ax]] for ax in POINTS}
        total = sum(pts.values())
        feas, feas_lvl = feasibility_rating(total)
        peak = float(impact[name]["peak_departure_m"]); dwell = float(impact[name]["dwell_s"])
        sev, sev_lvl = safety_severity(peak, dwell)
        risk = risk_value(sev_lvl, feas_lvl)
        tpr = det.get(name, float("nan"))
        detected = (tpr >= S.FPR_ALPHA + 0.05) if tpr == tpr else None   # nan-safe
        residual = risk if (detected is False or detected is None) else 1
        rows.append(dict(
            attack=name, label=S.ATTACK_LABELS[name],
            a_ET=pts["elapsed_time"], a_SE=pts["expertise"], a_KoI=pts["knowledge"],
            a_WoO=pts["window"], a_Eq=pts["equipment"], AP_total=total,
            feasibility=feas, feas_level=feas_lvl,
            peak_departure_m=round(peak, 3), dwell_s=round(dwell, 3),
            severity=sev, sev_level=sev_lvl,
            CANet_INDRA_TPR=(round(tpr, 3) if tpr == tpr else "n/a"),
            detected=("yes" if detected else ("no" if detected is False else "n/a")),
            risk_value=risk, residual_risk_after_IDS=residual))
    with open(out/"risk_table.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    # console view
    print(f"{'attack':22s}{'AP':>4}{'feas':>9}{'sev':>5}{'TPR':>7}{'risk':>6}{'resid':>7}")
    for r in rows:
        print(f"{r['label']:22s}{r['AP_total']:>4}{r['feasibility']:>9}{r['severity']:>5}"
              f"{str(r['CANet_INDRA_TPR']):>7}{r['risk_value']:>6}{r['residual_risk_after_IDS']:>7}")
    print("->", out/"risk_table.csv")


if __name__ == "__main__":
    main()
