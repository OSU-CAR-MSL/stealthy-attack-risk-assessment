#!/usr/bin/env python
# coding: utf-8
"""
=============================================================================
 collect_results.py  --  assemble the master results table from all stages.

 Merges per-attack impact (operating points), CANet/INDRA detection, and the
 ISO/SAE 21434 risk score into one CSV + a console table, and emits the
 numbers the manuscript placeholders expect (results/paper_values.json).

 Usage:  python collect_results.py --out_dir results
=============================================================================
"""
from __future__ import annotations
import argparse, csv, json
from pathlib import Path
import sae_common as S


def load_csv(p):
    with open(p) as f:
        return list(csv.DictReader(f))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", default="results")
    a = ap.parse_args()
    out = Path(a.out_dir)

    imp_path = out/"operating_points.csv" if (out/"operating_points.csv").exists() else out/"impact.csv"
    impact = {r["attack"]: r for r in load_csv(imp_path)} if imp_path.exists() else {}

    det = {}
    if (out/"ids_results.csv").exists():
        for r in load_csv(out/"ids_results.csv"):
            det.setdefault(r["attack"], {})[r["IDS"]] = r
    risk = {r["attack"]: r for r in load_csv(out/"risk_table.csv")} if (out/"risk_table.csv").exists() else {}

    master = []
    for name in S.ATTACK_ORDER:
        row = {"attack": name, "label": S.ATTACK_LABELS[name]}
        if name in impact:
            row["peak_departure_m"] = impact[name].get("peak_departure_m", "")
            row["dwell_s"] = impact[name].get("dwell_s", "")
            row["strength"] = impact[name].get("strength", "")
        for ids in ("CANet", "INDRA"):
            d = det.get(name, {}).get(ids, {})
            row[f"{ids}_TPR"] = d.get("TPR", "")
            row[f"{ids}_AUROC"] = d.get("AUROC", "")
        if name in risk:
            row["feasibility"] = risk[name]["feasibility"]
            row["AP_total"] = risk[name]["AP_total"]
            row["severity"] = risk[name]["severity"]
            row["risk_value"] = risk[name]["risk_value"]
            row["residual_risk_after_IDS"] = risk[name]["residual_risk_after_IDS"]
        master.append(row)

    fields = ["attack", "label", "strength", "peak_departure_m", "dwell_s",
              "CANet_TPR", "INDRA_TPR", "CANet_AUROC", "INDRA_AUROC",
              "AP_total", "feasibility", "severity", "risk_value", "residual_risk_after_IDS"]
    with open(out/"master_results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader(); w.writerows(master)

    # numbers the LaTeX placeholders expect (filled by hand or by a fill script)
    vals = {}
    if "varx_stealthy" in impact:
        vals["peakDepartVARX"] = impact["varx_stealthy"].get("peak_departure_m", "")
        vals["dwellVARX"] = impact["varx_stealthy"].get("dwell_s", "")
    if "model_based_stealthy" in impact:
        vals["peakDepartMB"] = impact["model_based_stealthy"].get("peak_departure_m", "")
    d = det.get("varx_stealthy", {})
    if d:
        vals["tprCANetVARX"] = d.get("CANet", {}).get("TPR", "")
        vals["tprINDRAVARX"] = d.get("INDRA", {}).get("TPR", "")
    (out/"paper_values.json").write_text(json.dumps(vals, indent=2))

    print(f"{'attack':22s}{'peak[m]':>9}{'CANet':>7}{'INDRA':>7}{'feas':>9}{'risk':>5}{'resid':>6}")
    for r in master:
        print(f"{r['label']:22s}{str(r.get('peak_departure_m','')):>9}"
              f"{str(r.get('CANet_TPR','')):>7}{str(r.get('INDRA_TPR','')):>7}"
              f"{str(r.get('feasibility','')):>9}{str(r.get('risk_value','')):>5}"
              f"{str(r.get('residual_risk_after_IDS','')):>6}")
    print("->", out/"master_results.csv", "and", out/"paper_values.json")


if __name__ == "__main__":
    main()
