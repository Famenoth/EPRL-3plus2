#!/usr/bin/env python3
"""Reproduce Table \\ref{tab:hess} of the EPRL (3+2) manuscript."""
import csv
import hessian_scan as hs

RHOS = [0.9280, 0.9285, 0.9300, 0.9500, 0.9900, 0.9990]
JS = 1.0e4
GAMMA = 0.7

rows = []
for rho in RHOS:
    row = {"rho": rho}
    for branch in (0, 1):
        result = hs.analyse(JS, rho * JS, GAMMA, branch)
        row[f"smin_over_js_branch{branch}"] = float(result["smin"] / JS)
        row[f"smax_over_js_branch{branch}"] = float(result["smax"] / JS)
        row[f"grad_inf_branch{branch}"] = float(result["grad"])
        row[f"hessian_asymmetry_branch{branch}"] = float(result["asym"])
    rows.append(row)
    print(rho, *(f"{row[k]:.10g}" for k in (
        "smin_over_js_branch0", "smin_over_js_branch1",
        "smax_over_js_branch0", "smax_over_js_branch1")))

with open("hessian_table_scan.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
print("Wrote hessian_table_scan.csv")
