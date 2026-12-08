#!/usr/bin/env python3
"""Generate the two-chart complex-continuation dataset used in the manuscript.

Run from the package root with:
    python code/generate_complex_continuation_results.py
The continuation follows only the two trajectories seeded by the real parity
pair; it is not a global search for complex critical points.
"""
import csv
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import complex_continuation as cc

RHO_TARGETS = [0.92795, 0.927945, 0.92794, 0.927935, 0.92793,
               0.927925, 0.92792, 0.927915, 0.92791, 0.927905, 0.92790]
RHOS = [0.95] + RHO_TARGETS
J_S = 20.0
GAMMA = 0.7
RTOL = 1e-12
ATOL = 1e-14

rows = []
for branch in (0, 1):
    for row in cc.run(branch=branch, jS=J_S, gam=GAMMA, rhos=RHOS,
                      rtol=RTOL, atol=ATOL, min_step=1e-9):
        delta = float(np.sqrt(31) / 6 - row["rho"])
        if delta <= 0:
            continue
        out = dict(row)
        out.update(branch=branch, delta=delta,
                   D_over_sqrt_delta=row["reality"] / np.sqrt(delta),
                   minus_ReS_over_delta32=-row["ReS"] / delta**1.5,
                   solver_rtol=RTOL, solver_atol=ATOL,
                   jS=J_S, gamma=GAMMA)
        rows.append(out)

outpath = ROOT / "results" / "complex_continuation_results.csv"
outpath.parent.mkdir(parents=True, exist_ok=True)
with outpath.open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
print(f"Wrote {len(rows)} rows to {outpath}")
for branch in (0, 1):
    subset = [r for r in rows if r["branch"] == branch]
    print(f"branch {branch}: D/sqrt(delta) range = "
          f"{min(r['D_over_sqrt_delta'] for r in subset):.6f}--"
          f"{max(r['D_over_sqrt_delta'] for r in subset):.6f}; "
          f"-ReS/delta^(3/2) range = "
          f"{min(r['minus_ReS_over_delta32'] for r in subset):.6f}--"
          f"{max(r['minus_ReS_over_delta32'] for r in subset):.6f}")
