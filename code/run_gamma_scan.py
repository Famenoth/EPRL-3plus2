#!/usr/bin/env python3
"""Recompute the gamma robustness scan (4 gamma x 2 parity branches x 2 sides).

From the package root:
    python code/run_gamma_scan.py

The default reproduces the historical absolute-residual convention for the
full Newton solves (rtol=0, atol=2e-14), while recording all tolerances in
JSON/CSV. To test a different solver policy, pass e.g.
    --solver-rtol 1e-12 --solver-atol 1e-14
The full run uses 4000 random starts per reduced system and can take a while.
"""
import argparse
import csv
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
LS_SCRIPT = ROOT / "code" / "ls_bifurcation.py"
DEFAULT_GAMMAS = [0.1, 0.5, 1.0, 2.5]
MU_ABOVE = 1.27e-6
MU_BELOW = -7.3e-7


def slug(x):
    return str(x).replace(".", "p").replace("-", "m")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--gammas", type=float, nargs="+", default=DEFAULT_GAMMAS)
    ap.add_argument("--starts", type=int, default=4000)
    ap.add_argument("--jS", type=float, default=20.0)
    ap.add_argument("--solver-rtol", type=float, default=0.0)
    ap.add_argument("--solver-atol", type=float, default=2e-14)
    ap.add_argument("--polish-atol", type=float, default=2e-14)
    ap.add_argument("--root-tolerance", type=float, default=1e-8)
    ap.add_argument("--output-dir", default="results/gamma_scan/recomputed")
    opt = ap.parse_args()

    outdir = (ROOT / opt.output_dir).resolve()
    outdir.mkdir(parents=True, exist_ok=True)
    all_lifts = []
    summaries = []
    tolerance_rows = []

    for gamma in opt.gammas:
        for branch in (0, 1):
            for side, mu in (("above", MU_ABOVE), ("below", MU_BELOW)):
                prefix = outdir / f"g{slug(gamma)}_b{branch}_{side}"
                cmd = [sys.executable, str(LS_SCRIPT),
                       "--branch", str(branch), "--gamma", str(gamma),
                       "--jS", str(opt.jS), f"--mu={mu}",
                       "--starts", str(opt.starts), "--out", str(prefix),
                       "--solver-rtol", str(opt.solver_rtol),
                       "--solver-atol", str(opt.solver_atol),
                       "--polish-atol", str(opt.polish_atol),
                       "--root-tolerance", str(opt.root_tolerance)]
                log_path = Path(str(prefix) + ".log")
                with log_path.open("w") as log:
                    subprocess.run(cmd, cwd=ROOT, stdout=log,
                                   stderr=subprocess.STDOUT, check=True)
                csv_path = Path(str(prefix) + ".csv")
                with csv_path.open(newline="") as f:
                    rows = list(csv.DictReader(f))
                for row in rows:
                    row.update(gamma=gamma, branch=branch, side=side, mu=mu)
                    all_lifts.append(row)
                summary_path = Path(str(prefix) + "_summary.json")
                summary = json.loads(summary_path.read_text())
                summary.update(gamma=gamma, branch=branch, side=side, mu=mu)
                summaries.append(summary)
                tolerance_rows.append(dict(
                    gamma=gamma, branch=branch, side=side,
                    solver_rtol=opt.solver_rtol, solver_atol=opt.solver_atol,
                    polish_atol=opt.polish_atol,
                    root_tolerance=opt.root_tolerance,
                    starts=opt.starts,
                    summary_file=summary_path.name,
                    lift_file=csv_path.name,
                    log_file=log_path.name))
                print(f"completed gamma={gamma} branch={branch} side={side}: "
                      f"{summary['roots_found']} roots, "
                      f"{summary['lifted']} lifts")

    # All lifted roots with explicit solver metadata.
    lift_path = outdir / "gamma_scan_all_lifts_recomputed.csv"
    if all_lifts:
        fields = list(all_lifts[0])
        with lift_path.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader(); w.writerows(all_lifts)

    # One aggregate row per (gamma, parity branch), combining both sides.
    aggregate = []
    for gamma in opt.gammas:
        for branch in (0, 1):
            group = [r for r in all_lifts
                     if float(r["gamma"]) == gamma and int(r["branch"]) == branch]
            rec = dict(gamma=gamma, branch=branch)
            for side in ("above", "below"):
                part = [r for r in group if r["side"] == side]
                real = [r for r in part if float(r["reality_defect"]) < 1e-8]
                complex_rows = [r for r in part if float(r["reality_defect"]) >= 1e-8]
                rec[f"real_{side}"] = len(real)
                rec[f"complex_{side}"] = len(complex_rows)
                if complex_rows:
                    vals = [float(r["ReS"]) for r in complex_rows]
                    rec[f"ReS_complex_{side}_min"] = min(vals)
                    rec[f"ReS_complex_{side}_max"] = max(vals)
                else:
                    rec[f"ReS_complex_{side}_min"] = None
                    rec[f"ReS_complex_{side}_max"] = None
            ss = [s for s in summaries if s["gamma"] == gamma and
                  s["branch"] == branch and s["side"] == "above"]
            if ss:
                s = ss[0]
                rec["sigma3_over_sigma2"] = s.get("sigma3_over_sigma2")
                rec["sigma3"] = s.get("sigma_third_smallest")
                rec["sigma2"] = s.get("sigma_second_smallest")
                rec["sigma1"] = s.get("sigma_smallest")
                rec["mixed_cubic_ratio"] = s.get("mixed_to_diagonal_cubic_ratio")
            rec["max_lift_residual"] = max(
                (float(r["residual"]) for r in group), default=None)
            aggregate.append(rec)

    summary_path = outdir / "gamma_scan_summary_recomputed.csv"
    if aggregate:
        with summary_path.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(aggregate[0]))
            w.writeheader(); w.writerows(aggregate)
    tol_path = outdir / "gamma_scan_tolerances_recomputed.csv"
    with tol_path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(tolerance_rows[0]))
        w.writeheader(); w.writerows(tolerance_rows)

    manifest = dict(gammas=opt.gammas, branches=[0, 1], sides=["above", "below"],
                    starts=opt.starts, jS=opt.jS, solver_rtol=opt.solver_rtol,
                    solver_atol=opt.solver_atol, polish_atol=opt.polish_atol,
                    root_tolerance=opt.root_tolerance,
                    all_lifts_csv=lift_path.name,
                    summary_csv=summary_path.name,
                    tolerances_csv=tol_path.name)
    (outdir / "run_manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"Wrote recomputed gamma scan to {outdir}")


if __name__ == "__main__":
    main()
