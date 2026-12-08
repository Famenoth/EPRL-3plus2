#!/usr/bin/env python3
"""Reproduce the near-threshold Hessian scan on the parity-related real branch.

Run from package root:
    python code/parity_hessian_scan.py
The full continuation path is retained in the CSV; the three rows quoted in
Section 6 are marked by `quoted_point=True`.
"""
import csv
from pathlib import Path
import sys

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import complex_continuation as cc

J_S = 20.0
GAMMA = 0.7
RTOL = 1e-12
ATOL = 1e-14
RHO_L = float(np.sqrt(31) / 6)
# 0.95 -> 0.92797 in steps of 0.00025, then the two closest points.
rhos = list(np.linspace(0.95, 0.92797, 89)) + [0.927961, 0.92796073]
quoted = {0.92797, 0.927961, 0.92796073}

gs, xi0 = cc.real_seed(rhos[0])
gs = [np.linalg.inv(g.conj().T) for g in gs]  # parity partner, branch 1
piv = []
for a, b in cc.PAIRS:
    z = np.linalg.inv(gs[a].conj().T) @ xi0[a, b]
    piv.append(int(np.argmax(np.abs(z))))
state = cc.initial_state(gs, xi0, piv)
S = cc.make_action(piv)
grad = jax.jit(jax.grad(S, holomorphic=True))
hess = jax.jit(jax.hessian(S, holomorphic=True))
zero = jnp.zeros(44, dtype=complex)
rows = []
current = float(rhos[0])
for target in rhos[1:]:
    step = float(target - current)
    backup = {k: np.array(v, copy=True) for k, v in state.items()}
    while True:
        trial_rho = current + step
        data, _ = cc.pack_data(trial_rho, J_S, GAMMA, piv)
        candidate, info = cc.solve_step(S, grad, hess, backup, data,
                                        rtol=RTOL, atol=ATOL, maxiter=120)
        if info.get("ok"):
            break
        step *= 0.5
        if abs(step) < 1e-9:
            raise RuntimeError(f"Continuation stalled near rho={current}: {info}")
    state = candidate
    current = trial_rho
    data, _ = cc.pack_data(current, J_S, GAMMA, piv)
    args = (jnp.array(state["G"]), jnp.array(state["Gt"]),
            jnp.array(state["zc"]), jnp.array(state["wc"])) + data
    H = np.asarray(hess(zero, *args))
    sv = np.linalg.svd(H, compute_uv=False)
    delta = current - RHO_L
    rows.append(dict(rho=current, delta=delta,
                     sigma43=float(sv[-2]), sigma44=float(sv[-1]),
                     sigma44_over_sqrt_delta=float(sv[-1] / np.sqrt(delta)),
                     sigma43_over_sigma44=float(sv[-2] / sv[-1]),
                     gradient_residual=float(info["res"]),
                     solver_rtol=RTOL, solver_atol=ATOL,
                     branch=1, jS=J_S, gamma=GAMMA,
                     quoted_point=any(abs(current-x) < 5e-10 for x in quoted)))

outpath = ROOT / "results" / "parity_hessian_scan.csv"
outpath.parent.mkdir(parents=True, exist_ok=True)
with outpath.open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
print(f"Wrote {len(rows)} rows to {outpath}")
for row in rows:
    if row["quoted_point"]:
        print(row)
