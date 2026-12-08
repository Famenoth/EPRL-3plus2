#!/usr/bin/env python3
"""
Automatic-differentiation gradient and Hessian of the holomorphic EPRL
action S_C at the two real critical points of the symmetric (3+2) family.

The local group chart uses the Taylor polynomial of exp(M) through degree 4.
At the origin this has the same first and second derivatives as the exact
matrix exponential, so the reported gradient and Hessian at the base point
are unaffected by truncation. The action is evaluated in the stated local
logarithm branches; individual imaginary parts can differ by 2*pi multiples
under equivalent branch conventions.

Coordinates (44 complex): 12 for g_a = g_a^* exp(x_a.sigma/2), 12 for
g~_a = g~_a^* exp(y_a.sigma/2) (a=0..3), 10 affine coordinates for z_ab and 10 for
w_ab (pivot component normalised to 1). g_4 = g~_4 = 1.
Requires regge_phase_sweep.py in the same directory.
"""
import numpy as np, itertools, sys
import jax, jax.numpy as jnp
jax.config.update("jax_enable_x64", True)
from regge_phase_sweep import (geometry, tetra_frame, lift, face_normal, spinor, Jm, sig, RHO_L)

def critical_data(jS, jL):
    rho = jL / jS
    jab = lambda a, b: jS if ((a < 3) == (b < 3)) else jL
    V = geometry(rho)
    fr = [tetra_frame(V, a) for a in range(5)]
    Ms = [f[0] for f in fr]
    M4i = np.linalg.inv(Ms[4])
    g0 = [lift(M4i @ Ms[a]) for a in range(5)]
    g1 = [np.linalg.inv(g.conj().T) for g in g0]
    eps = [-1, -1, -1, 1, 1]
    xi = {(a, b): spinor(eps[a] * face_normal(V, Ms, a, b))
          for a in range(5) for b in range(5) if a != b}
    return g0, g1, xi, jab

def build(gs, xi, jab, gam):
    pairs = list(itertools.combinations(range(5), 2))
    sg = [jnp.array(s) for s in sig[1:]]
    # reference spinors and charts
    zref = {}; piv = {}; zc0 = []; wc0 = []
    for (a, b) in pairs:
        z = np.linalg.inv(gs[a].conj().T) @ xi[a, b]
        p = int(np.argmax(abs(z))); piv[a, b] = p
        z = z / z[p]; zref[a, b] = z
        zc0.append(z[1 - p]); wc0.append(np.conj(z[1 - p]))
    gstar = [jnp.array(g) for g in gs]
    gts = [jnp.array(g.conj().T) for g in gs]
    Jxi = {k: jnp.array(Jm(v)) for k, v in xi.items()}
    xij = {k: jnp.array(v) for k, v in xi.items()}
    I2 = jnp.eye(2, dtype=complex)
    def expo(x):
        M = 0.5 * (x[0]*sg[0] + x[1]*sg[1] + x[2]*sg[2])
        M2 = M @ M
        return I2 + M + M2/2 + M2 @ M/6 + M2 @ M2/24
    def S(v):
        x = v[0:12].reshape(4, 3); y = v[12:24].reshape(4, 3)
        zc = v[24:34]; wc = v[34:44]
        g = [gstar[a] @ expo(x[a]) for a in range(4)] + [gstar[4]]
        gt = [gts[a] @ expo(y[a]) for a in range(4)] + [gts[4]]
        tot = 0.0 + 0.0j
        for n, (a, b) in enumerate(pairs):
            p = piv[a, b]
            z = jnp.array([1.0 + 0j, 1.0 + 0j]).at[p].set(1.0).at[1 - p].set(zc[n])
            w = jnp.array([1.0 + 0j, 1.0 + 0j]).at[p].set(1.0).at[1 - p].set(wc[n])
            A = w @ g[a] @ xij[a, b]
            B = jnp.conj(Jxi[b, a]) @ gt[b] @ z
            X = w @ g[a] @ gt[a] @ z
            Y = w @ g[b] @ gt[b] @ z
            tot = tot + jab(a, b) * (2*jnp.log(A) + 2*jnp.log(B)
                                     - (1 + 1j*gam)*jnp.log(X) - (1 - 1j*gam)*jnp.log(Y))
        return tot
    v0 = jnp.array(np.concatenate([np.zeros(24), zc0, wc0]), dtype=complex)
    return S, v0

def analyse(jS, jL, gam, which=0):
    if jS <= 0 or jL <= 0:
        raise ValueError("jS and jL must be positive")
    rho = jL / jS
    if not (RHO_L < rho < 1.0):
        raise ValueError(f"rho must lie in ({RHO_L:.12f}, 1); got {rho:.12f}")
    if which not in (0, 1):
        raise ValueError("which must be 0 or 1")
    g0, g1, xi, jab = critical_data(jS, jL)
    gs = g0 if which == 0 else g1
    S, v0 = build(gs, xi, jab, gam)
    grad = jax.grad(S, holomorphic=True)(v0)
    H = np.array(jax.hessian(S, holomorphic=True)(v0))
    sv = np.linalg.svd(H, compute_uv=False)
    return dict(rho=jL/jS, grad=float(np.max(np.abs(grad))), smin=sv[-1], smax=sv[0],
                kappa=sv[0]/sv[-1], asym=np.linalg.norm(H-H.T)/np.linalg.norm(H),
                S=complex(S(v0)))

if __name__ == "__main__":
    import json
    from pathlib import Path
    import platform
    import scipy

    params = {"jS": 20, "jL": 19, "gamma": 0.7}
    print("Validation point: j_S=20, j_L=19, gamma=0.7")
    print("The values below are computed by this run (not hard-coded manuscript targets).")
    results = {}
    for w in (0, 1):
        r = analyse(params["jS"], params["jL"], params["gamma"], w)
        results[f"solution_{w}"] = {
            "rho": r["rho"], "gradient_inf_norm": r["grad"],
            "hessian_singular_min": r["smin"], "hessian_singular_max": r["smax"],
            "hessian_condition_number": r["kappa"],
            "hessian_relative_symmetry_defect": r["asym"],
            "action_real": float(r["S"].real), "action_imag": float(r["S"].imag)
        }
        print(f" solution {w}: |grad|max={r['grad']:.1e} smin={r['smin']:.6f} smax={r['smax']:.6f} "
              f"kappa={r['kappa']:.3f} asym={r['asym']:.1e}  S={r['S']:.6f}")

    report = {
        "purpose": "Reproducible AD gradient/Hessian audit at both real critical points",
        "parameters": params,
        "coordinate_system": {
            "complex_coordinates": 44,
            "group_coordinates": "g_a and tilde_g_a, a=0,...,3; g_4=tilde_g_4=I",
            "projective_coordinates": "10 z coordinates and 10 w coordinates in fixed affine pivot charts",
            "group_chart": "degree-4 Taylor polynomial of the matrix exponential",
            "derivative_scope": "At the zero chart displacement, first and second derivatives agree with the exact matrix exponential chart",
            "differentiation": "jax.grad and jax.hessian with holomorphic=True; JAX x64 enabled"
        },
        "software": {
            "python": platform.python_version(), "numpy": np.__version__,
            "scipy": scipy.__version__, "jax": jax.__version__
        },
        "results": results,
        "interpretation": (
            "These are AD derivatives of the holomorphic action in the specified local charts. "
            "They are numerical reproducibility checks, not by themselves an analytic proof "
            "of stationarity. Imaginary action values are branch-dependent."
        )
    }
    out = Path(__file__).resolve().parent / "hessian_scan_validation.json"
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(f"Saved machine-readable report: {out.name}")
