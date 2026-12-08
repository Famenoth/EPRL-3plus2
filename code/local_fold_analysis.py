"""Legacy-named diagnostic for the two-soft-mode threshold analysis.

The filename is retained for reproducibility; the calculation does not
assume or establish a generic one-dimensional fold.
"""
import sys
from pathlib import Path
import numpy as np
import jax
import jax.numpy as jnp

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import complex_continuation as cc

jax.config.update("jax_enable_x64", True)

jS = 20.0
gam = 0.7
rL = np.sqrt(31) / 6
rhos = [
    .95,.94,.935,.932,.93,.9295,.929,.9288,.9286,.9284,.9282,.9281,
    .92805,.928,.92799,.92798,.92797,.927965,.927963,.927962,
    .9279615,.927961,.9279608,.92796073
]
gs, xi0 = cc.real_seed(rhos[0])
piv = []
for a, b in cc.PAIRS:
    z = np.linalg.inv(gs[a].conj().T) @ xi0[a,b]
    piv.append(int(np.argmax(abs(z))))
state = cc.initial_state(gs, xi0, piv)
S = cc.make_action(piv)
grad = jax.jit(jax.grad(S, holomorphic=True))
hess = jax.jit(jax.hessian(S, holomorphic=True))

for k, rho in enumerate(rhos):
    data, _ = cc.pack_data(rho, jS, gam, piv)
    if k:
        state, info = cc.solve_step(S, grad, hess, state, data, rtol=1e-12, atol=1e-14, maxiter=60)
    else:
        info = {"ok": True, "res": 0}
    v0 = jnp.zeros(44, dtype=complex)
    args = tuple(jnp.array(state[x]) for x in ("G","Gt","zc","wc"))
    H = np.asarray(hess(v0, *args, *data))
    sv = np.linalg.svd(H, compute_uv=False)
    print(f'{rho:.11f} d={rho-rL:+.3e} ok={info.get("ok")} res={info.get("res",0):.1e} s1={sv[-1]:.5e} s2={sv[-2]:.5e} ratio={sv[-2]/sv[-1]:.5f} reality={cc.reality_defect(state):.3e}', flush=True)

rho = rhos[-1]
data, _ = cc.pack_data(rho, jS, gam, piv)
v0 = jnp.zeros(44, dtype=complex)
args = tuple(jnp.array(state[x]) for x in ("G","Gt","zc","wc"))
H = np.asarray(hess(v0, *args, *data))
U, sv, Vh = np.linalg.svd(H)
Q = Vh.conj().T[:, -2:]

h = 1e-6
Fp = np.asarray(grad(v0, *args, *cc.pack_data(rho+h,jS,gam,piv)[0]))
Fm = np.asarray(grad(v0, *args, *cc.pack_data(rho-h,jS,gam,piv)[0]))
Fmu = (Fp-Fm)/(2*h)
avec = Q.T @ Fmu
T = np.zeros((2,2,2), complex)
for j in range(2):
    qj = jnp.array(Q[:,j])
    def Hq(v):
        return jax.jvp(lambda vv: jax.grad(S,holomorphic=True)(vv,*args,*data),
                       (v,), (qj,))[1]
    for k in range(2):
        d3 = jax.jvp(Hq, (v0,), (jnp.array(Q[:,k]),))[1]
        for i in range(2):
            T[i,j,k] = np.dot(Q[:,i], np.asarray(d3))

print("NEAR THRESHOLD PROJECTED", flush=True)
print("rho", rho, "delta", rho-rL, "singular", sv[-2:], flush=True)
print("A", avec, "norm", np.linalg.norm(avec), flush=True)
print("T", T, "norm", np.linalg.norm(T), flush=True)
print("Qbilinear", Q.T@Q, flush=True)
B = Q.T @ Q
c = np.sqrt(np.diag(B))
An = avec/c
Tn = np.empty_like(T)
for i in range(2):
    for j in range(2):
        for k in range(2):
            Tn[i,j,k] = T[i,j,k]/(c[i]*c[j]*c[k])
print("bilinearly normalized A", An, flush=True)
print("bilinearly normalized T", Tn, flush=True)
for i in range(2):
    K = -2*An[i]/Tn[i,i,i]
    print(f"K_{i+1} = {K} (abs={abs(K):.6f})", flush=True)

np.savez(HERE.parent/"results"/"local_degeneracy_data_reproduced.npz", Q=Q, H=H, sv=sv, A=avec, T=T, rho=rho)
