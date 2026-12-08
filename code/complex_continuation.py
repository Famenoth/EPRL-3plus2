#!/usr/bin/env python3
"""Newton continuation from the two parity-related Lorentzian seeds.

The two seed trajectories can converge to the same complex critical point
below rhoL. This routine follows those trajectories only; it does not
enumerate the full complex critical set. The independent two-mode reduction
and root-lifting routine in ls_bifurcation.py is needed to recover the second
complex member found in the local analysis.
"""
import itertools, sys
import numpy as np
import jax, jax.numpy as jnp
from scipy.linalg import expm
import regge_phase_sweep as rp

jax.config.update("jax_enable_x64", True)
PAIRS=list(itertools.combinations(range(5),2))
EPS=[-1,-1,-1,1,1]
SGN=[-1,1,-1,-1,1]
SG=[jnp.array(s) for s in rp.sig[1:]]
I2=jnp.eye(2,dtype=complex)

def edges2(rho):
    a2=4/np.sqrt(3); b2=a2/4+4*rho**2/a2
    c2=2*b2+2*np.sqrt(b2**2-4)
    D=np.zeros((5,5))
    for i,j in itertools.combinations(range(5),2):
        D[i,j]=D[j,i]=a2 if (i<3 and j<3) else (c2 if (i>=3 and j>=3) else b2)
    return D

def intrinsic_normals(rho):
    D=edges2(rho); out={}
    for a in range(5):
        idx=[i for i in range(5) if i!=a]
        Gm=np.array([[(D[idx[0],idx[i]]+D[idx[0],idx[j]]-D[idx[i],idx[j]])/2
                      for j in (1,2,3)] for i in (1,2,3)])
        L=np.linalg.cholesky(Gm)
        p={idx[0]:np.zeros(3)}
        for k,i in enumerate((1,2,3)): p[idx[i]]=L[k]
        for b in range(5):
            if b==a: continue
            face=[i for i in idx if i!=b]
            n=np.cross(p[face[1]]-p[face[0]],p[face[2]]-p[face[0]])
            n/=np.linalg.norm(n)
            if n@(p[face[0]]-p[b])<0: n=-n
            out[a,b]=n*np.array([1,1,SGN[a]])
    return out

def boundary_data(rho):
    nn=intrinsic_normals(rho)
    return {k:rp.spinor(EPS[k[0]]*v) for k,v in nn.items()}

def real_seed(rho):
    V=rp.geometry(rho)
    Ms=[rp.tetra_frame(V,a)[0] for a in range(5)]
    M4i=np.linalg.inv(Ms[4])
    gs=[rp.lift(M4i@Ms[a]) for a in range(5)]
    xi=boundary_data(rho)
    return gs,xi

def jmat(rho,jS):
    J=np.zeros((5,5))
    for a,b in PAIRS:
        J[a,b]=J[b,a]=jS if ((a<3)==(b<3)) else rho*jS
    return J

def expo(x):
    M=.5*(x[0]*SG[0]+x[1]*SG[1]+x[2]*SG[2])
    M2=M@M
    return I2+M+M2/2+M2@M/6+M2@M2/24

def make_action(piv):
    def S(v,G,Gt,zc0,wc0,xi,Jxi,J,gam):
        x=v[:12].reshape(4,3); y=v[12:24].reshape(4,3)
        zc=zc0+v[24:34]; wc=wc0+v[34:44]
        g=[G[a]@expo(x[a]) for a in range(4)]+[G[4]]
        gt=[Gt[a]@expo(y[a]) for a in range(4)]+[Gt[4]]
        total=0j
        for n,(a,b) in enumerate(PAIRS):
            p=piv[n]
            z=jnp.array([1+0j,1+0j]).at[1-p].set(zc[n])
            w=jnp.array([1+0j,1+0j]).at[1-p].set(wc[n])
            A=w@g[a]@xi[a,b]
            B=jnp.conj(Jxi[b,a])@gt[b]@z
            X=w@g[a]@gt[a]@z
            Y=w@g[b]@gt[b]@z
            total=total+J[a,b]*(2*jnp.log(A)+2*jnp.log(B)
                     -(1+1j*gam)*jnp.log(X)-(1-1j*gam)*jnp.log(Y))
        return total
    return S

def pack_data(rho,jS,gam,piv):
    xib=boundary_data(rho)
    xi=np.zeros((5,5,2),complex); jxi=np.zeros_like(xi)
    for (a,b),v in xib.items():
        xi[a,b]=v; jxi[a,b]=rp.Jm(v)
    return (jnp.array(xi),jnp.array(jxi),jnp.array(jmat(rho,jS)),gam),xib

def initial_state(gs,xi,piv):
    G=np.array(gs); Gt=np.array([g.conj().T for g in gs])
    zc=[]; wc=[]
    for n,(a,b) in enumerate(PAIRS):
        z=np.linalg.inv(gs[a].conj().T)@xi[a,b]
        p=piv[n]; z=z/z[p]
        zc.append(z[1-p]); wc.append(np.conj(z[1-p]))
    return dict(G=G,Gt=Gt,zc=np.array(zc),wc=np.array(wc))

def solve_step(fun, gradfun, hessfun, state, data, rtol=1e-12, atol=1e-14, maxiter=80):
    """Newton solve with a scale-aware relative infinity-norm residual.

    The initial residual fixes the scale for this solve. Stop when
    ||grad||_inf <= atol + rtol*max(1, ||grad_initial||_inf).
    Both absolute and relative residuals are returned for reproducibility.
    """
    vzero = jnp.zeros(44, dtype=complex)
    scale = None
    for it in range(maxiter):
        args = (jnp.array(state['G']), jnp.array(state['Gt']),
                jnp.array(state['zc']), jnp.array(state['wc'])) + data
        gr = np.asarray(gradfun(vzero, *args))
        res = float(np.max(np.abs(gr)))
        if scale is None:
            scale = max(np.finfo(float).tiny, res)
        relres = res / scale
        threshold = atol + rtol * max(1.0, scale)
        H = np.asarray(hessfun(vzero, *args))
        sv = np.linalg.svd(H, compute_uv=False)
        if res <= threshold:
            return state, dict(ok=True, it=it, res=res, relres=relres,
                               atol=atol, rtol=rtol, scale=scale, threshold=threshold,
                               smin=float(sv[-1]), smax=float(sv[0]), kappa=float(sv[0]/sv[-1]))
        try:
            dv = -np.linalg.solve(H, gr)
        except np.linalg.LinAlgError:
            return state, dict(ok=False, it=it, res=res, relres=relres,
                               atol=atol, rtol=rtol, scale=scale,
                               smin=float(sv[-1]), kappa=np.inf)
        accepted = False
        for lam in [1., .5, .25, .125, .0625, .03125]:
            d = lam * dv
            G = state['G'].copy(); Gt = state['Gt'].copy()
            for a in range(4):
                G[a] = G[a] @ expm(.5 * sum(d[3*a+i] * rp.sig[i+1] for i in range(3)))
                Gt[a] = Gt[a] @ expm(.5 * sum(d[12+3*a+i] * rp.sig[i+1] for i in range(3)))
            trial = dict(G=G, Gt=Gt, zc=state['zc']+d[24:34], wc=state['wc']+d[34:44])
            targs = (jnp.array(G), jnp.array(Gt), jnp.array(trial['zc']), jnp.array(trial['wc'])) + data
            tres = float(np.max(np.abs(np.asarray(gradfun(vzero, *targs)))))
            if np.isfinite(tres) and tres < res:
                state = trial; accepted = True; break
        if not accepted:
            return state, dict(ok=False, it=it, res=res, relres=relres,
                               atol=atol, rtol=rtol, scale=scale,
                               smin=float(sv[-1]), smax=float(sv[0]),
                               kappa=float(sv[0]/sv[-1]), stalled=True)
    return state, dict(ok=False, it=maxiter, res=res, relres=relres,
                       atol=atol, rtol=rtol, scale=scale,
                       smin=float(sv[-1]), smax=float(sv[0]),
                       kappa=float(sv[0]/sv[-1]), maxiter=True)

def reality_defect(state):
    return max(max(np.linalg.norm(state['Gt'][a]-state['G'][a].conj().T) for a in range(5)),
               max(abs(state['wc'][n]-np.conj(state['zc'][n])) for n in range(10)))

def run(branch=0,jS=20,gam=.7,rhos=None, rtol=1e-12, atol=1e-14, min_step=2e-7):
    # The real boundary geometry exists only for rho >= rho_real.
    rho_real=np.sqrt((2*np.sqrt(3)-1)/3)
    if rhos is None: rhos=[.95,.945,.94,.935,.93,.925,.92,.915,.91]
    rhos=list(map(float,rhos))
    if not rhos or any(r < rho_real-1e-12 for r in rhos):
        raise ValueError(f"Requested rho below real-boundary threshold rho_real={rho_real:.12f}; "
                         "the present boundary-data construction is not real there.")
    if any(rhos[k+1] >= rhos[k] for k in range(len(rhos)-1)):
        raise ValueError("rhos must be strictly decreasing.")
    r0=rhos[0]
    gs,xi0=real_seed(r0)
    if branch==1: gs=[np.linalg.inv(g.conj().T) for g in gs]
    piv=[]
    for a,b in PAIRS:
        z=np.linalg.inv(gs[a].conj().T)@xi0[a,b]
        piv.append(int(np.argmax(abs(z))))
    state=initial_state(gs,xi0,piv)
    S=make_action(piv); grad=jax.jit(jax.grad(S,holomorphic=True)); hess=jax.jit(jax.hessian(S,holomorphic=True))
    out=[]; current=r0
    for target in rhos:
        # Adaptive homotopy: failed Newton steps are retried at half the rho increment.
        while current-target > 1e-14:
            step_size=target-current
            backup={k:np.array(v,copy=True) for k,v in state.items()}
            while True:
                trial_rho=current+step_size
                data,_=pack_data(trial_rho,jS,gam,piv)
                candidate,info=solve_step(S,grad,hess,backup,data,rtol=rtol,atol=atol,maxiter=120)
                if info.get('ok'):
                    break
                step_size*=0.5
                if abs(step_size) < min_step:
                    raise RuntimeError(f"Adaptive continuation stalled at rho={current:.12f}; "
                                       f"target={target:.12f}; last={info}")
            state=candidate; current=trial_rho
            v0=jnp.zeros(44,dtype=complex)
            args=(jnp.array(state['G']),jnp.array(state['Gt']),jnp.array(state['zc']),jnp.array(state['wc']))+data
            val=complex(S(v0,*args))
            deterr=max(max(abs(np.linalg.det(state['G'][a])-1) for a in range(5)),
                       max(abs(np.linalg.det(state['Gt'][a])-1) for a in range(5)))
            out.append(dict(rho=current,**info,reality=reality_defect(state),deterr=float(deterr),ReS=val.real,ImS=val.imag))
            print(f"branch={branch} rho={current:.9f} ok={info['ok']} res={info['res']:.2e} rel={info.get('relres',np.nan):.2e} "
                  f"smin={info['smin']:.3e} kappa={info['kappa']:.3e} reality={out[-1]['reality']:.3e} "
                  f"deterr={deterr:.1e} S=({val.real:.5e},{val.imag:.8f})")
    return out

if __name__=="__main__":
    for b in (0,1): run(branch=b)
