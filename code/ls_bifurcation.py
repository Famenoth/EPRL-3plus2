#!/usr/bin/env python3
"""Numerical Lyapunov-Schmidt reduction and full-system lifting for the EPRL family.

This is a reproducibility/diagnostic implementation, not a proof of completeness.
It computes the local two-dimensional kernel numerically, builds the quadratic
leading LS system, finds its roots from multiple starts, and lifts each seed by
Newton in the original 44-complex-variable equations.
"""
import argparse, csv, json
import numpy as np
import jax, jax.numpy as jnp
from scipy.optimize import root
from scipy.linalg import expm, sqrtm
import complex_continuation as cc

jax.config.update('jax_enable_x64', True)


def args_for(state, data):
    return (jnp.array(state['G']), jnp.array(state['Gt']),
            jnp.array(state['zc']), jnp.array(state['wc'])) + data


def apply_increment(state, d):
    """Apply a 44-coordinate chart increment to a state (same chart as cc.make_action)."""
    d = np.asarray(d, dtype=complex)
    G, Gt = state['G'].copy(), state['Gt'].copy()
    for a in range(4):
        xa = .5 * sum(d[3*a+i] * cc.rp.sig[i+1] for i in range(3))
        ya = .5 * sum(d[12+3*a+i] * cc.rp.sig[i+1] for i in range(3))
        G[a] = G[a] @ expm(xa)
        Gt[a] = Gt[a] @ expm(ya)
    return dict(G=G, Gt=Gt, zc=state['zc']+d[24:34], wc=state['wc']+d[34:44])


def build_state(rho_seed, branch, jS, gam, rhos, rtol=1e-12, atol=1e-14, polish_atol=2e-14):
    gs, xi0 = cc.real_seed(rho_seed)
    if branch == 1:
        gs = [np.linalg.inv(g.conj().T) for g in gs]
    piv = []
    for a,b in cc.PAIRS:
        z = np.linalg.inv(gs[a].conj().T) @ xi0[a,b]
        piv.append(int(np.argmax(abs(z))))
    state = cc.initial_state(gs, xi0, piv)
    S = cc.make_action(piv)
    grad = jax.jit(jax.grad(S, holomorphic=True))
    hess = jax.jit(jax.hessian(S, holomorphic=True))
    for rho in rhos:
        data,_ = cc.pack_data(rho,jS,gam,piv)
        state,info = cc.solve_step(S,grad,hess,state,data,rtol=rtol,atol=atol,maxiter=160)
        print(f'continue rho={rho:.12f} ok={info.get("ok")} residual={info.get("res",np.nan):.3e}')
        if not info.get('ok'):
            raise RuntimeError(f'Continuation failed at rho={rho}: {info}')
    polish_info=None
    rhoL=np.sqrt(31)/6
    if polish_atol is not None and rhos and abs(float(rhos[-1])-rhoL)<1e-12:
        data,_=cc.pack_data(rhoL,jS,gam,piv)
        state,polish_info=cc.solve_step(S,grad,hess,state,data,rtol=0.0,atol=polish_atol,maxiter=200)
        print(f"final absolute polish: ok={polish_info.get('ok')} residual={polish_info.get('res',np.nan):.3e} atol={polish_atol:.1e}")
    return state,piv,S,grad,hess,polish_info


def realify(z):
    z=np.asarray(z)
    return np.r_[z.real,z.imag]


def unrealify(x):
    x=np.asarray(x)
    n=x.size//2
    return x[:n]+1j*x[n:]


def compute_ls(state,piv,S,grad,hess,rho0,jS,gam,step):
    data,_=cc.pack_data(rho0,jS,gam,piv)
    zero=jnp.zeros(44,dtype=complex); args=args_for(state,data)
    H=np.asarray(hess(zero,*args))
    U,sv,Vh=np.linalg.svd(H)
    Q=Vh.conj().T[:,-2:]
    # The SVD gives Hermitian-orthonormal modes (Q^dagger Q=I), but
    # Lyapunov--Schmidt projections here are bilinear (transpose, not dagger).
    # Enforce Q^T Q=I by a symmetric Gram whitening.
    gram=Q.T@Q
    Q=Q@np.linalg.inv(np.asarray(sqrtm(gram),dtype=complex))
    bilinear_gram=Q.T@Q
    if np.max(np.abs(bilinear_gram-np.eye(2)))>2e-8:
        raise RuntimeError(f"Bilinear kernel normalization failed: {bilinear_gram}")
    # Parameter derivative at fixed state/chart.
    dp,_=cc.pack_data(rho0+step,jS,gam,piv)
    dm,_=cc.pack_data(rho0-step,jS,gam,piv)
    Fp=np.asarray(grad(zero,*args_for(state,dp)))
    Fm=np.asarray(grad(zero,*args_for(state,dm)))
    Fmu=(Fp-Fm)/(2*step)
    A=Q.T@Fmu
    T=np.zeros((2,2,2),complex)
    for j in range(2):
        qj=jnp.asarray(Q[:,j])
        def hq(v):
            return jax.jvp(lambda vv: jax.grad(S,holomorphic=True)(vv,*args),
                           (v,),(qj,))[1]
        for k in range(2):
            d3=jax.jvp(hq,(zero,),(jnp.asarray(Q[:,k]),))[1]
            T[:,j,k]=Q.T@np.asarray(d3)
    diag=max(abs(T[0,0,0]),abs(T[1,1,1]),1e-300)
    mixed=max(abs(T[i,j,k]) for i in range(2) for j in range(2) for k in range(2) if not (i==j==k))
    return dict(H=H,sv=sv,Q=Q,gram=bilinear_gram,A=A,T=T,
                mixed_ratio=float(mixed/diag))


def leading_roots(A,T,mu,nstarts=400,seed=20261124,tolerance=1e-8):
    """Solve A_i mu + 1/2 T_ijk s_j s_k=0 in C^2 by real Newton/multistart."""
    def f(x):
        s=unrealify(x)
        return realify(A*mu + .5*np.einsum('ijk,j,k->i',T,s,s))
    rng=np.random.default_rng(seed); sols=[]
    for _ in range(nstarts):
        x0=rng.normal(size=4)*np.sqrt(abs(mu))*5
        sol=root(f,x0,method='hybr')
        if sol.success and np.linalg.norm(f(sol.x))<tolerance:
            z=unrealify(sol.x)
            if all(np.linalg.norm(z-w)>1e-6 for w in sols): sols.append(z)
    return sols


def state_distance(a,b):
    return max(max(np.linalg.norm(a['G'][i]-b['G'][i]) for i in range(5)),
               max(np.linalg.norm(a['Gt'][i]-b['Gt'][i]) for i in range(5)),
               np.linalg.norm(a['zc']-b['zc']),np.linalg.norm(a['wc']-b['wc']))


def track_geometric(S,gradj,hessj,state,rho_start,rho_end,jS,gam,piv,rhoL,ratio=1.5,hmax=2e-3,hmin=1e-9,rtol=1e-12,atol=1e-14):
    """Continue one lifted solution away from the critical threshold.

    In the two-mode reduction, nearby solutions separate with square-root
    scaling in |rho-rhoL|. Uniform steps of 1e-3 close to the threshold can
    therefore let Newton jump to a different solution. A geometric schedule
    keeps each step a fixed small fraction of the local solution separation.
    Each step is also halved if Newton fails. This continuation tracks the
    supplied seed; it is not a search for every critical point.
    """
    zero=jnp.zeros(44,dtype=complex); sign=1 if rho_end>rho_start else -1
    rho=rho_start; cur={k:np.array(v,copy=True) for k,v in state.items()}; rows=[]
    while abs(rho_end-rho)>1e-14:
        h=min((ratio-1)*max(abs(rho-rhoL),1e-7),hmax,abs(rho_end-rho))
        while True:
            rn=rho+sign*h
            d,_=cc.pack_data(float(rn),jS,gam,piv)
            cand,ti=cc.solve_step(S,gradj,hessj,{k:np.array(v,copy=True) for k,v in cur.items()},d,rtol=rtol,atol=atol,maxiter=120)
            if ti.get('ok') and state_distance(cand,cur)<0.5: break
            h*=0.5
            if h<hmin:
                return cur,rows,False
        cur=cand; rho=rn
        tv=complex(S(zero,*args_for(cur,d)))
        unit=max(np.linalg.norm(cur['G'][a]@cur['G'][a].conj().T-np.eye(2)) for a in range(5))
        rows.append(dict(rho=float(rho),converged=True,residual=float(ti.get('res',np.nan)),
                         reality_defect=float(cc.reality_defect(cur)),unitarity_defect=float(unit),
                         ReS=float(tv.real),ImS=float(tv.imag)))
    return cur,rows,True


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--branch',type=int,choices=[0,1],default=0)
    ap.add_argument('--jS',type=float,default=20.)
    ap.add_argument('--gamma',type=float,default=.7)
    ap.add_argument('--rho0',type=float,default=None,help='base rho; default is the exact critical threshold rhoL')
    ap.add_argument('--mu',type=float,default=1.27e-6,help='target rho-rhoL for full lifts')
    ap.add_argument('--step',type=float,default=2e-7)
    ap.add_argument('--starts',type=int,default=4000)
    ap.add_argument('--out',default='ls_results')
    ap.add_argument('--track',action='store_true',help='continue each lifted solution away from the critical threshold')
    ap.add_argument('--track-end',type=float,default=None,help='rho endpoint; default .95 for mu>0 and .91 for mu<0')
    ap.add_argument('--solver-rtol',type=float,default=1e-12)
    ap.add_argument('--solver-atol',type=float,default=1e-14)
    ap.add_argument('--polish-atol',type=float,default=2e-14)
    ap.add_argument('--root-tolerance',type=float,default=1e-8)
    ap.add_argument('--no-polish',action='store_true',help='disable final absolute polish at rhoL')
    opt=ap.parse_args()
    rhoL=np.sqrt(31)/6
    rho0=opt.rho0 if opt.rho0 is not None else rhoL
    # Continue from the well-conditioned real seed toward the selected near-threshold point.
    path=np.linspace(.95,rho0, max(2,int(abs(.95-rho0)/.00025)+1)).tolist()
    state,piv,S,grad,hess,polish_info=build_state(.95,opt.branch,opt.jS,opt.gamma,path,rtol=opt.solver_rtol,atol=opt.solver_atol,polish_atol=(opt.polish_atol if not opt.no_polish else None))
    ls=compute_ls(state,piv,S,grad,hess,rho0,opt.jS,opt.gamma,opt.step)
    print('rhoL=',rhoL,'rho0=',rho0,'mu=',opt.mu)
    print('two smallest Hessian singular values:',ls['sv'][-2:])
    print('Q^T Q=',ls['gram']); print('A=',ls['A']); print('T=',ls['T'])
    print('max mixed/diagonal cubic coefficient ratio=',ls['mixed_ratio'])
    roots=leading_roots(ls['A'],ls['T'],opt.mu,opt.starts,tolerance=opt.root_tolerance)
    print(f'leading LS roots found: {len(roots)}')
    target_rho=rhoL+opt.mu
    if target_rho < np.sqrt((2*np.sqrt(3)-1)/3):
        raise ValueError('Target rho is below the real-boundary-data threshold; full lifts require real boundary data.')
    data,_=cc.pack_data(target_rho,opt.jS,opt.gamma,piv)
    gradj=jax.jit(jax.grad(S,holomorphic=True)); hessj=jax.jit(jax.hessian(S,holomorphic=True))
    rows=[]; track_summaries=[]; finals={}
    for k,s in enumerate(roots):
        seedstate=apply_increment(state,ls['Q']@s)
        lifted,info=cc.solve_step(S,gradj,hessj,seedstate,data,rtol=opt.solver_rtol,atol=opt.solver_atol,maxiter=160)
        zero=jnp.zeros(44,dtype=complex); val=complex(S(zero,*args_for(lifted,data)))
        row=dict(root=k,s1_re=s[0].real,s1_im=s[0].imag,s2_re=s[1].real,s2_im=s[1].imag,
                 converged=info.get('ok',False),residual=info.get('res',np.nan),
                 reality_defect=cc.reality_defect(lifted),ReS=val.real,ImS=val.imag)
        rows.append(row); print(row)
        np.savez(f'{opt.out}_lift_{k:02d}.npz',G=lifted['G'],Gt=lifted['Gt'],zc=lifted['zc'],wc=lifted['wc'],s=s)
        if opt.track and info.get('ok'):
            end=opt.track_end if opt.track_end is not None else (0.95 if opt.mu>0 else 0.91)
            fin,track_rows,complete=track_geometric(S,gradj,hessj,lifted,target_rho,end,opt.jS,opt.gamma,piv,rhoL,rtol=opt.solver_rtol,atol=opt.solver_atol)
            finals[k]=fin
            for r_ in track_rows: r_['root']=k
            with open(f'{opt.out}_track_{k:02d}.csv','w',newline='') as tf:
                tw=csv.DictWriter(tf,fieldnames=['root']+[c for c in (track_rows[0] if track_rows else {}) if c!='root'] if track_rows else ['root','rho'])
                tw.writeheader(); tw.writerows(track_rows)
            track_summaries.append(dict(root=k,points=len(track_rows),reached_rho=(track_rows[-1]['rho'] if track_rows else target_rho),complete=bool(complete)))
    distinct=None
    if finals:
        ks=sorted(finals); distinct=all(state_distance(finals[i],finals[j])>1e-6 for i in ks for j in ks if i<j)
        print('tracked solutions pairwise distinct at the end of tracking:',distinct)
    with open(f'{opt.out}.csv','w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]) if rows else ['root']); w.writeheader(); w.writerows(rows)
    np.savez(f'{opt.out}_ls_data.npz',rhoL=rhoL,rho0=rho0,mu=opt.mu,Q=ls['Q'],H=ls['H'],sv=ls['sv'],gram=ls['gram'],A=ls['A'],T=ls['T'],mixed_ratio=ls['mixed_ratio'],piv=np.array(piv))
    with open(f'{opt.out}_summary.json','w') as f:
        json.dump(dict(rhoL=float(rhoL),rho0=float(rho0),mu=opt.mu,branch=opt.branch,gamma=opt.gamma,jS=opt.jS,
                       roots_found=len(roots),lifted=len(rows),all_lifts_converged=all(r['converged'] for r in rows),
                       solver_rtol=opt.solver_rtol,solver_atol=opt.solver_atol,polish_atol=(opt.polish_atol if not opt.no_polish else None),
                       polish_info=polish_info,ls_root_residual_tolerance=opt.root_tolerance,tracking_enabled=bool(opt.track),
                       sigma_smallest=float(ls['sv'][-1]),sigma_second_smallest=float(ls['sv'][-2]),sigma_third_smallest=float(ls['sv'][-3]),
                       sigma3_over_sigma2=float(ls['sv'][-3]/ls['sv'][-2]),track_end=(opt.track_end if opt.track_end is not None else (0.95 if opt.mu>0 else 0.91)),
                       tracking=track_summaries,tracked_solutions_distinct=distinct,
                       mixed_to_diagonal_cubic_ratio=ls['mixed_ratio'],
                       bilinear_orthonormality_error=float(np.max(np.abs(ls['gram']-np.eye(2))))),f,indent=2)

if __name__=='__main__': main()
