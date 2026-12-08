"""Audit of edge-slot chart transitions for the three S3 transpositions.

This script reuses the exact transformations in transposition_effective_maps.py,
then transports the target coordinates from the permutation-oriented edge list
p(PAIRS) back to the canonical unordered-edge list PAIRS by a slot permutation.
It deliberately reports both the raw and transported maps and tests the
transformed Hessian against the canonical +gamma Hessian.
"""
import contextlib, io, json, itertools
import numpy as np
import jax, jax.numpy as jnp
from scipy.linalg import sqrtm
import regge_phase_sweep as rp
import complex_continuation as cc
import ls_bifurcation as ls
jax.config.update('jax_enable_x64', True)

rhoL=np.sqrt(31)/6; rho_seed=.95; jS=20.; gam=.7
PAIRS=list(itertools.combinations(range(5),2))
# canonical +gamma and -gamma reference Hessians, same critical branch
with contextlib.redirect_stdout(io.StringIO()):
    state,piv,Sold,grad,hess=ls.build_state(rho_seed,1,jS,gam,np.linspace(rho_seed,rhoL,91))
zero=jnp.zeros(44,dtype=complex)
data_plus=cc.pack_data(rhoL,jS,gam,piv)[0]
data_minus=cc.pack_data(rhoL,jS,-gam,piv)[0]
args_plus=(jnp.asarray(state['G']),jnp.asarray(state['Gt']),jnp.asarray(state['zc']),jnp.asarray(state['wc']))+data_plus
args_minus=(jnp.asarray(state['G']),jnp.asarray(state['Gt']),jnp.asarray(state['zc']),jnp.asarray(state['wc']))+data_minus
Hplus=np.asarray(jax.hessian(Sold,holomorphic=True)(zero,*args_plus))
Hminus=np.asarray(jax.hessian(Sold,holomorphic=True)(zero,*args_minus))
def bilinear_kernel(H):
    _,sv,Vh=np.linalg.svd(H)
    Q=Vh.conj().T[:,-2:]
    return Q@np.linalg.inv(np.asarray(sqrtm(Q.T@Q),complex)),sv
Qplus,svplus=bilinear_kernel(Hplus); Qminus,svminus=bilinear_kernel(Hminus)

# Local frame data exactly as in transposition_effective_maps.py
V=rp.geometry(.95); Ms=[rp.tetra_frame(V,a)[0] for a in range(5)]; ni=cc.intrinsic_normals(.95)
O=[]
for a in range(5):
    A=np.array([ni[a,b] for b in range(5) if b!=a]); B=np.array([rp.face_normal(V,Ms,a,b) for b in range(5) if b!=a])
    u,s,vh=np.linalg.svd(A.T@B); R=u@vh
    if np.linalg.det(R)<0: u[:,-1]*=-1; R=u@vh
    O.append(R)
P=np.diag([1.,-1.,1.]); sig=rp.sig[1:]
def adj(U):
    Ui=np.linalg.inv(U)
    return np.array([[.5*np.trace(sig[j]@U@sig[i]@Ui) for i in range(3)] for j in range(3)])
def make_action_pairs(pairs,pivs):
    def S(v,G,Gt,zc0,wc0,xi,Jxi,J,gam0):
        x=v[:12].reshape(4,3); y=v[12:24].reshape(4,3)
        zc=zc0+v[24:34]; wc=wc0+v[34:44]
        g=[G[a]@cc.expo(x[a]) for a in range(4)]+[G[4]]
        gt=[Gt[a]@cc.expo(y[a]) for a in range(4)]+[Gt[4]]
        tot=0j
        for n,(a,b) in enumerate(pairs):
            pp=int(pivs[n]); z=jnp.array([1+0j,1+0j]).at[1-pp].set(zc[n]); w=jnp.array([1+0j,1+0j]).at[1-pp].set(wc[n])
            A=w@g[a]@xi[a,b]; B=jnp.conj(Jxi[b,a])@gt[b]@z
            X=w@g[a]@gt[a]@z; Y=w@g[b]@gt[b]@z
            tot=tot+J[a,b]*(2*jnp.log(A)+2*jnp.log(B)-(1+1j*gam0)*jnp.log(X)-(1-1j*gam0)*jnp.log(Y))
        return tot
    return S

results=[]
edge_index={edge:n for n,edge in enumerate(PAIRS)}
for trans in [(0,1),(0,2),(1,2)]:
    p=np.arange(5); p[list(trans)]=p[list(trans)[::-1]]
    C=V.mean(axis=0); X=(V-C).T; Y=(V[p]-C).T; Lam=Y@np.linalg.pinv(X)
    Us=[]
    for a in range(5):
        Rloc=np.linalg.inv(Ms[p[a]])@Lam@Ms[a]
        Rint=O[p[a]].T@Rloc[1:,1:]@O[a]
        Rproper=Rint@P; Rspin=np.eye(4); Rspin[1:,1:]=Rproper
        Us.append(rp.lift(Rspin))
    U4=Us[4]; U4i=np.linalg.inv(U4)
    Gnew=np.zeros_like(state['G']); Gtnew=np.zeros_like(state['Gt'])
    for a in range(5):
        Gnew[p[a]]=U4@state['G'][a].conj()@np.linalg.inv(Us[a])
        Gtnew[p[a]]=Us[a]@state['Gt'][a].conj()@U4i
    pairs_new=[(int(p[a]),int(p[b])) for a,b in PAIRS]
    zcnew=[]; wcnew=[]; pivnew=[]
    for n in range(10):
        po=int(piv[n]); z=np.ones(2,complex); z[1-po]=state['zc'][n]
        w=np.ones(2,complex); w[1-po]=state['wc'][n]
        zn=U4@z.conj(); wn=w.conj()@U4i; pn=int(np.argmax(abs(zn)))
        zn/=zn[pn]; wn/=wn[pn]
        pivnew.append(pn); zcnew.append(zn[1-pn]); wcnew.append(wn[1-pn])
    zcnew=np.asarray(zcnew); wcnew=np.asarray(wcnew); pivnew=np.asarray(pivnew,int)
    xiold=cc.boundary_data(rhoL); xinew=np.zeros((5,5,2),complex); Jxinew=np.zeros_like(xinew)
    for a in range(5):
        for b in range(5):
            if a!=b:
                xinew[p[a],p[b]]=Us[a]@xiold[a,b].conj()
                Jxinew[p[a],p[b]]=rp.Jm(xinew[p[a],p[b]])
    Jmat=cc.jmat(rhoL,jS); Snew=make_action_pairs(pairs_new,pivnew)
    argsnew=(jnp.asarray(Gnew),jnp.asarray(Gtnew),jnp.asarray(zcnew),jnp.asarray(wcnew),jnp.asarray(xinew),jnp.asarray(Jxinew),jnp.asarray(Jmat),gam)
    Hnew=np.asarray(jax.hessian(Snew,holomorphic=True)(zero,*argsnew))
    AdG=[adj(U)@P for U in Us]; AdGt=adj(U4)@P
    def T(v):
        out=jnp.zeros(44,dtype=complex); x=v[:12].reshape(4,3); y=v[12:24].reshape(4,3)
        for a in range(4):
            an=int(p[a]); out=out.at[3*an:3*an+3].set(jnp.asarray(AdG[a])@jnp.conj(x[a])); out=out.at[12+3*an:15+3*an].set(jnp.asarray(AdGt)@jnp.conj(y[a]))
        for n in range(10):
            po=int(piv[n]); pn=int(pivnew[n])
            z=jnp.array([1+0j,1+0j]).at[1-po].set(jnp.conj(jnp.asarray(state['zc'][n])+v[24+n]))
            w=jnp.array([1+0j,1+0j]).at[1-po].set(jnp.conj(jnp.asarray(state['wc'][n])+v[34+n]))
            zn=jnp.asarray(U4)@z; wn=w@jnp.asarray(U4i); zn=zn/zn[pn]; wn=wn/wn[pn]
            out=out.at[24+n].set(zn[1-pn]-zcnew[n]); out=out.at[34+n].set(wn[1-pn]-wcnew[n])
        return out
    K=np.zeros((44,44),complex); step=2e-6
    for k in range(44):
        e=np.zeros(44,complex); e[k]=step
        K[:,k]=(np.asarray(T(jnp.asarray(e)))-np.asarray(T(jnp.asarray(-e))))/(2*step)
    Qnew,svnew=bilinear_kernel(Hnew)
    # Chart transition: reindex the ten face-coordinate slots by the unordered pair.
    # Group coordinates remain in vertex-index order and are already in canonical order.
    Cchart=np.eye(44,dtype=complex)
    # Relabel the four independent group variables back to source vertex labels.
    Cchart[:24,:24]=0
    for a in range(4):
        an=int(p[a])
        Cchart[3*a:3*a+3,3*an:3*an+3]=np.eye(3)
        Cchart[12+3*a:15+3*a,12+3*an:15+3*an]=np.eye(3)
    for n,(a,b) in enumerate(pairs_new):
        m=edge_index[tuple(sorted((a,b)))]
        Cchart[24+m,:]=0; Cchart[24+m,24+n]=1
        Cchart[34+m,:]=0; Cchart[34+m,34+n]=1
    Kc=Cchart@K
    Hc=np.linalg.inv(Cchart).T@Hnew@np.linalg.inv(Cchart) # Hessian in canonicalized target slots
    Qc=Cchart@Qnew
    # Is the transformed +gamma Hessian the same canonical +gamma reference?
    hplus_cov=np.linalg.norm(np.conj(Hminus)-Hc)/np.linalg.norm(Hminus)
    # The reflection is anti-linear: after pullback, the target kernel is conj(Q_minus).
    target_subspace_res=np.linalg.norm((np.eye(44)-Qminus.conj()@Qminus.conj().T)@Qc)
    Dcommon=Qminus.conj().T@Kc@Qminus.conj()
    kres_common=np.linalg.norm((np.eye(44)-Qminus.conj()@Qminus.conj().T)@Kc@Qminus.conj())
    # For comparison, residual reported in the transformed target kernel basis.
    kres_raw=np.linalg.norm((np.eye(44)-Qc@Qc.T)@Kc@Qminus.conj())
    results.append(dict(trans=trans,slot_map=[edge_index[tuple(sorted(e))] for e in pairs_new],
        Hplus_common_cov=float(hplus_cov),target_subspace_res=float(target_subspace_res),
        kernel_residual_common=float(kres_common),kernel_residual_target=float(kres_raw),
        Dcommon_real=Dcommon.real.tolist(),Dcommon_imag=Dcommon.imag.tolist(),
        Dcommon=Dcommon,svnew=svnew[-2:].tolist()))
    print('\ntrans',trans,'slot map',results[-1]['slot_map'])
    print('H+ common covariance',hplus_cov,'target subspace residual',target_subspace_res)
    print('kernel residual common',kres_common,'target',kres_raw)
    print('D common=',Dcommon)
    print('D^2-I=',np.linalg.norm(Dcommon@Dcommon-np.eye(2)))

# These maps are anti-linear between +/- gamma. The product of two such maps is
# linear, but composition requires the intermediate map evaluated at the
# transformed source point. This file does not silently identify those maps.
with open('chart_transition_audit.json','w') as f:
    json.dump([{k:v for k,v in r.items() if k!='Dcommon'} for r in results],f,indent=2)
np.savez('chart_transition_audit.npz',Qplus=Qplus,Qminus=Qminus,Hplus=Hplus,Hminus=Hminus,
         **{f'Dcommon_{i}':r['Dcommon'] for i,r in enumerate(results)})
print('\nReference singular values +gamma',svplus[-4:])
print('Reference singular values -gamma',svminus[-4:])
