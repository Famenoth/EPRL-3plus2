import contextlib, io, json
import numpy as np
import jax, jax.numpy as jnp
from scipy.linalg import sqrtm
import regge_phase_sweep as rp
import complex_continuation as cc
jax.config.update('jax_enable_x64', True)

rhoL=np.sqrt(31)/6; rho_seed=.95; branch=1; jS=20.; gam=.7
# C3-invariant orientation of the ten edges.
PAIRS=[(0,1),(1,2),(2,0),(0,3),(0,4),(1,3),(1,4),(2,3),(2,4),(3,4)]

def make_action(pairs,pivs):
    def S(v,G,Gt,zc0,wc0,xi,Jxi,J,gam):
        x=v[:12].reshape(4,3); y=v[12:24].reshape(4,3)
        zc=zc0+v[24:34]; wc=wc0+v[34:44]
        g=[G[a]@cc.expo(x[a]) for a in range(4)]+[G[4]]
        gt=[Gt[a]@cc.expo(y[a]) for a in range(4)]+[Gt[4]]
        total=0j
        for n,(a,b) in enumerate(pairs):
            pv=int(pivs[n])
            z=jnp.array([1+0j,1+0j]).at[1-pv].set(zc[n])
            w=jnp.array([1+0j,1+0j]).at[1-pv].set(wc[n])
            A=w@g[a]@xi[a,b]
            B=jnp.conj(Jxi[b,a])@gt[b]@z
            X=w@g[a]@gt[a]@z
            Y=w@g[b]@gt[b]@z
            total=total+J[a,b]*(2*jnp.log(A)+2*jnp.log(B)
                    -(1+1j*gam)*jnp.log(X)-(1-1j*gam)*jnp.log(Y))
        return total
    return S

def pack(rho,pivs):
    bd=cc.boundary_data(rho)
    xi=np.zeros((5,5,2),complex); Jxi=np.zeros_like(xi)
    for (a,b),v in bd.items():
        xi[a,b]=v; Jxi[a,b]=rp.Jm(v)
    return (jnp.asarray(xi),jnp.asarray(Jxi),jnp.asarray(cc.jmat(rho,jS)),gam)

def initial_state_pairs(gs,xi,pairs,pivs):
    G=np.array(gs); Gt=np.array([g.conj().T for g in gs]); zc=[]; wc=[]
    for n,(a,b) in enumerate(pairs):
        z=np.linalg.inv(gs[a].conj().T)@xi[a,b]
        pp=pivs[n]; z=z/z[pp]
        zc.append(z[1-pp]); wc.append(np.conj(z[1-pp]))
    return dict(G=G,Gt=Gt,zc=np.asarray(zc),wc=np.asarray(wc))

# Build and continue the branch in the C3-oriented chart.
gs,xi0=cc.real_seed(rho_seed)
if branch==1: gs=[np.linalg.inv(g.conj().T) for g in gs]
pivs=[]
for a,b in PAIRS:
    z=np.linalg.inv(gs[a].conj().T)@xi0[a,b]
    pivs.append(int(np.argmax(abs(z))))
pivs=np.asarray(pivs,int)
state=initial_state_pairs(gs,xi0,PAIRS,pivs)
S=make_action(PAIRS,pivs); grad=jax.jit(jax.grad(S,holomorphic=True)); hess=jax.jit(jax.hessian(S,holomorphic=True))
for rho in np.linspace(rho_seed,rhoL,91):
    d=pack(float(rho),pivs)
    state,info=cc.solve_step(S,grad,hess,state,d,tol=2e-14,maxiter=160)
    if not info.get('ok'): raise RuntimeError(('continuation failed',rho,info))
zero=jnp.zeros(44,dtype=complex); data=pack(rhoL,pivs)
args=(jnp.asarray(state['G']),jnp.asarray(state['Gt']),jnp.asarray(state['zc']),jnp.asarray(state['wc']))+data
Hold=np.asarray(hess(zero,*args)); U0,svold,Vh=np.linalg.svd(Hold)
Qold=Vh.conj().T[:,-2:]; Qold=Qold@np.linalg.inv(np.asarray(sqrtm(Qold.T@Qold),complex))

# Intrinsic-frame lifts for c=(012), consistent with cc.boundary_data.
p=np.array([1,2,0,3,4],int)
V=rp.geometry(.95); Ms=[rp.tetra_frame(V,a)[0] for a in range(5)]
C=V.mean(axis=0); X=(V-C).T; Y=(V[p]-C).T; Lam=Y@np.linalg.pinv(X)
ni=cc.intrinsic_normals(.95); O=[]
for a in range(5):
    A=np.array([ni[a,b] for b in range(5) if b!=a])
    B=np.array([rp.face_normal(V,Ms,a,b) for b in range(5) if b!=a])
    uu,ss,vh=np.linalg.svd(A.T@B); rr=uu@vh
    if np.linalg.det(rr)<0: uu[:,-1]*=-1; rr=uu@vh
    O.append(rr)
Us=[]
for a in range(5):
    Rloc=np.linalg.inv(Ms[p[a]])@Lam@Ms[a]
    Rint=O[p[a]].T@Rloc[1:,1:]@O[a]
    Rspin=np.eye(4); Rspin[1:,1:]=Rint
    Us.append(rp.lift(Rspin))
U4=Us[4]; U4i=np.linalg.inv(U4)

# The chosen edge orientation is invariant under c, so map edge slots by permutation.
edge_index={edge:n for n,edge in enumerate(PAIRS)}
edge_map=[]
for a,b in PAIRS: edge_map.append(edge_index[(int(p[a]),int(p[b]))])
assert sorted(edge_map)==list(range(10)),edge_map

Gnew=np.zeros_like(state['G']); Gtnew=np.zeros_like(state['Gt'])
for a in range(5):
    Gnew[p[a]]=U4@state['G'][a]@np.linalg.inv(Us[a])
    Gtnew[p[a]]=Us[a]@state['Gt'][a]@U4i

zcnew=np.zeros(10,complex); wcnew=np.zeros(10,complex); pivnew=np.zeros(10,int)
for n,m in enumerate(edge_map):
    po=int(pivs[n]); z=np.ones(2,complex); z[1-po]=state['zc'][n]
    w=np.ones(2,complex); w[1-po]=state['wc'][n]
    zn=U4@z; wn=w@U4i; pn=int(np.argmax(abs(zn)))
    zn=zn/zn[pn]; wn=wn/wn[pn]
    pivnew[m]=pn; zcnew[m]=zn[1-pn]; wcnew[m]=wn[1-pn]
state_new=dict(G=Gnew,Gt=Gtnew,zc=zcnew,wc=wcnew)

# Transport boundary spinors; phase differences only add constants to the action.
xiold=cc.boundary_data(rhoL); xinew=np.zeros((5,5,2),complex); Jxinew=np.zeros_like(xinew)
for a in range(5):
    for b in range(5):
        if a!=b:
            xinew[p[a],p[b]]=Us[a]@xiold[a,b]
            Jxinew[p[a],p[b]]=rp.Jm(xinew[p[a],p[b]])
Jmat=cc.jmat(rhoL,jS)
Snew=make_action(PAIRS,pivnew)
argsnew=(jnp.asarray(Gnew),jnp.asarray(Gtnew),jnp.asarray(zcnew),jnp.asarray(wcnew),
         jnp.asarray(xinew),jnp.asarray(Jxinew),jnp.asarray(Jmat),gam)
Hnew=np.asarray(jax.hessian(Snew,holomorphic=True)(zero,*argsnew))

sig=rp.sig[1:]
def adj(U):
    Ui=np.linalg.inv(U)
    return np.array([[.5*np.trace(sig[j]@U@sig[i]@Ui) for i in range(3)] for j in range(3)],complex)
AdG=[adj(U) for U in Us]; AdGt=adj(U4)

def transform_increment(v):
    out=jnp.zeros((44,),dtype=complex)
    x=v[:12].reshape((4,3)); y=v[12:24].reshape((4,3))
    for a in range(4):
        an=int(p[a])
        out=out.at[3*an:3*an+3].set(jnp.asarray(AdG[a])@x[a])
        out=out.at[12+3*an:15+3*an].set(jnp.asarray(AdGt)@y[a])
    for n,m in enumerate(edge_map):
        po=int(pivs[n]); pn=int(pivnew[m])
        z=jnp.array([1+0j,1+0j]).at[1-po].set(jnp.asarray(state['zc'][n])+v[24+n])
        w=jnp.array([1+0j,1+0j]).at[1-po].set(jnp.asarray(state['wc'][n])+v[34+n])
        zn=jnp.asarray(U4)@z; wn=w@jnp.asarray(U4i)
        zn=zn/zn[pn]; wn=wn/wn[pn]
        out=out.at[24+m].set(zn[1-pn]-zcnew[m])
        out=out.at[34+m].set(wn[1-pn]-wcnew[m])
    return out

def jacobian(h):
    J=np.zeros((44,44),complex)
    for k in range(44):
        e=np.zeros(44,complex); e[k]=h
        J[:,k]=(np.asarray(transform_increment(jnp.asarray(e)))-np.asarray(transform_increment(jnp.asarray(-e))))/(2*h)
    return J
J=jacobian(3e-6)
U1,svnew,Vh=np.linalg.svd(Hnew); Qnew=Vh.conj().T[:,-2:]; Qnew=Qnew@np.linalg.inv(np.asarray(sqrtm(Qnew.T@Qnew),complex))
D=Qnew.T@J@Qold
res=np.linalg.norm((np.eye(44)-Qnew@Qnew.T)@J@Qold)
cov=np.linalg.norm(Hold-J.T@Hnew@J)/np.linalg.norm(Hold)
print('rhoL',rhoL,'edge map',edge_map)
print('piv old',pivs.tolist(),'piv new',pivnew.tolist())
print('old small singular values',svold[-2:])
print('new small singular values',svnew[-2:])
print('H covariance rel',cov)
print('kernel residual',res)
print('D(c)=\n',D)
print('eigenvalues D',np.linalg.eigvals(D),'det',np.linalg.det(D),'D^3-I norm',np.linalg.norm(np.linalg.matrix_power(D,3)-np.eye(2)))
print('J^3-I norm',np.linalg.norm(np.linalg.matrix_power(J,3)-np.eye(44)))
# Verify that the action changes only by log-branch constants locally.
rng=np.random.default_rng(9)
for scale in [1e-5,1e-6]:
    vv=(rng.normal(size=44)+1j*rng.normal(size=44))*scale
    tv=np.asarray(transform_increment(jnp.asarray(vv)))
    so=complex(np.asarray(S(jnp.asarray(vv),*args)))
    sn=complex(np.asarray(Snew(jnp.asarray(tv),*argsnew)))
    print('action delta',scale,sn-so)

np.savez('cycle_invariant_chart_results.npz',J=J,D=D,Qold=Qold,Qnew=Qnew,H=Hold,Hnew=Hnew,
         singular_old=svold,singular_new=svnew,piv_old=pivs,piv_new=pivnew,edge_map=edge_map,U=np.asarray(Us),rhoL=rhoL)
with open('cycle_invariant_chart_summary.json','w') as f:
    json.dump({'rhoL':float(rhoL),'edge_map':edge_map,'piv_old':pivs.tolist(),'piv_new':pivnew.tolist(),
               'D_real':D.real.tolist(),'D_imag':D.imag.tolist(),'D_eigenvalues':[[float(z.real),float(z.imag)] for z in np.linalg.eigvals(D)],
               'kernel_residual':float(res),'H_covariance_relative_residual':float(cov),
               'J3_identity_residual':float(np.linalg.norm(np.linalg.matrix_power(J,3)-np.eye(44))),
               'D3_identity_residual':float(np.linalg.norm(np.linalg.matrix_power(D,3)-np.eye(2))),
               'old_small_singular_values':svold[-2:].tolist(),'new_small_singular_values':svnew[-2:].tolist()},f,indent=2)
