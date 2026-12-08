import contextlib,io,itertools,json
import numpy as np
import jax,jax.numpy as jnp
from scipy.linalg import sqrtm
import regge_phase_sweep as rp
import complex_continuation as cc
import ls_bifurcation as ls
jax.config.update('jax_enable_x64',True)
rhoL=np.sqrt(31)/6; rho_seed=.95; jS=20.; gam=.7
with contextlib.redirect_stdout(io.StringIO()):
 state,piv,Sold,grad,hess=ls.build_state(rho_seed,1,jS,gam,np.linspace(rho_seed,rhoL,91))
# Old Hessian at -gamma, same geometric critical state.
data_minus=cc.pack_data(rhoL,jS,-gam,piv)[0]
zero=jnp.zeros(44,dtype=complex)
args_minus=(jnp.asarray(state['G']),jnp.asarray(state['Gt']),jnp.asarray(state['zc']),jnp.asarray(state['wc']))+data_minus
Hminus=np.asarray(jax.hessian(Sold,holomorphic=True)(zero,*args_minus))
gradminus=np.asarray(jax.grad(Sold,holomorphic=True)(zero,*args_minus))
U0,s0,Vh=np.linalg.svd(Hminus); Qminus=Vh.conj().T[:,-2:]; Qminus=Qminus@np.linalg.inv(np.asarray(sqrtm(Qminus.T@Qminus),complex))

V=rp.geometry(.95); Ms=[rp.tetra_frame(V,a)[0] for a in range(5)]; ni=cc.intrinsic_normals(.95)
O=[]
for a in range(5):
 A=np.array([ni[a,b] for b in range(5) if b!=a]); B=np.array([rp.face_normal(V,Ms,a,b) for b in range(5) if b!=a])
 u,s,vh=np.linalg.svd(A.T@B); R=u@vh
 if np.linalg.det(R)<0: u[:,-1]*=-1; R=u@vh
 O.append(R)
P=np.diag([1.,-1.,1.]); sig=rp.sig[1:]; Psg=P

def adj(U):
 Ui=np.linalg.inv(U); return np.array([[.5*np.trace(sig[j]@U@sig[i]@Ui) for i in range(3)] for j in range(3)])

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
for trans in [(0,1),(0,2),(1,2)]:
 p=np.arange(5); p[list(trans)]=p[list(trans)[::-1]]
 C=V.mean(axis=0); X=(V-C).T; Y=(V[p]-C).T; Lam=Y@np.linalg.pinv(X)
 Us=[]
 for a in range(5):
  Rloc=np.linalg.inv(Ms[p[a]])@Lam@Ms[a]
  Rint=O[p[a]].T@Rloc[1:,1:]@O[a]
  Rproper=Rint@P
  Rspin=np.eye(4); Rspin[1:,1:]=Rproper
  Us.append(rp.lift(Rspin))
 U4=Us[4]; U4i=np.linalg.inv(U4)
 # base state and edge-chart transform
 Gnew=np.zeros_like(state['G']); Gtnew=np.zeros_like(state['Gt'])
 for a in range(5):
  Gnew[p[a]]=U4@state['G'][a].conj()@np.linalg.inv(Us[a])
  Gtnew[p[a]]=Us[a]@state['Gt'][a].conj()@U4i
 pairs_new=[(int(p[a]),int(p[b])) for a,b in cc.PAIRS]
 zcnew=[]; wcnew=[]; pivnew=[]
 for n in range(10):
  po=int(piv[n]); z=np.ones(2,complex); z[1-po]=state['zc'][n]
  w=np.ones(2,complex); w[1-po]=state['wc'][n]
  zn=U4@z.conj(); wn=w.conj()@U4i; pn=int(np.argmax(abs(zn)))
  pivnew.append(pn); zn/=zn[pn]; wn/=wn[pn]
  zcnew.append(zn[1-pn]); wcnew.append(wn[1-pn])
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
 AdG=[adj(U)@Psg for U in Us]; AdGt=adj(U4)@Psg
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
 # K = dT/d(conj v), central real differences
 K=np.zeros((44,44),complex); step=2e-6
 for k in range(44):
  e=np.zeros(44,complex); e[k]=step
  K[:,k]=(np.asarray(T(jnp.asarray(e)))-np.asarray(T(jnp.asarray(-e))))/(2*step)
 # Kernel of transformed +gamma action
 U1,snew,Vh=np.linalg.svd(Hnew); Qnew=Vh.conj().T[:,-2:]; Qnew=Qnew@np.linalg.inv(np.asarray(sqrtm(Qnew.T@Qnew),complex))
 cov=np.linalg.norm(np.conj(Hminus)-K.T@Hnew@K)/np.linalg.norm(Hminus)
 kres=np.linalg.norm((np.eye(44)-Qnew@Qnew.T)@K@Qminus.conj())
 D=Qnew.T@K@Qminus.conj()
 results.append({'trans':trans,'D':D,'kernel_residual':kres,'H_covariance':cov,'svnew':snew[-2:].tolist(),'svminus':s0[-2:].tolist(),'K':K})
 print('\ntrans',trans,'gradient(-gamma) max',np.max(abs(gradminus)))
 print('H covariance rel',cov,'kernel residual',kres)
 print('D anti-linear map=\n',D)
 print('D eigenvalues',np.linalg.eigvals(D))

np.savez('transposition_effective_maps.npz',**{f'D{i}':r['D'] for i,r in enumerate(results)},**{f'K{i}':r['K'] for i,r in enumerate(results)})
with open('transposition_effective_maps.json','w') as f:
 json.dump([{'trans':r['trans'],'D_real':r['D'].real.tolist(),'D_imag':r['D'].imag.tolist(),'kernel_residual':float(r['kernel_residual']),'H_covariance_relative':float(r['H_covariance']),'svnew':r['svnew'],'svminus':r['svminus']} for r in results],f,indent=2)
