"""Test canonicalization of orientation-reversed edges using the SU(2) epsilon map.

Candidate face-chart reversal for an oriented pair (d,c) converted to (c,d):
    z_can = E @ w_oriented.T
    w_can = z_oriented.T @ E
with E=[[0,-1],[1,0]]. This is derived by exchanging the two spinorial
contractions and swapping the two norm contractions in the holomorphic face action.
The script tests this candidate against the full 44-variable Hessian covariance.
"""
import contextlib,io,itertools,json
import numpy as np
import jax,jax.numpy as jnp
from scipy.linalg import sqrtm
import regge_phase_sweep as rp, complex_continuation as cc, ls_bifurcation as ls
jax.config.update('jax_enable_x64',True)
rhoL=np.sqrt(31)/6; rho_seed=.95; jS=20.; gam=.7
PAIRS=list(itertools.combinations(range(5),2)); edge_index={e:i for i,e in enumerate(PAIRS)}
E=np.array([[0.,-1.],[1.,0.]],complex)
with contextlib.redirect_stdout(io.StringIO()):
 state,piv,Sold,grad,hess=ls.build_state(rho_seed,1,jS,gam,np.linspace(rho_seed,rhoL,91))
zero=jnp.zeros(44,dtype=complex)
data_minus=cc.pack_data(rhoL,jS,-gam,piv)[0]
args_minus=(jnp.asarray(state['G']),jnp.asarray(state['Gt']),jnp.asarray(state['zc']),jnp.asarray(state['wc']))+data_minus
Hminus=np.asarray(jax.hessian(Sold,holomorphic=True)(zero,*args_minus))
_,svm,Vhm=np.linalg.svd(Hminus); Qm=Vhm.conj().T[:,-2:]; Qm=Qm@np.linalg.inv(np.asarray(sqrtm(Qm.T@Qm),complex))
V=rp.geometry(.95); Ms=[rp.tetra_frame(V,a)[0] for a in range(5)]; ni=cc.intrinsic_normals(.95)
O=[]
for a in range(5):
 A=np.array([ni[a,b] for b in range(5) if b!=a]); B=np.array([rp.face_normal(V,Ms,a,b) for b in range(5) if b!=a])
 u,s,vh=np.linalg.svd(A.T@B); R=u@vh
 if np.linalg.det(R)<0: u[:,-1]*=-1; R=u@vh
 O.append(R)
P=np.diag([1.,-1.,1.]); sig=rp.sig[1:]
def adj(U):
 Ui=np.linalg.inv(U); return np.array([[.5*np.trace(sig[j]@U@sig[i]@Ui) for i in range(3)] for j in range(3)])
def make_action(pivs):
 def S(v,G,Gt,zc0,wc0,xi,Jxi,J,gam0):
  x=v[:12].reshape(4,3); y=v[12:24].reshape(4,3); zc=zc0+v[24:34]; wc=wc0+v[34:44]
  g=[G[a]@cc.expo(x[a]) for a in range(4)]+[G[4]]; gt=[Gt[a]@cc.expo(y[a]) for a in range(4)]+[Gt[4]]
  tot=0j
  for n,(a,b) in enumerate(PAIRS):
   pp=int(pivs[n]); z=jnp.array([1+0j,1+0j]).at[1-pp].set(zc[n]); w=jnp.array([1+0j,1+0j]).at[1-pp].set(wc[n])
   A=w@g[a]@xi[a,b]; B=jnp.conj(Jxi[b,a])@gt[b]@z; X=w@g[a]@gt[a]@z; Y=w@g[b]@gt[b]@z
   tot=tot+J[a,b]*(2*jnp.log(A)+2*jnp.log(B)-(1+1j*gam0)*jnp.log(X)-(1-1j*gam0)*jnp.log(Y))
  return tot
 return S
results=[]
for trans in [(0,1),(0,2),(1,2)]:
 p=np.arange(5); p[list(trans)]=p[list(trans)[::-1]]
 C=V.mean(axis=0); Lam=(V[p]-C).T@np.linalg.pinv((V-C).T)
 Us=[]
 for a in range(5):
  Rloc=np.linalg.inv(Ms[p[a]])@Lam@Ms[a]; Rint=O[p[a]].T@Rloc[1:,1:]@O[a]; Rproper=Rint@P
  Rspin=np.eye(4); Rspin[1:,1:]=Rproper; Us.append(rp.lift(Rspin))
 U4=Us[4]; U4i=np.linalg.inv(U4)
 Gnew=np.zeros_like(state['G']); Gtnew=np.zeros_like(state['Gt'])
 for a in range(5):
  Gnew[p[a]]=U4@state['G'][a].conj()@np.linalg.inv(Us[a]); Gtnew[p[a]]=Us[a]@state['Gt'][a].conj()@U4i
 pairs_o=[(int(p[a]),int(p[b])) for a,b in PAIRS]
 zbase=[]; wbase=[]; pivbase=[]; edge_map=[]; rev=[]
 for n,(aa,bb) in enumerate(pairs_o):
  po=int(piv[n]); z=np.ones(2,complex); z[1-po]=state['zc'][n]; w=np.ones(2,complex); w[1-po]=state['wc'][n]
  zo=U4@z.conj(); wo=w.conj()@U4i
  isrev=aa>bb
  if isrev:
   zc=E@wo.T; wc=zo.T@E
  else:
   zc=zo; wc=wo
  m=edge_index[tuple(sorted((aa,bb)))]; edge_map.append(m); rev.append(isrev)
  # choose a shared affine pivot with both projective representatives nonzero
  score=np.minimum(np.abs(zc),np.abs(wc))
  pn=int(np.argmax(score))
  zc=zc/zc[pn]; wc=wc/wc[pn]
  zbase.append((m,zc)); wbase.append((m,wc)); pivbase.append((m,pn))
 zcnew=np.zeros(10,complex); wcnew=np.zeros(10,complex); pivnew=np.zeros(10,int)
 for (m,z),(m2,w),(m3,pn) in zip(zbase,wbase,pivbase):
  zcnew[m]=z[1-pn]; wcnew[m]=w[1-pn]; pivnew[m]=pn
 # boundary data under the same odd permutation / Pin action
 xiold=cc.boundary_data(rhoL); xinew=np.zeros((5,5,2),complex); Jxinew=np.zeros_like(xinew)
 for a in range(5):
  for b in range(5):
   if a!=b:
    xinew[p[a],p[b]]=Us[a]@xiold[a,b].conj(); Jxinew[p[a],p[b]]=rp.Jm(xinew[p[a],p[b]])
 Jmat=cc.jmat(rhoL,jS); Snew=make_action(pivnew)
 argsnew=(jnp.asarray(Gnew),jnp.asarray(Gtnew),jnp.asarray(zcnew),jnp.asarray(wcnew),jnp.asarray(xinew),jnp.asarray(Jxinew),jnp.asarray(Jmat),gam)
 Hnew=np.asarray(jax.hessian(Snew,holomorphic=True)(zero,*argsnew)); gnew=np.asarray(jax.grad(Snew,holomorphic=True)(zero,*argsnew))
 AdG=[adj(U)@P for U in Us]; AdGt=adj(U4)@P
 def T(v):
  out=jnp.zeros(44,dtype=complex); x=v[:12].reshape(4,3); y=v[12:24].reshape(4,3)
  for a in range(4):
   an=int(p[a]); out=out.at[3*an:3*an+3].set(jnp.asarray(AdG[a])@jnp.conj(x[a])); out=out.at[12+3*an:15+3*an].set(jnp.asarray(AdGt)@jnp.conj(y[a]))
  for n,(aa,bb) in enumerate(pairs_o):
   po=int(piv[n]); z=jnp.array([1+0j,1+0j]).at[1-po].set(jnp.conj(jnp.asarray(state['zc'][n])+v[24+n])); w=jnp.array([1+0j,1+0j]).at[1-po].set(jnp.conj(jnp.asarray(state['wc'][n])+v[34+n]))
   zo=jnp.asarray(U4)@z; wo=w@jnp.asarray(U4i)
   if aa>bb: zn=jnp.asarray(E)@wo.T; wn=zo.T@jnp.asarray(E)
   else: zn=zo; wn=wo
   m=edge_index[tuple(sorted((aa,bb)))]; pn=int(pivnew[m])
   zn=zn/zn[pn]; wn=wn/wn[pn]
   out=out.at[24+m].set(zn[1-pn]-zcnew[m]); out=out.at[34+m].set(wn[1-pn]-wcnew[m])
  return out
 K=np.zeros((44,44),complex); h=2e-6
 for k in range(44):
  e=np.zeros(44,complex); e[k]=h; K[:,k]=(np.asarray(T(jnp.asarray(e)))-np.asarray(T(jnp.asarray(-e))))/(2*h)
 cov=np.linalg.norm(np.conj(Hminus)-K.T@Hnew@K)/np.linalg.norm(Hminus)
 _,sv,Vh=np.linalg.svd(Hnew); Qn=Vh.conj().T[:,-2:]; Qn=Qn@np.linalg.inv(np.asarray(sqrtm(Qn.T@Qn),complex))
 kres=np.linalg.norm((np.eye(44)-Qn@Qn.T)@K@Qm.conj())
 D=Qn.T@K@Qm.conj()
 results.append(dict(trans=trans,rev=rev,edge_map=edge_map,grad=float(np.max(np.abs(gnew))),cov=float(cov),kres=float(kres),D=D))
 print('\ntrans',trans,'reversed edges',rev)
 print('gradient',np.max(np.abs(gnew)),'covariance',cov,'kernel residual',kres)
 print('D=',D)
with open('transposition_canonical_chart_test.json','w') as f:
 json.dump([{k:(v.tolist() if isinstance(v,np.ndarray) else v) for k,v in r.items()} for r in results],f,indent=2)
np.savez('transposition_canonical_chart_test.npz',**{f'D{i}':r['D'] for i,r in enumerate(results)})
