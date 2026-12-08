"""C3 effective map in the same transported frame/chart used for transpositions."""
import contextlib,io,itertools,json
import numpy as np
import jax,jax.numpy as jnp
from scipy.linalg import sqrtm
import regge_phase_sweep as rp, complex_continuation as cc, ls_bifurcation as ls
import group_word_audit as gw
jax.config.update('jax_enable_x64',True)
rhoL=np.sqrt(31)/6; rho_seed=.95; jS=20.; gam=.7
PAIRS=list(itertools.combinations(range(5),2))
with contextlib.redirect_stdout(io.StringIO()): st,piv,S,grad,hess=ls.build_state(rho_seed,1,jS,gam,np.linspace(rho_seed,rhoL,91))
zero=jnp.zeros(44,dtype=complex)
data=cc.pack_data(rhoL,jS,gam,piv)[0]
args=(jnp.asarray(st['G']),jnp.asarray(st['Gt']),jnp.asarray(st['zc']),jnp.asarray(st['wc']))+data
H0=np.asarray(jax.hessian(S,holomorphic=True)(zero,*args))
_,sv,Vh=np.linalg.svd(H0); Q=Vh.conj().T[:,-2:]; Q=Q@np.linalg.inv(np.asarray(sqrtm(Q.T@Q),complex))
xi=np.zeros((5,5,2),complex); xib=cc.boundary_data(rhoL)
for (a,b),v in xib.items(): xi[a,b]=v
Jxi=np.zeros_like(xi)
for a in range(5):
 for b in range(5):
  if a!=b:Jxi[a,b]=rp.Jm(xi[a,b])
ctx=(st,PAIRS,piv,xi,Jxi,cc.jmat(rhoL,jS),gam,np.arange(5))
p=np.array([1,2,0,3,4])
ctx1,K,anti,gr,Hnew=gw.step_transform(ctx,p,need_hessian=True)
Us=gw.geometry_lifts(np.arange(5),p); U4=Us[4]; U4i=np.linalg.inv(U4)
pivnew=ctx1[2]; zcnew=ctx1[0]['zc']; wcnew=ctx1[0]['wc']
def Cmap(u):
 out=jnp.zeros(44,dtype=complex)
 for a in range(4):
  an=int(p[a]); out=out.at[3*a:3*a+3].set(jnp.asarray(gw.adj(np.linalg.inv(Us[a])))@u[3*an:3*an+3]); out=out.at[12+3*a:15+3*a].set(jnp.asarray(gw.adj(U4i))@u[12+3*an:15+3*an])
 for n in range(10):
  po=int(piv[n]); pn=int(pivnew[n])
  zt=jnp.array([1+0j,1+0j]).at[1-pn].set(zcnew[n]+u[24+n]); wt=jnp.array([1+0j,1+0j]).at[1-pn].set(wcnew[n]+u[34+n])
  zh=jnp.asarray(U4i)@zt; wh=wt@jnp.asarray(U4); zh=zh/zh[po]; wh=wh/wh[po]
  out=out.at[24+n].set(zh[1-po]-st['zc'][n]); out=out.at[34+n].set(wh[1-po]-st['wc'][n])
 return out
C=np.zeros((44,44),complex); h=2e-6
for k in range(44):
 e=np.zeros(44,complex); e[k]=h; C[:,k]=(np.asarray(Cmap(jnp.asarray(e)))-np.asarray(Cmap(jnp.asarray(-e))))/(2*h)
Kc=C@K
cov=np.linalg.norm(H0-Kc.T@H0@Kc)/np.linalg.norm(H0)
kres=np.linalg.norm((np.eye(44)-Q@Q.T)@Kc@Q)
D=Q.T@Kc@Q
print('D(c)=',D)
print('covariance',cov,'kernel residual',kres,'gradient',np.max(np.abs(gr)))
print('D3-I',np.linalg.norm(np.linalg.matrix_power(D,3)-np.eye(2)))
with open('cycle_common_basis.json','w') as f: json.dump(dict(D_real=D.real.tolist(),D_imag=D.imag.tolist(),covariance=float(cov),kernel_residual=float(kres),gradient=float(np.max(np.abs(gr))),D3_residual=float(np.linalg.norm(np.linalg.matrix_power(D,3)-np.eye(2)))),f,indent=2)
np.savez('cycle_common_basis.npz',D=D,Q=Q,H=H0,K=Kc,C=C)
