"""Common-basis transport including vertex-frame and CP1 chart changes.

For each odd transposition, first use the coherent intrinsic-normal Pin lift to
obtain the transformed target state in the permutation-oriented chart.  Then
pull it back to the original vertex labels and intrinsic spin frames:
  G_a <- U4^{-1} G'_{p(a)} U_a,
  Gtilde_a <- U_a^{-1} Gtilde'_{p(a)} U4,
  z_ab <- U4^{-1} z'_{p(a)p(b)},
  w_ab <- w'_{p(a)p(b)} U4.
The last two operations include the exact projective pivot transition back to
the source pivots.  The resulting common target base point is the conjugate
source state, in the -gamma sector.  All three effective 2x2 matrices are
therefore expressed in the same (Qbar,Qplus) bases.
"""
import contextlib,io,itertools,json,sys
import numpy as np
import jax,jax.numpy as jnp
from scipy.linalg import sqrtm
import regge_phase_sweep as rp, complex_continuation as cc, ls_bifurcation as ls
import group_word_audit as gw
jax.config.update('jax_enable_x64',True)
rhoL=np.sqrt(31)/6; rho_seed=.95; jS=20.; gam=.7
PAIRS=list(itertools.combinations(range(5),2))
with contextlib.redirect_stdout(io.StringIO()):
 state,pivs,S,grad,hess=ls.build_state(rho_seed,1,jS,gam,np.linspace(rho_seed,rhoL,91))
zero=jnp.zeros(44,dtype=complex)
# Source +gamma Hessian.
data_plus=cc.pack_data(rhoL,jS,gam,pivs)[0]
args_plus=(jnp.asarray(state['G']),jnp.asarray(state['Gt']),jnp.asarray(state['zc']),jnp.asarray(state['wc']))+data_plus
Hplus=np.asarray(jax.hessian(S,holomorphic=True)(zero,*args_plus))
# Common pulled-back target state: complex conjugate source at -gamma.
Gbar=state['G'].conj(); Gtbar=state['Gt'].conj(); zbar=state['zc'].conj(); wbar=state['wc'].conj()
xibar=np.zeros((5,5,2),complex); xibase=cc.boundary_data(rhoL)
for (a,b),v in xibase.items(): xibar[a,b]=v.conj()
Jxibar=np.zeros_like(xibar)
for a in range(5):
 for b in range(5):
  if a!=b: Jxibar[a,b]=rp.Jm(xibar[a,b])
Jmat=cc.jmat(rhoL,jS)
args_bar=(jnp.asarray(Gbar),jnp.asarray(Gtbar),jnp.asarray(zbar),jnp.asarray(wbar),
          jnp.asarray(xibar),jnp.asarray(Jxibar),jnp.asarray(Jmat),-gam)
Hbar=np.asarray(jax.hessian(gw.make_action(PAIRS,pivs),holomorphic=True)(zero,*args_bar))
def kernel(H):
 _,sv,Vh=np.linalg.svd(H); Q=Vh.conj().T[:,-2:]; Q=Q@np.linalg.inv(np.asarray(sqrtm(Q.T@Q),complex)); return Q,sv
Qplus,svplus=kernel(Hplus); Qbar,svbar=kernel(Hbar)

results=[]
specs={'s01':('s01',[1,0,2,3,4]),'s02':('s02',[2,1,0,3,4]),'s12':('s12',[0,2,1,3,4])}
selected=sys.argv[1] if len(sys.argv)>1 else 's01'
if selected not in specs: raise ValueError('choose s01, s02, or s12')
for name,p in [specs[selected]]:
 p=np.asarray(p,dtype=int)
 # Build source boundary data in the original directed-edge chart.
 xisrc=np.zeros_like(xibar); Jxisrc=np.zeros_like(xibar)
 for (a,b),v in xibase.items(): xisrc[a,b]=v; Jxisrc[a,b]=rp.Jm(v)
 ctx0=(state,PAIRS,pivs,xisrc,Jxisrc,Jmat,gam,np.arange(5))
 ctx1,K,anti,gr,Hnew=gw.step_transform(ctx0,p,need_hessian=True)
 assert anti
 # Intrinsic spin lifts used by the step (recompute with the same coherent rule).
 Us=gw.geometry_lifts(np.arange(5),p); U4=Us[4]; U4i=np.linalg.inv(U4)
 pivnew=ctx1[2]; zcnew=ctx1[0]['zc']; wcnew=ctx1[0]['wc']
 # Pullback map Cframe: target tangent coordinates -> common conjugate-state chart.
 def Cmap(u):
  out=jnp.zeros(44,dtype=complex)
  # Group right increments, undo vertex relabelling and local frame compensators.
  for a in range(4):
   an=int(p[a])
   AdUa_inv=gw.adj(np.linalg.inv(Us[a]))
   AdU4_inv=gw.adj(U4i)
   out=out.at[3*a:3*a+3].set(jnp.asarray(AdUa_inv)@u[3*an:3*an+3])
   out=out.at[12+3*a:15+3*a].set(jnp.asarray(AdU4_inv)@u[12+3*an:15+3*an])
  # Spinors: undo U4 and change the projective pivot back to the source pivot.
  for n in range(10):
   po=int(pivs[n]); pn=int(pivnew[n])
   zt=jnp.array([1+0j,1+0j]).at[1-pn].set(zcnew[n]+u[24+n])
   wt=jnp.array([1+0j,1+0j]).at[1-pn].set(wcnew[n]+u[34+n])
   zh=jnp.asarray(U4i)@zt; wh=wt@jnp.asarray(U4)
   zh=zh/zh[po]; wh=wh/wh[po]
   out=out.at[24+n].set(zh[1-po]-jnp.conj(state['zc'][n]))
   out=out.at[34+n].set(wh[1-po]-jnp.conj(state['wc'][n]))
  return out
 C=np.zeros((44,44),complex); h=2e-6
 for k in range(44):
  e=np.zeros(44,complex); e[k]=h
  C[:,k]=(np.asarray(Cmap(jnp.asarray(e)))-np.asarray(Cmap(jnp.asarray(-e))))/(2*h)
 Kcommon=C@K
 cov=np.linalg.norm(np.conj(Hplus)-Kcommon.T@Hbar@Kcommon)/np.linalg.norm(Hplus)
 kres=np.linalg.norm((np.eye(44)-Qbar@Qbar.T)@Kcommon@Qplus.conj())
 D=Qbar.T@Kcommon@Qplus.conj()
 results.append(dict(name=name,D=D,cov=float(cov),kres=float(kres),grad=float(np.max(np.abs(gr))),C=C,K=Kcommon))
 print('\n',name,'D=\n',D)
 print('covariance',cov,'kernel residual',kres,'gradient',np.max(np.abs(gr)))

with open(f'frame_and_projective_chart_transport_{selected}.json','w') as f:
 json.dump([dict(name=r['name'],D_real=r['D'].real.tolist(),D_imag=r['D'].imag.tolist(),covariance=r['cov'],kernel_residual=r['kres'],gradient=r['grad']) for r in results],f,indent=2)
np.savez(f'frame_and_projective_chart_transport_{selected}.npz',Qplus=Qplus,Qbar=Qbar,Hplus=Hplus,Hbar=Hbar,
         **{f'D{i}':r['D'] for i,r in enumerate(results)},**{f'K{i}':r['K'] for i,r in enumerate(results)})
