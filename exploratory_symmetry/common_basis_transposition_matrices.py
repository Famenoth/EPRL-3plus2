"""Common-label-basis effective maps for the three S3 transpositions.

The target edge list remains p(PAIRS), preserving the orientation attached to
its slot.  We then pull target vertex labels back to the original labels with a
single permutation matrix C_p (edge slots are not sorted or reversed). This is
the correct chart transport for comparing the three maps.
"""
import contextlib,io,itertools,json
import numpy as np
import jax,jax.numpy as jnp
from scipy.linalg import sqrtm
import regge_phase_sweep as rp, complex_continuation as cc, ls_bifurcation as ls
import group_word_audit as gw
jax.config.update('jax_enable_x64',True)
rhoL=np.sqrt(31)/6; rho_seed=.95; jS=20.; gam=.7
with contextlib.redirect_stdout(io.StringIO()):
 state,pivs,S,grad,hess=ls.build_state(rho_seed,1,jS,gam,np.linspace(rho_seed,rhoL,91))
zero=jnp.zeros(44,dtype=complex)
def get_data(g): return cc.pack_data(rhoL,jS,g,pivs)[0]
def args(st,d): return (jnp.asarray(st['G']),jnp.asarray(st['Gt']),jnp.asarray(st['zc']),jnp.asarray(st['wc']))+d
Hplus=np.asarray(jax.hessian(S,holomorphic=True)(zero,*args(state,get_data(gam))))
Hminus=np.asarray(jax.hessian(S,holomorphic=True)(zero,*args(state,get_data(-gam))))
def kernel(H):
 _,sv,Vh=np.linalg.svd(H); Q=Vh.conj().T[:,-2:]; Q=Q@np.linalg.inv(np.asarray(sqrtm(Q.T@Q),complex)); return Q,sv
Qplus,svplus=kernel(Hplus); Qminus,svminus=kernel(Hminus)
xi=np.zeros((5,5,2),complex); xi_dict=cc.boundary_data(rhoL)
for (a,b),v in xi_dict.items(): xi[a,b]=v
Jxi=np.zeros_like(xi)
for a in range(5):
 for b in range(5):
  if a!=b: Jxi[a,b]=rp.Jm(xi[a,b])
Jmat=cc.jmat(rhoL,jS)
ctx0=(state,list(itertools.combinations(range(5),2)),pivs,xi,Jxi,Jmat,gam,np.arange(5))
results=[]
for name,p in [('s01',[1,0,2,3,4]),('s02',[2,1,0,3,4]),('s12',[0,2,1,3,4])]:
 ctx1,K,anti,gr,Hnew=gw.step_transform(ctx0,np.array(p),need_hessian=True)
 # C maps target vertex labels back to the original labels.  Edge slots retain order.
 C=np.eye(44,dtype=complex); C[:24,:24]=0
 for a in range(4):
  an=int(p[a]); C[3*a:3*a+3,3*an:3*an+3]=np.eye(3)
  C[12+3*a:15+3*a,12+3*an:15+3*an]=np.eye(3)
 Cinv=np.linalg.inv(C); Kc=C@K; Hc=Cinv.T@Hnew@Cinv
 Qt,svt=kernel(Hc)
 D=Qt.T@Kc@Qplus.conj()
 kres=np.linalg.norm((np.eye(44)-Qt@Qt.T)@Kc@Qplus.conj())
 cov=np.linalg.norm(np.conj(Hplus)-Kc.T@Hc@Kc)/np.linalg.norm(Hplus)
 # Is the pulled-back target Hessian the -gamma Hessian at the reference state?
 hminus=np.linalg.norm(Hc-Hminus)/np.linalg.norm(Hminus)
 qminus=np.linalg.norm((np.eye(44)-Qminus@Qminus.T)@Qt)
 results.append(dict(name=name,D=D,anti=anti,kernel_residual=float(kres),covariance=float(cov),
                     target_vs_Hminus=float(hminus),target_kernel_vs_Qminus=float(qminus),
                     grad=float(np.max(np.abs(gr))),D2_semilinear=None))
 print('\n',name,'D=\n',D)
 print('anti',anti,'kernel residual',kres,'covariance',cov)
 print('Htarget vs Hminus',hminus,'Qtarget vs Qminus',qminus,'gradient',np.max(np.abs(gr)))
with open('common_basis_transposition_matrices.json','w') as f:
 json.dump([dict(name=r['name'],D_real=r['D'].real.tolist(),D_imag=r['D'].imag.tolist(),
                 kernel_residual=r['kernel_residual'],covariance=r['covariance'],
                 target_vs_Hminus=r['target_vs_Hminus'],target_kernel_vs_Qminus=r['target_kernel_vs_Qminus'],grad=r['grad']) for r in results],f,indent=2)
np.savez('common_basis_transposition_matrices.npz',Qplus=Qplus,Qminus=Qminus,Hplus=Hplus,Hminus=Hminus,
         **{f'D{i}':r['D'] for i,r in enumerate(results)})
