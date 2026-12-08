import json, numpy as np
from pathlib import Path
from scipy.linalg import expm
from reconstruct_lorentz_frames import X, eta, pauli, EPS, SPECIAL, make_frame, lift, coherent, J, spin
np.set_printoptions(precision=9,suppress=True)
gamma=.7
# Build deterministic local Lorentz frames and spin lifts
M={a:make_frame(a)[0] for a in range(5)}
g={a:lift(np.linalg.inv(M[4])@M[a])[0] for a in range(5)}
g[4]=np.eye(2,dtype=complex)  # exact gauge choice, not a fitted near-identity lift
tilde={a:g[a].conj().T for a in range(5)}
# All pairwise Lorentz transitions Lambda_ba=M_b^{-1} M_a and their exact compositional spin lifts G_b^{-1} G_a.
transitions={}
for a in range(5):
 for b in range(5):
  if a==b: continue
  Lam=np.linalg.inv(M[b])@M[a]
  Glift=np.linalg.inv(g[b])@g[a]
  # Verify induced Lorentz transformation and group composition.
  from reconstruct_lorentz_frames import lorentz_from_G
  transitions[f'{b}{a}']={'from_frame_a':a,'to_frame_b':b,'Lambda_ba':Lam.tolist(),'G_ba_real':Glift.real.tolist(),'G_ba_imag':Glift.imag.tolist(),'Lorentz_orthogonality_error':float(np.max(np.abs(Lam.T@eta@Lam-eta))),'det_Lambda':float(np.linalg.det(Lam)),'spin_induced_error':float(np.max(np.abs(lorentz_from_G(Glift)-Lam)))}
# Outward normals in each local frame, then coherent orientation n_hat=epsilon_a*n_out
n_hat={}; xi={}
for a in range(5):
 ids=[i for i in range(5) if i!=a]; loc={i:np.linalg.inv(M[a])@X[i] for i in ids}
 for b in ids:
  fids=[i for i in ids if i!=b]; p=np.array([loc[i][1:] for i in fids]); n=np.cross(p[1]-p[0],p[2]-p[0]); n/=np.linalg.norm(n)
  if np.dot(n,loc[b][1:]-p[0])>0:n=-n
  n_hat[(a,b)]=EPS[a]*n; xi[(a,b)]=coherent(n_hat[(a,b)])
# Frame orthonormality and weighted closure checks.
frame_checks={str(a):{'M_eta_M_error':float(np.max(np.abs(M[a].T@eta@M[a]-eta))),'det_M':float(np.linalg.det(M[a])),'future_normal_time_component':float(M[a][0,0])} for a in range(5)}
closure={}
for a in range(5):
 c=sum((spin(a,b)*n_hat[(a,b)] for b in range(5) if b!=a),np.zeros(3))
 closure[str(a)]={'vector':c.tolist(),'norm':float(np.linalg.norm(c))}
# Pick projective z_ab from first-side saturation z=(g_a^dagger)^-1 xi_ab, w=z^dagger on real cycle.
faces=[]; zbase={}; wbase={}; charts={}; sat_res={};
for a in range(5):
 for b in range(a+1,5):
  z1=np.linalg.solve(g[a].conj().T,xi[(a,b)])
  z2=np.linalg.solve(g[b].conj().T,J(xi[(b,a)]))
  # projective cross-distance via wedge ratio
  wedge=abs(z1[0]*z2[1]-z1[1]*z2[0])/(np.linalg.norm(z1)*np.linalg.norm(z2))
  sat_res[f'{a}{b}']=float(wedge)
  p=int(np.argmax(np.abs(z1))); q=1-p
  z=z1/z1[p]
  # chart q is nonpivot coordinate; represent vectors as z with pivot 1
  zbase[(a,b)]=z
  wbase[(a,b)]=z.conj()
  charts[(a,b)]=(p,q)
  faces.append((a,b))
# Group coords x: g=base exp(sum x_i sigma_i/2); tildes independent base exp(sum y_i sigma_i/2)
def mat_group(base, pars):
 A=sum(pars[i]*pauli[i+1] for i in range(3))/2
 return base@expm(A)
# Vector of 44 complex variables: 12 g coords, 12 tilde coords, 10 z affine coords, 10 w affine coords
# Each group coord triplet per a=0..3; g4/tilde4 fixed identity.
face_index={f:i for i,f in enumerate(faces)}
def unpack(v):
 gg={4:np.eye(2,dtype=complex)}; tt={4:np.eye(2,dtype=complex)}
 for a in range(4):
  gg[a]=mat_group(g[a],v[3*a:3*a+3])
  tt[a]=mat_group(tilde[a],v[12+3*a:12+3*a+3])
 zz={}; ww={}
 for idx,f in enumerate(faces):
  p,q=charts[f]; z=zbase[f].copy(); w=wbase[f].copy()
  z[q]=v[24+idx]; z[p]=1
  w[q]=v[34+idx]; w[p]=1
  zz[f]=z; ww[f]=w
 return gg,tt,zz,ww

def args_by_face(v):
 gg,tt,zz,ww=unpack(v); vals={}
 for a,b in faces:
  z=zz[(a,b)]; w=ww[(a,b)]
  A=w@gg[a]@xi[(a,b)]
  B=J(xi[(b,a)]).conj()@tt[b]@z
  Xv=w@gg[a]@tt[a]@z
  Yv=w@gg[b]@tt[b]@z
  vals[(a,b)]=(A,B,Xv,Yv)
 return vals

def action(v):
 S=0j
 for (a,b),(A,B,Xv,Yv) in args_by_face(v).items():
  if min(abs(A),abs(B),abs(Xv),abs(Yv))<1e-14: return complex(np.nan,np.nan)
  j=spin(a,b)
  S+=j*(2*np.log(A)+2*np.log(B)-np.log(Xv)-np.log(Yv)+1j*gamma*(np.log(Yv)-np.log(Xv)))
 return S
# baseline 44 complex coords
v0=np.zeros(44,dtype=complex)
for idx,f in enumerate(faces):
 p,q=charts[f]; v0[24+idx]=zbase[f][q]; v0[34+idx]=wbase[f][q]
S0=action(v0)
# complex derivatives via centered real perturbations: holomorphic derivative

def gradient(h, center=None):
 if center is None: center=v0
 grad=np.zeros(44,complex)
 base=args_by_face(center)
 for i in range(44):
  vp=center.copy(); vm=center.copy(); vp[i]+=h; vm[i]-=h
  ap=args_by_face(vp); am=args_by_face(vm)
  total=0j
  for f,(A0,B0,X0,Y0) in base.items():
   A1,B1,X1,Y1=ap[f]; A2,B2,X2,Y2=am[f]; j=spin(*f)
   # d log q = q'/q, avoiding branch jumps in principal Log
   dA=(A1-A2)/(2*h); dB=(B1-B2)/(2*h); dX=(X1-X2)/(2*h); dY=(Y1-Y2)/(2*h)
   total+=j*(2*dA/A0+2*dB/B0-dX/X0-dY/Y0+1j*gamma*(dY/Y0-dX/X0))
  grad[i]=total
 return grad
# derivative stability
results={}
for h in [2e-4,5e-5,1e-5,2e-6]:
 grad=gradient(h)
 results[str(h)]={'grad_inf':float(np.max(np.abs(grad))),'grad_l2':float(np.linalg.norm(grad)),'g_group_inf':float(np.max(np.abs(grad[:12]))),'tilde_group_inf':float(np.max(np.abs(grad[12:24]))),'z_inf':float(np.max(np.abs(grad[24:34]))),'w_inf':float(np.max(np.abs(grad[34:44]))),'grad':[[float(x.real),float(x.imag)] for x in grad]}
# Additional explicit residuals of two projective saturation conditions and standard g alignment
align_g={}; align_sat={}
for a,b in faces:
 def wedge_dist(x,y): return abs(x[0]*y[1]-x[1]*y[0])/(np.linalg.norm(x)*np.linalg.norm(y))
 align_g[f'{a}{b}']=float(wedge_dist(g[a]@xi[(a,b)],g[b]@J(xi[(b,a)])))
 z1=np.linalg.solve(g[a].conj().T,xi[(a,b)]);z2=np.linalg.solve(g[b].conj().T,J(xi[(b,a)]))
 align_sat[f'{a}{b}']=float(wedge_dist(z1,z2))
# save report with all matrices and normals
report={'convention':{'eta':'diag(-1,1,1,1)','M_a':'columns (future unit timelike normal, ordered Gram-Schmidt tangent basis e1,e2, orientation-completed e3), det +1','Lambda_ba':'M_b^{-1} M_a','spin lift':'H(x)=x0 I + x_i sigma_i; H(Lx)=G H(x) G^dagger','g_a':'spin lift of M_4^{-1} M_a; g4=I','coherent normals':'n_hat_ab=epsilon_a n_out_ab, epsilon=(-,-,-,+,+)','action':'holomorphic action exactly as Eq. (holomorphic_action) in manuscript'},'M_frames':{str(a):M[a].tolist() for a in range(5)},'frame_checks':frame_checks,'weighted_closure_residuals':closure,'max_weighted_closure_residual':max(x['norm'] for x in closure.values()),'g_spin_lifts':{str(a):{'real':g[a].real.tolist(),'imag':g[a].imag.tolist()} for a in range(5)},'all_pairwise_transitions':transitions,'tilde_g_baseline':{str(a):{'real':tilde[a].real.tolist(),'imag':tilde[a].imag.tolist()} for a in range(5)},'normals_n_hat':{f'{a}{b}':n_hat[(a,b)].tolist() for a in range(5) for b in range(5) if a!=b},'spinors_xi':{f'{a}{b}':{'real':xi[(a,b)].real.tolist(),'imag':xi[(a,b)].imag.tolist()} for a in range(5) for b in range(5) if a!=b},'projective_charts':{f'{a}{b}':{'pivot_component':charts[(a,b)][0],'nonpivot_component':charts[(a,b)][1],'z_baseline_real':zbase[(a,b)].real.tolist(),'z_baseline_imag':zbase[(a,b)].imag.tolist()} for a,b in faces},'face_alignment_g_xi':align_g,'max_face_alignment_g_xi':max(align_g.values()),'saturation_alignment_from_gdagger_inverse':align_sat,'max_saturation_alignment':max(align_sat.values()),'action_at_baseline':{'real':float(S0.real),'imag':float(S0.imag)},'complex_holomorphic_gradient_by_step':{h:{k:v for k,v in val.items() if k!='grad'} for h,val in results.items()},'full_gradient_by_step':results,'interpretation':'The computed gradient is a numerical finite-difference audit of the holomorphic action in the stated affine charts and group exponential coordinates. This is a preliminary reproducibility check; finite-difference stability and convention matching must be assessed before declaring a certified critical point.'}
with (Path(__file__).resolve().parent/'eprl_full_stationarity_report.json').open('w') as f: json.dump(report,f,indent=2,ensure_ascii=False)
print(json.dumps({'max_alignment_g':max(align_g.values()),'max_alignment_saturation':max(align_sat.values()),'S':report['action_at_baseline'],'gradient_summary':report['complex_holomorphic_gradient_by_step']},indent=2))
