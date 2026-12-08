import numpy as np
import regge_phase_sweep as rp
rho=np.sqrt(31)/6+1e-5
V=rp.geometry(rho); eta=rp.eta
Ms=[rp.tetra_frame(V,a)[0] for a in range(5)]
C=V.mean(axis=0); X=(V-C).T
# c=(012), with 3,4 fixed; convention pi maps old label a to new label pi(a)
p=[1,2,0,3,4]
Y=(V[p]-C).T
Lam=Y@np.linalg.pinv(X)
print('Lambda det',np.linalg.det(Lam),'iso',np.linalg.norm(Lam.T@eta@Lam-eta))
Us=[]
for a in range(5):
    R=np.linalg.inv(Ms[p[a]])@Lam@Ms[a]
    print('a',a,'Rtime',np.linalg.norm(R[:,0]-np.array([1.,0,0,0])),'det',np.linalg.det(R),'ortho',np.linalg.norm(R.T@eta@R-eta))
    U=rp.lift(R)
    Us.append(U)
    print(' U=',np.array2string(U,precision=8,suppress_small=True),'detU',np.linalg.det(U))
# verify normal vectors for all ordered tetrahedral face normals in local frames
maxerr=0
for a in range(5):
 for b in range(5):
  if a==b: continue
  na=rp.face_normal(V,Ms,a,b)
  nb=rp.face_normal(V,Ms,p[a],p[b])
  # spatial rotation from R's spatial block, with local axes convention
  R=np.linalg.inv(Ms[p[a]])@Lam@Ms[a]
  err=np.linalg.norm(R[1:,1:]@na-nb)
  maxerr=max(maxerr,err)
print('max local face-normal mapping error',maxerr)
# SU2 action on Pauli vector: U sigma(n) Udagger
maxspin=0
for a in range(5):
 for b in range(5):
  if a==b: continue
  n=rp.face_normal(V,Ms,a,b)
  nn=sum(n[k]*rp.sig[k+1] for k in range(3))
  n2=rp.face_normal(V,Ms,p[a],p[b])
  nn2=sum(n2[k]*rp.sig[k+1] for k in range(3))
  maxspin=max(maxspin,np.linalg.norm(Us[a]@nn@Us[a].conj().T-nn2))
print('max SU2 adjoint normal error',maxspin)
