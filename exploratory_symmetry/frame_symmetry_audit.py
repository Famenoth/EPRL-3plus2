import itertools, numpy as np
import regge_phase_sweep as rp
eta=rp.eta
rho=.95
V=rp.geometry(rho)
Ms=[rp.tetra_frame(V,a)[0] for a in range(5)]
# affine isometry around centroid: Lambda maps centered vertex a to centered vertex pi(a)
C=V.mean(axis=0); X=(V-C).T
out=[]
for p3 in itertools.permutations((0,1,2)):
  for p2 in itertools.permutations((3,4)):
    p=list(p3+p2)
    Y=(V[p]-C).T
    # Lambda X = Y; solve on the 4D span
    Lam=Y@np.linalg.pinv(X)
    iso=np.linalg.norm(Lam.T@eta@Lam-eta)
    maperr=np.linalg.norm((Lam@X-Y))
    det=np.linalg.det(Lam)
    Rs=[np.linalg.inv(Ms[p[a]])@Lam@Ms[a] for a in range(5)]
    rerr=max(np.linalg.norm(R.T@eta@R-eta) for R in Rs)
    # local time axis should be fixed for orthochronous maps; check mixing
    timeerr=max(np.linalg.norm(R[:,0]-np.array([1,0,0,0])) for R in Rs)
    out.append((p,det,iso,maperr,rerr,timeerr))
print('rho',rho,'n=',len(out))
for row in out:
 print(row)
print('max iso/map/frame',max(x[2] for x in out),max(x[3] for x in out),max(x[4] for x in out))
