import itertools, numpy as np
import regge_phase_sweep as rp
import complex_continuation as cc
rho=.95
V=rp.geometry(rho); Ms=[rp.tetra_frame(V,a)[0] for a in range(5)]
ni=cc.intrinsic_normals(rho)
O=[]
for a in range(5):
    A=np.array([ni[a,b] for b in range(5) if b!=a])
    B=np.array([rp.face_normal(V,Ms,a,b) for b in range(5) if b!=a])
    u,s,vh=np.linalg.svd(A.T@B); R=u@vh
    if np.linalg.det(R)<0: u[:,-1]*=-1; R=u@vh
    O.append(R)
P=np.diag([1.,-1.,1.]) # complex conjugation of a spinor induces this reflection on Pauli vectors
xi=cc.boundary_data(rho)
for trans in [(0,1),(0,2),(1,2)]:
    p=np.arange(5); p[list(trans)]=p[list(trans)[::-1]]
    C=V.mean(axis=0); X=(V-C).T; Y=(V[p]-C).T; Lam=Y@np.linalg.pinv(X)
    print('\ntransposition',trans,'det Lambda',np.linalg.det(Lam),'isometry',np.linalg.norm(Lam.T@rp.eta@Lam-rp.eta))
    Us=[]; maxspin=0.; maxnormal=0.; maxorth=0.
    for a in range(5):
        Rloc=np.linalg.inv(Ms[p[a]])@Lam@Ms[a]
        Rint=O[p[a]].T@Rloc[1:,1:]@O[a]
        maxnormal=max(maxnormal,np.linalg.norm(Rint.T@Rint-np.eye(3)))
        Rproper=Rint@P
        Rspin=np.eye(4); Rspin[1:,1:]=Rproper
        U=rp.lift(Rspin); Us.append(U)
        for b in range(5):
            if a==b: continue
            v=U@xi[a,b].conj(); target=xi[p[a],p[b]]
            lam=np.vdot(target,v)/np.vdot(target,target)
            maxspin=max(maxspin,np.linalg.norm(v-lam*target))
    print('max intrinsic frame orthogonality',maxnormal)
    print('max anti-linear spinor covariance residual',maxspin)
    print('U4=',Us[4])
    print('permutation',p.tolist())
