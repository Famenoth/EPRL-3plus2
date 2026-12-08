import numpy as np, json
from pathlib import Path
from scipy.linalg import expm
from scipy.optimize import least_squares
np.set_printoptions(precision=10,suppress=True)
eta=np.diag([-1.,1.,1.,1.])
X=np.array([[0.,0.,0.,0.],[.129013791818,-.759835685652,0.,-1.322382458311],[.129013791818,.759835685652,0.,-1.322382458311],[-.199842504144,0.,-1.204848209677,-.853700147078],[-.199842504144,0.,1.204848209677,-.853700147078]])
pauli=[np.eye(2,dtype=complex),np.array([[0,1],[1,0]],complex),np.array([[0,-1j],[1j,0]],complex),np.array([[1,0],[0,-1]],complex)]
JS,JL=20.,19.
EPS=[-1,-1,-1,1,1]
SPECIAL={'01','02','12','34'}
def spin(a,b): return JS if f'{min(a,b)}{max(a,b)}' in SPECIAL else JL
def H(v): return sum(v[k]*pauli[k] for k in range(4))
def lorentz_from_G(G):
    L=np.zeros((4,4))
    for j in range(4):
        Hp=G@pauli[j]@G.conj().T
        for i in range(4): L[i,j]=(.5*np.trace(pauli[i]@Hp)).real
    return L
def lift(L):
    # Parameterize G=exp(1/2 sum alpha_i sigma_i), alpha complex (6 real).
    def getG(p):
        al=p[:3]+1j*p[3:]
        A=sum(al[i]*pauli[i+1] for i in range(3))/2
        return expm(A)
    def fun(p): return (lorentz_from_G(getG(p))-L).ravel()
    best=None
    for seed in [np.zeros(6), np.array([.1,.2,.3,0,0,0]), np.array([0,0,0,.2,-.1,.1])]:
        res=least_squares(fun,seed,max_nfev=3000,xtol=1e-13,ftol=1e-13,gtol=1e-13)
        if best is None or np.linalg.norm(res.fun)<np.linalg.norm(best.fun): best=res
    return getG(best.x), float(np.linalg.norm(best.fun)), best.x.tolist()
def make_frame(a):
    ids=[i for i in range(5) if i!=a]
    # Build normal N to facet: N dot_eta (X_i-X_ids[0])=0; solve Euclidean nullspace of rows D eta
    D=np.array([X[i]-X[ids[0]] for i in ids[1:]])
    A=D@eta
    u,s,vh=np.linalg.svd(A)
    N=vh[-1]
    norm=N@eta@N
    if norm>=0: raise ValueError((a,'normal not timelike',norm))
    N=N/np.sqrt(-norm)
    if N[0]<0: N=-N
    # deterministic tangent Gram-Schmidt: first nonzero edge in label order, then next
    es=[]
    for i in ids[1:]:
        v=X[i]-X[ids[0]]
        v=v+(N@eta@v)*N # remove timelike component since N dot_eta N=-1
        for e in es: v=v-(e@eta@v)*e
        vv=v@eta@v
        if vv>1e-10:
            es.append(v/np.sqrt(vv))
        if len(es)==2: break
    # e3 orthogonal to N,e1,e2, use nullspace and orient determinant +
    B=np.vstack([N@eta,es[0]@eta,es[1]@eta])
    _,_,vh=np.linalg.svd(B)
    e3=vh[-1]
    e3=e3/np.sqrt(e3@eta@e3)
    M=np.column_stack([N,es[0],es[1],e3])
    if np.linalg.det(M)<0: e3=-e3; M=np.column_stack([N,es[0],es[1],e3])
    # verify time future and proper orthochronous
    return M, ids

def coherent(n):
    n=np.asarray(n); n=n/np.linalg.norm(n)
    mat=sum(n[i]*pauli[i+1] for i in range(3))
    vals,vecs=np.linalg.eigh(mat); z=vecs[:,np.argmax(vals)]
    k=np.argmax(np.abs(z)); z=z*np.exp(-1j*np.angle(z[k]));
    if z[k].real<0:z=-z
    return z/np.linalg.norm(z)
def J(z):return np.array([-np.conj(z[1]),np.conj(z[0])])
def dist(x,y):
    # Stable projective distance: normalized wedge product, avoiding cancellation near alignment.
    return float(abs(x[0]*y[1]-x[1]*y[0])/(np.linalg.norm(x)*np.linalg.norm(y)))

def main():
    # Lorentz intervals and areas
    d2=np.zeros((5,5))
    for i in range(5):
      for j in range(5):
        d=X[i]-X[j]; d2[i,j]=d@eta@d
    def area(ids):
      l=[np.sqrt(d2[ids[0],ids[1]]),np.sqrt(d2[ids[0],ids[2]]),np.sqrt(d2[ids[1],ids[2]])]; s=sum(l)/2
      return np.sqrt(s*np.prod([s-x for x in l]))
    areas={f'{a}{b}':float(area([i for i in range(5) if i not in (a,b)])) for a in range(5) for b in range(a+1,5)}
    Ms={}; face_normals={}; closures={}; framechecks={}
    for a in range(5):
      M,ids=make_frame(a); Ms[a]=M
      framechecks[str(a)]={'M_eta_M_error':float(np.max(np.abs(M.T@eta@M-eta))),'det':float(np.linalg.det(M)),'future_N0':float(M[0,0])}
      # local coords of all facet vertices; spatial components in frame
      loc={i:np.linalg.inv(M)@X[i] for i in ids}
      ns={}; cl=np.zeros(3)
      for b in ids:
        fids=[i for i in ids if i!=b]
        p=np.array([loc[i][1:] for i in fids])
        n=np.cross(p[1]-p[0],p[2]-p[0]); n=n/np.linalg.norm(n)
        if np.dot(n,loc[b][1:]-p[0])>0:n=-n
        ns[b]=n
        cl+=spin(a,b)*EPS[a]*n
      face_normals[a]=ns; closures[str(a)]={'vector':cl.tolist(),'norm':float(np.linalg.norm(cl))}
    # transition and spin lift matrices, relative to tetrahedron 4 frame
    lifts={}; transition_errors={}; lift_errors={}
    for a in range(5):
      # map coordinates in frame a to coordinates in frame 4
      L=np.linalg.inv(Ms[4])@Ms[a]
      G,err,params=lift(L)
      lifts[a]=G
      transition_errors[str(a)]={'Lorentz_orthogonality':float(np.max(np.abs(L.T@eta@L-eta))),'det':float(np.linalg.det(L)),'spin_lift_induced_error':err,'params':params}
    # Outward/future orientation signs s_a.  The opposite vertex X[a]
    # lies on the inward side of the tetrahedral facet; hence the outward
    # normal is fixed by the sign of its contraction with that vertex.
    s_time={}
    for a in range(5):
      M=Ms[a]; ids=[i for i in range(5) if i!=a]
      inward=float((X[a]-X[ids[0]]) @ eta @ M[:,0])
      nout=-np.sign(inward)*M[:,0]
      s_time[a]=int(np.sign(nout[0]))
    eps_expected=[-s_time[a] for a in range(5)]
    if EPS != eps_expected:
      raise AssertionError(f"EPS={EPS} differs from geometric prediction {eps_expected}")

    # coherent spinors with epsilon orientation
    xis={}
    for a in range(5):
      for b,n in face_normals[a].items(): xis[(a,b)]=coherent(EPS[a]*n)
    # test alignment candidate g_a=lift(M4^-1 M_a), g4 identity is true because M4^-1 M4
    align={}
    for a in range(5):
      for b in range(a+1,5):
        align[f'{a}{b}']=dist(lifts[a]@xis[(a,b)],lifts[b]@J(xis[(b,a)]))
    # Independent geometric/spectral audit on every face.  The local
    # outward normal is the projection of the opposite tetrahedron's
    # outward timelike normal into T_a: m_ab = s_b u_ab.
    face_audit={}
    for a in range(5):
      for b in range(a+1,5):
        Na=Ms[a][:,0]; Nb=Ms[b][:,0]
        chi=float(np.arccosh(max(1.0,-Na@eta@Nb)))
        u=(Nb-np.cosh(chi)*Na)/np.sinh(chi)
        m=Ms[a][:,1:]@face_normals[a][b]
        normal_error=float(np.linalg.norm(m-s_time[b]*u))
        Gab=np.linalg.inv(lifts[a])@lifts[b]
        Mab=Gab@Gab.conj().T
        expected_M=H(np.r_[np.cosh(chi), s_time[b]*np.sinh(chi)*face_normals[a][b]])
        matrix_error=float(np.linalg.norm(Mab-expected_M))
        lam=float(np.exp(-s_time[a]*s_time[b]*chi))
        eigen_error=float(np.linalg.norm(Mab@xis[(a,b)]-lam*xis[(a,b)]))
        face_audit[f'{a}{b}']={'chi':chi,'outward_projection_error':normal_error,
          'M_matrix_error':matrix_error,'predicted_eigenvalue':lam,
          'eigenvector_error':eigen_error,'epsilon_spectral':int(-s_time[a]*s_time[b])}
    # alternative conjugate-dagger convention diagnostic
    align_dag={}
    for a in range(5):
      for b in range(a+1,5):
        align_dag[f'{a}{b}']=dist(lifts[a].conj().T@xis[(a,b)],lifts[b].conj().T@J(xis[(b,a)]))
    report={'convention':{'metric':'diag(-1,1,1,1)','facet_normal':'future unit timelike','e1':'first independent ordered facet edge after projection','e2':'next independent ordered facet edge by Lorentz Gram-Schmidt','e3':'orthogonal completion chosen so det(M)=+1','face_normals':'outward in each tetrahedron frame, then n_hat_ab=epsilon_a*n_out, epsilon=(-,-,-,+,+)','spin_lift':'H(x)=x0 I + x_i sigma_i; H(Lx)=G H(x) G^dagger; g_a lifts M_4^{-1} M_a'},'areas':areas,'frames':{str(a):Ms[a].tolist() for a in range(5)},'frame_checks':framechecks,'face_normals_outward_local':{str(a):{str(b):n.tolist() for b,n in ns.items()} for a,ns in face_normals.items()},'outward_time_signs_s':s_time,'epsilon_expected_minus_s':eps_expected,'face_spectral_audit':face_audit,'closure_with_spins':closures,'max_closure':max(v['norm'] for v in closures.values()),'spin_lifts':{str(a):{'real':lifts[a].real.tolist(),'imag':lifts[a].imag.tolist()} for a in range(5)},'transition_checks':transition_errors,'alignment_residuals_g_xi_vs_g_Jxi':align,'max_alignment':max(align.values()),'alignment_residuals_gdagger_xi_vs_gdagger_Jxi':align_dag,'max_alignment_dagger':max(align_dag.values()),'warning':'This is the deterministic frame convention stated in the manuscript. Alignment residuals use the normalized wedge-product projective distance to avoid loss of precision near exact alignment.'}
    with (Path(__file__).resolve().parent/'lorentz_frame_reconstruction.json').open('w') as f: json.dump(report,f,indent=2,ensure_ascii=False)
    print(json.dumps({'frame_checks':framechecks,'closures':closures,'max_closure':report['max_closure'],'transition_checks':transition_errors,'alignment':align,'max_alignment':report['max_alignment'],'alignment_dagger':align_dag,'max_alignment_dagger':report['max_alignment_dagger']},indent=2))
if __name__=='__main__':main()
