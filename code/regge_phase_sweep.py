#!/usr/bin/env python3
"""
Symmetric (3+2) Lorentzian EPRL four-simplex: real critical points and Regge phase.

For each (j_S, j_L, gamma) with rho = j_L/j_S in (sqrt(31)/6, 1):
  1. Reconstruct the Lorentzian 4-simplex from the three area classes
     (A_FF=A_PP=1, A_FP=rho): edge lengths a,b,c, Gram matrix, coordinates.
  2. Build tetrahedral frames, SL(2,C) lifts g_a (g_4 = 1), coherent spinors.
  3. Derive eps_a = -sign(Nout_a^0) from the geometric-spinorial
     alignment proposition, then independently scan all signs and compare.
  4. Second solution g'_a = (g_a^†)^-1. Evaluate the exact EPRL action on both.
  5. Compare Im S(g) - Im S(g') (mod 2pi) with +2*gamma*sum_ab j_ab Theta_ab,
     Theta_ab = sign(N_a.N_b) * arccosh|N_a.N_b| (outward normals).
     The phase test uses the stated positive sign; it does not choose between +/-.
Conventions: eta=diag(-1,1,1,1); <z,w> = z^† w; J(z0,z1) = (-conj z1, conj z0).
Action per face: j[ 2lnA + 2lnB - (1+i g) lnX - (1-i g) lnY ],
 A=<Z_ab,xi_ab>, B=<J xi_ba,Z_ba>, X=|Z_ab|^2, Y=|Z_ba|^2, Z_ab=g_a^† z_ab.
"""
import numpy as np, itertools, sys
from scipy.linalg import sqrtm
from scipy.spatial.transform import Rotation

eta = np.diag([-1., 1, 1, 1])
sig = [np.eye(2, dtype=complex),
       np.array([[0, 1], [1, 0]], complex),
       np.array([[0, -1j], [1j, 0]], complex),
       np.array([[1, 0], [0, -1]], complex)]
sq = lambda v: v @ eta @ v
Gam = lambda x: sum(x[m] * sig[m] for m in range(4))
Jm = lambda z: np.array([-z[1].conjugate(), z[0].conjugate()])
RHO_L = np.sqrt(31) / 6

def geometry(rho):
    a2 = 4 / np.sqrt(3)
    b2 = a2 / 4 + 4 * rho**2 / a2
    c2 = 2 * b2 + 2 * np.sqrt(b2**2 - 4)       # Lorentzian branch (+)
    G = np.array([[a2, a2/2, a2/2, a2/2], [a2/2, a2, a2/2, a2/2],
                  [a2/2, a2/2, b2, b2 - c2/2], [a2/2, a2/2, b2 - c2/2, b2]])
    w, Q = np.linalg.eigh(G)
    assert (w < 0).sum() == 1, "not Lorentzian"
    order = [int(np.argmin(w))] + [i for i in range(4) if w[i] > 0]
    X = Q[:, order] * np.sqrt(np.abs(w[order]))
    assert np.allclose(X @ eta @ X.T, G, atol=1e-10)
    # fix orientation of the realization (eigenvector signs are arbitrary):
    # a mirrored realization would just swap the two parity-related solutions
    V = np.vstack([np.zeros(4), X])            # vertices 0,1,2 = F ; 3,4 = P
    # fix global time orientation: outward normal of tetrahedron 0 is future-directed
    if tetra_frame(V, 0)[1][0] < 0:
        X[:, 0] *= -1; V = np.vstack([np.zeros(4), X])
    # fix parity: det X > 0 (spatial reflection)
    if np.linalg.det(X) < 0:
        X[:, 3] *= -1; V = np.vstack([np.zeros(4), X])
    return V

def tetra_frame(V, a):
    idx = [i for i in range(5) if i != a]
    E = np.array([V[i] - V[idx[0]] for i in idx[1:]])
    _, _, vt = np.linalg.svd(E @ eta); N = vt[-1]; N = N / np.sqrt(abs(sq(N)))
    if (V[a] - V[idx[0]]) @ eta @ N > 0: N = -N       # outward
    Nout = N.copy()
    Nf = -N if N[0] < 0 else N.copy()                 # future-directed
    es = []
    for i in idx[1:]:
        v = V[i] - V[idx[0]]; v = v + (v @ eta @ Nf) * Nf
        for e in es: v = v - (v @ eta @ e) * e
        es.append(v / np.sqrt(sq(v)))
    M = np.column_stack([Nf] + es)
    if np.linalg.det(M) < 0: M[:, 3] *= -1
    assert np.allclose(M.T @ eta @ M, eta, atol=1e-8)
    return M, Nout

def lift(L):
    h = sqrtm(Gam(L[:, 0])); hi = np.linalg.inv(h)
    R = np.zeros((3, 3))
    for i in range(1, 4):
        Hm = hi @ Gam(L[:, i]) @ hi
        R[:, i-1] = [0.5 * np.trace(Hm @ sig[k]).real for k in range(1, 4)]
    x, y, z, w = Rotation.from_matrix(R).as_quat()
    U = w * np.eye(2) - 1j * (x*sig[1] + y*sig[2] + z*sig[3])
    g = h @ U
    for i in range(4):
        assert np.allclose(g @ sig[i] @ g.conj().T, Gam(L[:, i]), atol=1e-7)
    return g

def face_normal(V, Ms, a, b):
    face = [i for i in range(5) if i not in (a, b)]
    f1 = V[face[1]] - V[face[0]]; f2 = V[face[2]] - V[face[0]]
    A = np.array([f1 @ eta, f2 @ eta, Ms[a][:, 0] @ eta])
    _, _, vt = np.linalg.svd(A); t = vt[-1]; t = t / np.sqrt(sq(t))
    if (V[face[0]] - V[b]) @ eta @ t < 0: t = -t
    return np.array([t @ eta @ Ms[a][:, i] for i in (1, 2, 3)])

def spinor(n):
    w, v = np.linalg.eigh(sum(n[i] * sig[i+1] for i in range(3))); xi = v[:, 1]
    k = np.argmax(abs(xi)); return xi * abs(xi[k]) / xi[k]

def cpdist(u, v):
    # projective distance sin(angle): norm of the component of u orthogonal to v
    # (accurate down to machine precision, unlike sqrt(1-|<u,v>|^2))
    u = u / np.linalg.norm(u); v = v / np.linalg.norm(v)
    return np.linalg.norm(u - v * np.vdot(v, u))

def run(jS, jL, gam):
    if jS <= 0 or jL <= 0:
        raise ValueError("jS and jL must be positive")
    rho = jL / jS
    if not (RHO_L < rho < 1.0):
        raise ValueError(f"rho must lie in ({RHO_L:.12f}, 1); got {rho:.12f}")
    jab = lambda a, b: jS if ((a < 3) == (b < 3)) else jL
    V = geometry(rho)
    fr = [tetra_frame(V, a) for a in range(5)]
    Ms = [f[0] for f in fr]; Nout = [f[1] for f in fr]
    s_time = [int(np.sign(n[0])) for n in Nout]
    epsilon_geometry = [-s for s in s_time]
    M4i = np.linalg.inv(Ms[4])
    g0 = [lift(M4i @ Ms[a]) for a in range(5)]
    g1 = [np.linalg.inv(g.conj().T) for g in g0]
    nout = {(a, b): face_normal(V, Ms, a, b) for a in range(5) for b in range(5) if a != b}
    best = None
    for e in itertools.product([1, -1], repeat=4):
        eps = list(e) + [1]
        xi = {k: spinor(eps[k[0]] * v) for k, v in nout.items()}
        ra = rs = 0.0
        for a, b in itertools.combinations(range(5), 2):
            ra = max(ra, cpdist(g0[a] @ xi[a, b], g0[b] @ Jm(xi[b, a])))
            z = np.linalg.inv(g0[a].conj().T) @ xi[a, b]
            rs = max(rs, cpdist(g0[b].conj().T @ z, Jm(xi[b, a])))
        if best is None or ra + rs < best[0]: best = (ra + rs, eps, xi, ra, rs)
    _, eps, xi, ra, rs = best
    if eps != epsilon_geometry:
        raise AssertionError(f"alignment scan selected {eps}, geometric proof predicts {epsilon_geometry}")

    # Face-by-face audit independent of the Regge phase sum.
    face_audit = {}
    for a, b in itertools.combinations(range(5), 2):
        chi = float(np.arccosh(-Ms[a][:, 0] @ eta @ Ms[b][:, 0]))
        u = (Ms[b][:, 0] - np.cosh(chi) * Ms[a][:, 0]) / np.sinh(chi)
        m = Ms[a][:, 1:] @ nout[a, b]
        normal_error = float(np.linalg.norm(m - s_time[b] * u))
        Gab = np.linalg.inv(g0[a]) @ g0[b]
        Mab = Gab @ Gab.conj().T
        expected_M = Gam(np.r_[np.cosh(chi), s_time[b] * np.sinh(chi) * nout[a, b]])
        matrix_error = float(np.linalg.norm(Mab - expected_M))
        lam = float(np.exp(-s_time[a] * s_time[b] * chi))
        eigen_error = float(np.linalg.norm(Mab @ xi[a, b] - lam * xi[a, b]))
        face_audit[f'{a}{b}'] = dict(chi=chi, outward_projection_error=normal_error,
            M_matrix_error=matrix_error, predicted_eigenvalue=lam,
            eigenvector_error=eigen_error, epsilon_spectral=-s_time[a] * s_time[b])
    max_face_audit = max(max(v['outward_projection_error'], v['M_matrix_error'],
                             v['eigenvector_error']) for v in face_audit.values())
    if max_face_audit > 2e-7:
        raise AssertionError(f"face spectral audit failed: {max_face_audit:.3e}")

    cl = max(np.linalg.norm(sum(jab(a, b) * eps[a] * nout[a, b] for b in range(5) if b != a))
             for a in range(5))
    def action(gs):
        re = im = 0.0
        for a, b in itertools.combinations(range(5), 2):
            j = jab(a, b); ga, gb = gs[a], gs[b]
            z = np.linalg.inv(ga.conj().T) @ xi[a, b]
            Za = ga.conj().T @ z; Zb = gb.conj().T @ z
            A = np.vdot(Za, xi[a, b]); B = np.vdot(Jm(xi[b, a]), Zb)
            X = np.vdot(Za, Za).real; Y = np.vdot(Zb, Zb).real
            re += j * np.log(abs(A)**2 * abs(B)**2 / (X * Y))
            im += 2 * j * (np.angle(A) + np.angle(B)) + gam * j * np.log(Y / X)
        return re, im
    re0, im0 = action(g0); re1, im1 = action(g1)
    ra1 = rs1 = 0.0
    for a, b in itertools.combinations(range(5), 2):
        ra1 = max(ra1, cpdist(g1[a] @ xi[a, b], g1[b] @ Jm(xi[b, a])))
        z = np.linalg.inv(g1[a].conj().T) @ xi[a, b]
        rs1 = max(rs1, cpdist(g1[b].conj().T @ z, Jm(xi[b, a])))
    SR = 0.0
    for a, b in itertools.combinations(range(5), 2):
        c = Nout[a] @ eta @ Nout[b]
        SR += jab(a, b) * np.sign(c) * np.arccosh(abs(c))
    pred = 2 * gam * SR
    wrap = lambda x: (x + np.pi) % (2 * np.pi) - np.pi
    d = im0 - im1
    return dict(rho=rho, eps=eps, s_time=s_time,
                epsilon_geometry=epsilon_geometry, face_audit=face_audit,
                max_face_audit=max_face_audit,
                res=max(ra, rs, ra1, rs1), clos=cl,
                reS=max(abs(re0), abs(re1)), delta=wrap(d), pred=wrap(pred),
                err=abs(wrap(d - pred)),
                sign=+1 if abs(wrap(d - pred)) <= abs(wrap(d + pred)) else -1)

if __name__ == "__main__":
    print(f"rho_L = {RHO_L:.10f}")
    print(f"{'jS':>5}{'jL':>5}{'rho':>8}{'gamma':>7} {'eps':>16} {'resid':>9}{'closure':>10}"
          f"{'|ReS|':>9}{'dImS':>10}{'2gSjTh':>10}{'|err|':>10}{'sgn':>4}")
    cases = []
    for jS, jLs in [(20, [19]), (100, range(93, 100)), (200, [187, 190, 195, 198]), (1000, [929, 950, 990, 999])]:
        for jL in jLs:
            if RHO_L < jL / jS < 1:
                for gam in [0.1, 0.5, 0.7, 1.0, 2.5]:
                    cases.append((jS, jL, gam))
    worst = 0.0; worst_face = 0.0; bad = 0; wrong_sign = 0
    for jS, jL, gam in cases:
        try:
            r = run(jS, jL, gam)
        except Exception as ex:
            print(f"{jS:5d}{jL:5d}  FAIL {ex!r}"); bad += 1; continue
        worst = max(worst, r['err'])
        worst_face = max(worst_face, r['max_face_audit'])
        wrong_sign += int(r['sign'] < 0)
        print(f"{jS:5d}{jL:5d}{r['rho']:8.4f}{gam:7.2f} {str(r['eps']):>16} {r['res']:9.1e}{r['clos']:10.1e}"
              f"{r['reS']:9.1e}{r['delta']:10.6f}{r['pred']:10.6f}{r['err']:10.1e}{r['sign']:4d}")
    print(f"\ncases={len(cases)} failures={bad} wrong-sign cases={wrong_sign} worst signed phase mismatch = {worst:.2e}")
    print(f"geometric epsilon prediction matched in every case; worst face-level normal/matrix/eigenvector residual = {worst_face:.2e}")
