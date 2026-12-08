"""Sequential group-word audit of S3 on the 44-complex-variable EPRL chart.

Crucial design: never sort/reverse an edge in the middle of a word. The ordered
edge list is transported as p(PAIRS), then q(p(PAIRS)), etc. This is the exact
oriented chart used by the action. At the end of a group relation the edge list
returns to the original ordering, so the full Jacobian can be tested against I.
Odd permutations act anti-linearly and flip gamma; even permutations act linearly.
"""
import contextlib, io, itertools, json
import numpy as np
import jax, jax.numpy as jnp
from scipy.linalg import sqrtm
import regge_phase_sweep as rp
import complex_continuation as cc
import ls_bifurcation as ls
jax.config.update('jax_enable_x64', True)

rhoL=np.sqrt(31)/6; rho_seed=.95; jS=20.; gamma0=.7
PAIRS0=list(itertools.combinations(range(5),2))
I44=np.eye(44,dtype=complex)
Pconj=np.diag([1.,-1.,1.]); sig=rp.sig[1:]

def parity(p):
    inv=sum(p[i]>p[j] for i in range(5) for j in range(i+1,5))
    return inv%2

def adj(U):
    Ui=np.linalg.inv(U)
    return np.array([[.5*np.trace(sig[j]@U@sig[i]@Ui) for i in range(3)] for j in range(3)],complex)

def make_action(pairs,pivs):
    def S(v,G,Gt,zc0,wc0,xi,Jxi,J,gam):
        x=v[:12].reshape(4,3); y=v[12:24].reshape(4,3)
        zc=zc0+v[24:34]; wc=wc0+v[34:44]
        g=[G[a]@cc.expo(x[a]) for a in range(4)]+[G[4]]
        gt=[Gt[a]@cc.expo(y[a]) for a in range(4)]+[Gt[4]]
        total=0j
        for n,(a,b) in enumerate(pairs):
            pv=int(pivs[n])
            z=jnp.array([1+0j,1+0j]).at[1-pv].set(zc[n])
            w=jnp.array([1+0j,1+0j]).at[1-pv].set(wc[n])
            A=w@g[a]@xi[a,b]
            B=jnp.conj(Jxi[b,a])@gt[b]@z
            X=w@g[a]@gt[a]@z
            Y=w@g[b]@gt[b]@z
            total=total+J[a,b]*(2*jnp.log(A)+2*jnp.log(B)
                 -(1+1j*gam)*jnp.log(X)-(1-1j*gam)*jnp.log(Y))
        return total
    return S

def geometry_lifts(perm_current,p):
    # Intrinsic-normal transport gives coherent local frame maps.  In contrast
    # to independently reconstructed spacetime frames, these maps compose
    # exactly under relabelling of the tetrahedral normals.
    ni=cc.intrinsic_normals(.95)
    Us=[]
    for a in range(5):
        bs=[b for b in range(5) if b!=a]
        A=np.asarray([ni[a,b] for b in bs])
        B=np.asarray([ni[p[a],p[b]] for b in bs])
        u,s,vh=np.linalg.svd(A.T@B)
        Rrow=u@vh
        Rcol=Rrow.T
        Rproper=Rcol@Pconj if parity(p) else Rcol
        Rspin=np.eye(4); Rspin[1:,1:]=Rproper
        Us.append(rp.lift(Rspin))
    return Us

def step_transform(ctx,p,need_hessian=True):
    state,pairs,pivs,xi,Jxi,Jmat,gamma,perm_current=ctx
    p=np.asarray(p,dtype=int); anti=bool(parity(p))
    Us=geometry_lifts(perm_current,p); U4=Us[4]; U4i=np.linalg.inv(U4)
    # Transform group variables.
    Gnew=np.zeros_like(state['G']); Gtnew=np.zeros_like(state['Gt'])
    for a in range(5):
        ga=state['G'][a].conj() if anti else state['G'][a]
        gta=state['Gt'][a].conj() if anti else state['Gt'][a]
        Gnew[p[a]]=U4@ga@np.linalg.inv(Us[a])
        Gtnew[p[a]]=Us[a]@gta@U4i
    # Transport ordered face slots without sorting: target edge slot n is p(a),p(b).
    pairs_new=[(int(p[a]),int(p[b])) for a,b in pairs]
    zcnew=np.zeros(10,complex); wcnew=np.zeros(10,complex); pivnew=np.zeros(10,int)
    for n,(a,b) in enumerate(pairs):
        po=int(pivs[n]); z=np.ones(2,complex); z[1-po]=state['zc'][n]
        w=np.ones(2,complex); w[1-po]=state['wc'][n]
        if anti: z=z.conj(); w=w.conj()
        zn=U4@z; wn=w@U4i
        pn=int(np.argmax(np.abs(zn)))
        zn=zn/zn[pn]; wn=wn/wn[pn]
        pivnew[n]=pn; zcnew[n]=zn[1-pn]; wcnew[n]=wn[1-pn]
    # Transform boundary spinors and their J-images.
    xinew=np.zeros_like(xi); Jxinew=np.zeros_like(Jxi)
    for a in range(5):
        for b in range(5):
            if a==b: continue
            v=xi[a,b].conj() if anti else xi[a,b]
            xinew[p[a],p[b]]=Us[a]@v
            Jxinew[p[a],p[b]]=rp.Jm(xinew[p[a],p[b]])
    gamma_new=-gamma if anti else gamma
    state_new=dict(G=Gnew,Gt=Gtnew,zc=zcnew,wc=wcnew)
    Snew=make_action(pairs_new,pivnew)
    zero=jnp.zeros(44,dtype=complex)
    argsnew=(jnp.asarray(Gnew),jnp.asarray(Gtnew),jnp.asarray(zcnew),jnp.asarray(wcnew),
             jnp.asarray(xinew),jnp.asarray(Jxinew),jnp.asarray(Jmat),gamma_new)
    gradnew=np.asarray(jax.grad(Snew,holomorphic=True)(zero,*argsnew))
    Hnew=np.asarray(jax.hessian(Snew,holomorphic=True)(zero,*argsnew)) if need_hessian else None
    # Differential of the full coordinate transformation, evaluated in the source chart.
    AdG=[adj(U)@(Pconj if anti else np.eye(3)) for U in Us]
    AdGt=adj(U4)@(Pconj if anti else np.eye(3))
    def T(v):
        out=jnp.zeros(44,dtype=complex)
        x=v[:12].reshape(4,3); y=v[12:24].reshape(4,3)
        for a in range(4):
            an=int(p[a])
            out=out.at[3*an:3*an+3].set(jnp.asarray(AdG[a])@(jnp.conj(x[a]) if anti else x[a]))
            out=out.at[12+3*an:15+3*an].set(jnp.asarray(AdGt)@(jnp.conj(y[a]) if anti else y[a]))
        for n in range(10):
            po=int(pivs[n]); pn=int(pivnew[n])
            z=jnp.array([1+0j,1+0j]).at[1-po].set(state['zc'][n]+v[24+n])
            w=jnp.array([1+0j,1+0j]).at[1-po].set(state['wc'][n]+v[34+n])
            if anti: z=jnp.conj(z); w=jnp.conj(w)
            zn=jnp.asarray(U4)@z; wn=w@jnp.asarray(U4i)
            zn=zn/zn[pn]; wn=wn/wn[pn]
            out=out.at[24+n].set(zn[1-pn]-zcnew[n])
            out=out.at[34+n].set(wn[1-pn]-wcnew[n])
        return out
    K=np.zeros((44,44),complex); h=2e-6
    for k in range(44):
        e=np.zeros(44,complex); e[k]=h
        K[:,k]=(np.asarray(T(jnp.asarray(e)))-np.asarray(T(jnp.asarray(-e))))/(2*h)
    perm_new=np.empty(5,dtype=int)
    for a in range(5): perm_new[p[a]]=perm_current[a]
    ctxnew=(state_new,pairs_new,pivnew,xinew,Jxinew,Jmat,gamma_new,perm_new)
    return ctxnew,K,anti,gradnew,Hnew

def run_word(name,word):
    with contextlib.redirect_stdout(io.StringIO()):
        state,pivs,S,grad,hess=ls.build_state(rho_seed,1,jS,gamma0,np.linspace(rho_seed,rhoL,91))
    xi_dict=cc.boundary_data(rhoL); xi=np.zeros((5,5,2),complex)
    for (a,b),v in xi_dict.items(): xi[a,b]=v
    Jxi=np.zeros_like(xi)
    for a in range(5):
        for b in range(5):
            if a!=b: Jxi[a,b]=rp.Jm(xi[a,b])
    ctx=(state,PAIRS0,pivs,xi,Jxi,cc.jmat(rhoL,jS),gamma0,np.arange(5))
    Jtot=np.eye(44,dtype=complex); anti_total=False; records=[]
    for k,p in enumerate(word):
        ctx,K,anti,gr,H=step_transform(ctx,p,need_hessian=False)
        Jtot=K@(Jtot.conj() if anti else Jtot)
        anti_total=anti_total^anti
        records.append(dict(step=k+1,p=list(map(int,p)),anti=anti,gamma=ctx[6],grad=float(np.max(np.abs(gr))), K_norm=float(np.linalg.norm(K))))
    # Word should close to identity permutation and restore original oriented edge list.
    perm_final=ctx[7].tolist(); pairs_final=ctx[1]
    # Explicitly change the final projective affine charts back to the initial pivots.
    # For a two-component spinor, changing pivot p_f -> p_0 is z -> z or z -> 1/z.
    if pairs_final == PAIRS0:
        st,pairs_f,piv_f,xi_f,Jxi_f,J_f,gam_f,perm_f=ctx
        Cfinal=np.eye(44,dtype=complex)
        zc_fix=st['zc'].copy(); wc_fix=st['wc'].copy()
        for n in range(10):
            pf=int(piv_f[n]); p0=int(pivs[n])
            if pf != p0:
                zval=st['zc'][n]; wval=st['wc'][n]
                zc_fix[n]=1.0/zval; wc_fix[n]=1.0/wval
                Cfinal[24+n,24+n]=-1.0/(zval*zval)
                Cfinal[34+n,34+n]=-1.0/(wval*wval)
        Jtot=Cfinal@Jtot
        st_fixed=dict(G=st['G'],Gt=st['Gt'],zc=zc_fix,wc=wc_fix)
        ctx=(st_fixed,pairs_f,np.asarray(pivs),xi_f,Jxi_f,J_f,gam_f,perm_f)
    # Compare final action Hessian to initial Hessian in the original chart.
    with contextlib.redirect_stdout(io.StringIO()):
        s0,p0,S0,g0,h0=ls.build_state(rho_seed,1,jS,gamma0,np.linspace(rho_seed,rhoL,91))
    d0=cc.pack_data(rhoL,jS,gamma0,p0)[0]
    a0=(jnp.asarray(s0['G']),jnp.asarray(s0['Gt']),jnp.asarray(s0['zc']),jnp.asarray(s0['wc']))+d0
    H0=np.asarray(jax.hessian(S0,holomorphic=True)(jnp.zeros(44,dtype=complex),*a0))
    Hf=None
    if ctx[6]==gamma0 and pairs_final==PAIRS0:
        Sf=make_action(ctx[1],ctx[2]); af=(jnp.asarray(ctx[0]['G']),jnp.asarray(ctx[0]['Gt']),jnp.asarray(ctx[0]['zc']),jnp.asarray(ctx[0]['wc']),
              jnp.asarray(ctx[3]),jnp.asarray(ctx[4]),jnp.asarray(ctx[5]),ctx[6])
        Hf=np.asarray(jax.hessian(Sf,holomorphic=True)(jnp.zeros(44,dtype=complex),*af))
    # Full coordinate identity and kernel preservation for closed word.
    ident=np.linalg.norm(Jtot-I44)
    U,sv,Vh=np.linalg.svd(H0); Q=Vh.conj().T[:,-2:]; Q=Q@np.linalg.inv(np.asarray(sqrtm(Q.T@Q),complex))
    kres=np.linalg.norm((np.eye(44)-Q@Q.T)@Jtot@Q)
    cov=None if Hf is None else float(np.linalg.norm(H0-Jtot.T@Hf@Jtot)/np.linalg.norm(H0))
    result=dict(name=name,word=[list(map(int,p)) for p in word],records=records,final_permutation=perm_final,
                final_pairs=[list(e) for e in pairs_final],final_gamma=ctx[6],anti_total=anti_total,
                jacobian_identity_residual=float(ident),kernel_preservation_residual=float(kres),
                hessian_covariance_relative=cov,final_pivots=ctx[2].tolist(), initial_pivots=list(p0), final_state_distance=float(np.linalg.norm(ctx[0]['G']-s0['G'])+
                np.linalg.norm(ctx[0]['Gt']-s0['Gt'])+np.linalg.norm(ctx[0]['zc']-s0['zc'])+np.linalg.norm(ctx[0]['wc']-s0['wc'])))
    print('\nWORD',name)
    print('steps:',[(r['p'],r['anti'],r['gamma'],r['grad']) for r in records])
    print('final perm',perm_final,'pairs canonical?',pairs_final==PAIRS0,'gamma',ctx[6],'anti',anti_total)
    print('||J_word-I||',ident,'kernel residual',kres,'Hessian covariance',cov)
    print('final pivots',ctx[2].tolist(),'initial',list(p0))
    print('G distance',np.linalg.norm(ctx[0]['G']-s0['G']),'Gt distance',np.linalg.norm(ctx[0]['Gt']-s0['Gt']))
    print('zc distance',np.linalg.norm(ctx[0]['zc']-s0['zc']),'wc distance',np.linalg.norm(ctx[0]['wc']-s0['wc']))
    print('final state distance',result['final_state_distance'])
    return result,Jtot

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description='Verify S3 group words on the 44-variable EPRL chart.')
    parser.add_argument('--test',default='s01^2',choices=['s01^2','s02^2','s12^2','(s01 s12)^3','all'])
    opt=parser.parse_args()
    s01=np.array([1,0,2,3,4]); s02=np.array([2,1,0,3,4]); s12=np.array([0,2,1,3,4])
    tests={'s01^2':[s01,s01],'s02^2':[s02,s02],'s12^2':[s12,s12],
           '(s01 s12)^3':[s01,s12,s01,s12,s01,s12]}
    selected=list(tests.items()) if opt.test=='all' else [(opt.test,tests[opt.test])]
    out=[]
    for name,word in selected:
        r,J=run_word(name,word); out.append(r)
    outname='group_word_audit_'+('all' if opt.test=='all' else opt.test.replace(' ','').replace('(','').replace(')','').replace('^','_'))+'.json'
    with open(outname,'w') as f: json.dump(out,f,indent=2)
