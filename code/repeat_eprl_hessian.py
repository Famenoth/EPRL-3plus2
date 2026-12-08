"""Repeat the holomorphic Hessian test only after reconstructing frames and checking all 44 first derivatives."""
import numpy as np, json, time
from pathlib import Path
import check_full_eprl_stationarity as m

v0=m.v0
# Gradient inner step and Hessian outer steps; both are varied to check numerical stability.
inner_steps=[2e-4,1e-4]
outer_steps=[5e-4,2e-4,1e-4]
results={}
for hi in inner_steps:
  g0=m.gradient(hi,v0)
  results[str(hi)]={}
  for ho in outer_steps:
    t=time.time(); H=np.zeros((44,44),dtype=complex)
    for j in range(44):
      vp=v0.copy(); vm=v0.copy(); vp[j]+=ho; vm[j]-=ho
      gp=m.gradient(hi,vp); gm=m.gradient(hi,vm)
      H[:,j]=(gp-gm)/(2*ho)
    sv=np.linalg.svd(H,compute_uv=False)
    sym=np.linalg.norm(H-H.T,'fro')/max(np.linalg.norm(H,'fro'),1e-300)
    results[str(hi)][str(ho)]={
      'sigma_min':float(sv[-1]),'sigma_max':float(sv[0]),
      'condition_number':float(sv[0]/sv[-1]),
      'relative_frobenius_asymmetry':float(sym),
      'frobenius_norm':float(np.linalg.norm(H,'fro')),
      'elapsed_seconds':float(time.time()-t),
      'singular_values':[float(x) for x in sv],
      'hessian_real':H.real.tolist(),'hessian_imag':H.imag.tolist()
    }
    print('inner',hi,'outer',ho,'smin',sv[-1],'smax',sv[0],'cond',sv[0]/sv[-1],'sym',sym,'sec',results[str(hi)][str(ho)]['elapsed_seconds'],flush=True)
report={
 'basis':'same 44 complex local coordinates as first-derivative audit: 12 g, 12 tilde-g, 10 z, 10 w; group coordinates by right exponential with Pauli generators /2; projective affine charts from dominant spinor component',
 'method':'Hessian obtained by central finite differences of the first derivative (which itself uses d log F = dF/F and central differences of each argument), with independently varied inner and outer steps',
 'gradient_at_baseline':{str(h):{'inf':float(np.max(np.abs(m.gradient(h,v0)))),'l2':float(np.linalg.norm(m.gradient(h,v0)))} for h in inner_steps},
 'results':results,
 'caveat':'This is a numerical Hessian in the explicitly defined chart and coordinate basis, not a coordinate-invariant scalar. Stability across step sizes and symmetry residual are diagnostics; no Lefschetz intersection coefficient follows from nondegeneracy.'
}
with (Path(__file__).resolve().parent/'eprl_reconstructed_hessian_report.json').open('w') as f: json.dump(report,f,indent=2,ensure_ascii=False)
