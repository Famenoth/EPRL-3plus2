#!/usr/bin/env python3
"""Unified replacement for the unavailable lim1.py--lim5.py scripts.

Runs the LS reduction and full-system lifting for both parity charts and for
one or both sides of rho_L. This orchestrates ls_bifurcation.py; it does not
claim byte-for-byte equivalence to scripts that were not supplied.
"""
import argparse, json, subprocess, sys
from pathlib import Path
import numpy as np
import complex_continuation as cc

ROOT=Path(__file__).resolve().parent

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--branch',choices=['0','1','both'],default='both')
    p.add_argument('--mu',choices=['positive','negative','both'],default='both')
    p.add_argument('--starts',type=int,default=4000)
    p.add_argument('--outdir',default='section6_results')
    p.add_argument('--step',type=float,default=2e-7)
    p.add_argument('--continuation-target',type=float,default=0.91,
                   help='lowest rho for holomorphic continuation; must be >= rho_real')
    a=p.parse_args()
    branches=[0,1] if a.branch=='both' else [int(a.branch)]
    mus=[('positive',1.27e-6),('negative',-7.3e-7)]
    if a.mu!='both': mus=[x for x in mus if x[0]==a.mu]
    outdir=(ROOT/a.outdir).resolve(); outdir.mkdir(parents=True,exist_ok=True)
    rho_real=float(np.sqrt((2*np.sqrt(3)-1)/3))
    if a.continuation_target < rho_real:
        p.error(f'continuation-target must be >= rho_real={rho_real:.12f}')
    continuation=[]
    cont_rhos=np.linspace(0.95,a.continuation_target,max(2,int(abs(0.95-a.continuation_target)/0.005)+1)).tolist()
    for b in branches:
        print(f'\n=== holomorphic continuation, branch {b} ===',flush=True)
        result=cc.run(branch=b,rhos=cont_rhos)
        (outdir/f'continuation_branch{b}.json').write_text(
            json.dumps(result,indent=2,default=lambda x: float(x) if np.isscalar(x) else str(x)))
        continuation.append(dict(branch=b,points=len(result),last_rho=result[-1]['rho']))
    runs=[]
    for b in branches:
        for label,mu in mus:
            stem=f'branch{b}_{label}'
            cmd=[sys.executable,str(ROOT/'ls_bifurcation.py'),'--branch',str(b),
                 f'--mu={mu:.12g}','--starts',str(a.starts),'--step',str(a.step),
                 '--out',str(outdir/stem),'--track']
            print('\n===',stem,'===',flush=True)
            cp=subprocess.run(cmd,cwd=ROOT)
            runs.append(dict(branch=b,side=label,mu=mu,returncode=cp.returncode,
                             command=cmd))
            if cp.returncode:
                raise SystemExit(f'Run {stem} failed with exit code {cp.returncode}')
    summary={'description':'Unified numerical workflow replacing unavailable lim1.py--lim5.py roles',
             'rhoL':(31**0.5)/6,'rho_real':rho_real,'continuation':continuation,'runs':runs,
             'caveat':'Multistart root finding is numerical evidence, not an exhaustive proof; inspect each per-run summary and LS tensor.'}
    (outdir/'section6_master_summary.json').write_text(json.dumps(summary,indent=2))
    print('\nMaster summary:',outdir/'section6_master_summary.json')

if __name__=='__main__': main()
