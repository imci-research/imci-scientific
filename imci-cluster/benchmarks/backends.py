"""End-to-end API timings, explicit backends and calibrated auto dispatch."""
import argparse
import hashlib
import importlib.metadata as md
import json
import os
import platform
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
from sklearn.metrics import adjusted_rand_score
from threadpoolctl import threadpool_limits

from compare import data, peak, score


def clean(x):
    if isinstance(x,dict): return {k:clean(v) for k,v in x.items()}
    if isinstance(x,list): return [clean(v) for v in x]
    if isinstance(x,(float,np.floating)): return float(x) if np.isfinite(x) else None
    if isinstance(x,np.integer): return int(x)
    return x


def run(case):
    from imci.cluster import QuantumClustering, QuantumPotential
    x, truth = data(case['dataset'])
    sigma = float(case['sigma'] if case['sigma'] is not None else .45*np.sqrt(x.shape[1]))
    mode, w = case['mode'], case['workers']
    tol = 1e-6
    device = 'cpu' if mode=='rust' else ('auto' if mode=='auto' else 'cuda')
    backend = mode if mode in ('fused','matrix') else 'auto'
    def fit():
        return QuantumClustering(sigma,workers=w,grad_tol=tol,merge_tol=.01,
            max_iter=500,device=device,backend=backend,batch_size=case['batch']).fit(x)
    with threadpool_limits(limits=w):
        rss0=peak()
        t=time.perf_counter(); model=fit(); first=time.perf_counter()-t
        actual=model.backend_
        cp = None
        if model.device_=='cuda':
            import cupy as cp
        seconds=[]; pools=[]; labels=[]; batches=[]
        for _ in range(case['repeats']):
            t=time.perf_counter(); model=fit(); seconds.append(time.perf_counter()-t)
            if model.backend_ != actual: raise RuntimeError('backend changed between repetitions')
            r=model.result_
            labels.append(r.labels.copy()); batches.append(model.batch_size_)
            if cp is not None:
                pool=cp.get_default_memory_pool()
                pools.append(dict(retained_mib=pool.total_bytes()/2**20,live_mib=pool.used_bytes()/2**20))
        rss=peak()
        p=QuantumPotential(x,sigma,workers=w)
        idx=np.unique(np.linspace(0,len(x)-1,min(len(x),256),dtype=int))
        idx=idx[r.labels[idx]>=0]
        cr=np.linalg.norm(p.gradient(r.centers)*sigma,axis=1) if len(r.centers) else np.empty(0)
        ar=np.linalg.norm(p.gradient(r.endpoints[idx])*sigma,axis=1) if len(idx) else np.empty(0)
        return clean(dict(case,sigma=sigma,n=len(x),d=x.shape[1],
            actual_backend=actual,device=model.device_,actual_batches=batches,
            data_sha256=hashlib.sha256(x.tobytes()).hexdigest(),
            first_fit_seconds=first,seconds=seconds,median_seconds=float(np.median(seconds)),
            peak_rss_mib=rss,pre_fit_peak_rss_mib=rss0,cupy_pool_after_fit=pools,
            labels=r.labels.tolist(),statuses={str(k):int(v) for k,v in zip(*np.unique(r.statuses,return_counts=True))},
            iterations=int(r.iterations.sum()),evaluations=int(r.evaluations.sum()),
            repeat_ari_min=min(float(adjusted_rand_score(r.labels,l)) for l in labels),
            center_audit_count=len(cr),center_audit_max=float(cr.max()) if len(cr) else None,
            center_audit_above_tol=int(np.sum(~np.isfinite(cr)|(cr>tol))),
            endpoint_audit_sample=len(ar),endpoint_audit_max=float(ar.max()) if len(ar) else None,
            endpoint_audit_above_tol=int(np.sum(~np.isfinite(ar)|(ar>tol))),**score(x,r.labels,truth)))


def summarize(rows, historical):
    groups={}; comparisons=[]; routes=[]; prior=[]
    for r in rows:
        if 'error' not in r:
            groups.setdefault((r['dataset'],r['sigma']),{})[r['mode']]=r
    prev={(r['dataset'],r['sigma']):r for r in historical}
    for (name,sigma),group in groups.items():
        if 'rust' not in group: continue
        cpu=group['rust']; a=np.asarray(cpu['labels'])
        valid=[cpu] if (cpu['repeat_ari_min']==1.0 and cpu['center_audit_above_tol']==0
                         and cpu['endpoint_audit_above_tol']==0) else []
        for mode,r in group.items():
            if mode=='rust': continue
            if r['data_sha256'] != cpu['data_sha256']: raise RuntimeError('different inputs')
            b=np.asarray(r['labels']); both=(a>=0)&(b>=0)
            ari=float(adjusted_rand_score(a,b)); coverage=float(np.mean((a>=0)==(b>=0)))
            comparisons.append(dict(dataset=name,sigma=sigma,mode=mode,actual_backend=r['actual_backend'],
                speedup=cpu['median_seconds']/r['median_seconds'],ari_all=ari,
                ari_joint=float(adjusted_rand_score(a[both],b[both])) if both.sum()>1 else None,
                both_assigned=int(both.sum()),coverage_agreement=coverage))
            if (mode!='auto' and ari==1.0 and coverage==1.0 and r['repeat_ari_min']==1.0
                and r['center_audit_above_tol']==0 and r['endpoint_audit_above_tol']==0):
                valid.append(r)
            if mode=='matrix':
                old=prev.get((name,sigma))
                if old and old['data_sha256']==r['data_sha256']:
                    prior.append(dict(dataset=name,sigma=sigma,previous_batch=old['batch'],
                        previous_torch_seconds=old['median_seconds'],current_matrix_seconds=r['median_seconds'],
                        historical_speedup=old['median_seconds']/r['median_seconds'],
                        previous_verification='sampled stable CPU audit, untimed full GPU audit',
                        current_verification='full GPU residual recheck and native representative recheck included'))
        best=min(valid,key=lambda r:r['median_seconds']) if valid else None
        route=dict(dataset=name,sigma=sigma,fastest_audit_eligible=best['actual_backend'] if best else None,
                   fastest_seconds=best['median_seconds'] if best else None,eligible_backends=[r['actual_backend'] for r in valid])
        if 'auto' in group:
            auto=group['auto']; route.update(auto_backend=auto['actual_backend'],
                auto_seconds=auto['median_seconds'],auto_over_best=auto['median_seconds']/best['median_seconds'] if best else None)
        routes.append(route)
    return dict(comparisons=comparisons,routes=routes,historical_tensor_comparisons=prior)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--output',type=Path,required=True); p.add_argument('--workers',type=int,default=24)
    p.add_argument('--batch',type=int,default=4096); p.add_argument('--repeats',type=int,default=3)
    p.add_argument('--timeout',type=float,default=600); p.add_argument('--case'); p.add_argument('--limit',type=int)
    a=p.parse_args()
    if a.case:
        print(json.dumps(run(json.loads(a.case)),allow_nan=False)); return
    if min(a.workers,a.batch,a.repeats,a.timeout)<=0: p.error('positive arguments required')
    # Small and intermediate dimensions locate crossovers; three 20k cases
    # compare the integrated API against the previous tensor implementation.
    cases=[('iris',.65),('moons',.25),('circles',.25),('wine',1.5),('circles',.5*np.sqrt(2.))]
    cases += [(f'blobs-{n}-{d}',None) for n in (128,512,1024,2048,5000) for d in (2,4,8,16,32,64)]
    cases += [(f'blobs-20000-{d}',None) for d in (2,16,64)]
    plan=[]
    for name,sigma in cases:
        modes=['rust','fused','matrix']
        if not name.startswith('blobs-') or int(name.split('-')[1]) in (128,2048,20000): modes.append('auto')
        for mode in modes: plan.append(dict(dataset=name,sigma=sigma,mode=mode,workers=a.workers,batch=a.batch,repeats=a.repeats))
    if a.limit is not None: plan=plan[:a.limit]
    historical=json.loads(Path(__file__).with_name('historical-tensor.json').read_text())
    result=dict(environment=dict(platform=platform.platform(),python=sys.version,cpu_count=os.cpu_count(),
        versions={k:md.version(k) for k in ['numpy','scipy','scikit-learn','imci-cluster','cupy-cuda12x']}),rows=[])
    subenv=dict(os.environ,OPENBLAS_NUM_THREADS=str(a.workers),OMP_NUM_THREADS=str(a.workers),MKL_NUM_THREADS=str(a.workers),RAYON_NUM_THREADS=str(a.workers))
    a.output.parent.mkdir(parents=True,exist_ok=True)
    for i,c in enumerate(plan,1):
        print(f'{i}/{len(plan)} {c["dataset"]} {c["mode"]} sigma={c["sigma"]}',flush=True)
        try:
            child=subprocess.run([sys.executable,str(Path(__file__).resolve()),'--output',str(a.output),'--case',json.dumps(c)],env=subenv,capture_output=True,text=True,timeout=a.timeout)
            if child.returncode: row=dict(c,error=f'exit {child.returncode}',stderr=child.stderr[-8000:])
            else: row=json.loads(child.stdout.strip().splitlines()[-1])
        except subprocess.TimeoutExpired: row=dict(c,error='timeout',timeout_seconds=a.timeout)
        except (ValueError,IndexError) as e: row=dict(c,error=repr(e))
        result['rows'].append(row); result.update(summarize(result['rows'],historical))
        tmp=a.output.with_suffix('.tmp'); tmp.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n'); tmp.replace(a.output)
        print(row.get('error',f'{row.get("median_seconds",0):.6f}s'),flush=True)


if __name__=='__main__': main()
