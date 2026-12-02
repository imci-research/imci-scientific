"""Fixed-width QC, native scaling, and bandwidth selection experiments."""
import argparse
import hashlib
import importlib.metadata as md
import json
import os
import platform
import resource
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.datasets import load_iris, load_wine, load_breast_cancer, make_blobs, make_moons, make_circles
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits, threadpool_info


def data(name):
    if name == 'iris': x, y = load_iris(return_X_y=True)
    elif name == 'wine': x, y = load_wine(return_X_y=True)
    elif name == 'breast-cancer': x, y = load_breast_cancer(return_X_y=True)
    elif name == 'moons': x, y = make_moons(n_samples=400, noise=.06, random_state=42)
    elif name == 'circles': x, y = make_circles(n_samples=400, factor=.45, noise=.035, random_state=42)
    elif name == 'unequal': x, y = make_blobs(n_samples=[100, 200, 300], centers=[[-4, -3], [0, 3], [4, -2]], cluster_std=[.25, .6, 1.1], random_state=42)
    elif name.startswith('blobs-'):
        _, n, d = name.split('-'); x,y = make_blobs(n_samples=int(n), n_features=int(d), centers=4, cluster_std=.5, random_state=42)
    else: raise ValueError(name)
    return np.ascontiguousarray(StandardScaler().fit_transform(x), dtype=np.float64), np.asarray(y)


def versions():
    out = {}
    for p in ['imci-cluster', 'falcondale', 'numpy', 'scipy', 'scikit-learn', 'threadpoolctl']:
        try: out[p] = md.version(p)
        except md.PackageNotFoundError: out[p] = None
    return out


def peak():
    # Linux ru_maxrss is KiB; macOS is bytes.
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024**2 if sys.platform == 'darwin' else 1024)


def score(x, labels, truth, silhouette=False):
    ok = labels >= 0
    _, counts = np.unique(labels[ok], return_counts=True)
    result = dict(assigned=int(ok.sum()), clusters=len(counts), smallest=int(counts.min()) if len(counts) else 0,
                  ari_truth=float(adjusted_rand_score(truth, labels)),
                  ari_assigned=float(adjusted_rand_score(truth[ok], labels[ok])) if ok.sum()>1 else None)
    if silhouette:
        result['silhouette'] = float(silhouette_score(x[ok], labels[ok])) if 1<len(counts)<ok.sum() else None
    return result


def run_case(case):
    from imci.cluster import QuantumClustering, QuantumPotential
    name, backend, workers, sigma, merge, repeats = (case[k] for k in ['dataset','backend','workers','sigma','merge','repeats'])
    x, truth = data(name)
    if sigma is None: sigma = .45*np.sqrt(x.shape[1])
    sigma = float(sigma)
    if backend.startswith('falcondale'):
        from falcondale.clustering import SchrodingerClustering
        if md.version('falcondale') != '0.4.1': raise RuntimeError('install falcondale==0.4.1')
    grad_tol, max_iter = 1e-6, case['max_iter']
    lr = .1
    tol = lr*grad_tol/np.sqrt(x.shape[1]) if backend == 'falcondale-tight' else 1e-4
    def fit():
        if backend == 'rust':
            model = QuantumClustering(sigma, workers=workers, grad_tol=grad_tol, merge_tol=merge, max_iter=max_iter).fit(x)
            r=model.result_
            return np.asarray(r.labels), np.asarray(r.centers), dict(evaluations=int(r.evaluations.sum()), max_iterations=int(r.iterations.max()), statuses={str(k):int(v) for k,v in zip(*np.unique(r.statuses, return_counts=True))})
        # Official fixed-bandwidth routine, excluding grid selection/silhouette.
        model=SchrodingerClustering(sigmas=(1.,), learning_rate=lr, max_iter=max_iter, tol=tol, merge_distance=merge)
        labels, centers, iterations = model._fit_sigma(x,sigma)
        return np.asarray(labels), np.asarray(centers), dict(iterations=int(iterations), capped=bool(iterations>=max_iter), displacement_tol=float(tol))
    with threadpool_limits(limits=workers):
        before=peak(); times=[]; outputs=[]
        for _ in range(repeats):
            t=time.perf_counter(); labels, centers, diag = fit(); times.append(time.perf_counter()-t)
            outputs.append(labels.copy())
        rss=peak()
        # Common untimed endpoint-representative gradient audit. For Falcondale
        # these are averages of endpoints, not individual descent endpoints.
        if len(centers):
            model=QuantumPotential(x,sigma,workers=workers)
            g=model.gradient(centers)*sigma
            residuals=np.linalg.norm(g,axis=1)
            residual_max=float(residuals.max())
            residual_median=float(np.median(residuals))
        else: residual_max=residual_median=None
        return dict(case, sigma=sigma,n=len(x),d=x.shape[1],data_sha256=hashlib.sha256(x.tobytes()).hexdigest(),
                    seconds=times,median_seconds=float(np.median(times)),peak_rss_mib=rss,pre_fit_peak_rss_mib=before,
                    labels=labels.tolist(),center_residual_max=residual_max,center_residual_median=residual_median,
                    repeat_partition_ari_min=min(float(adjusted_rand_score(labels,a)) for a in outputs),
                    threadpools=threadpool_info(),**score(x,labels,truth,case['suite']=='bandwidth'),**diag)


def jobs(args):
    common=dict(repeats=args.repeats,max_iter=args.max_iter,merge=.01)
    if args.suite=='competitor':
        for name in ['iris','moons','circles','wine','blobs-1000-2','blobs-1000-16','blobs-2048-16','blobs-2048-64']:
            fixed={'iris':.65,'moons':.25,'circles':.25,'wine':1.5}.get(name)
            for w in args.workers:
                for b in ['rust','falcondale-default','falcondale-tight']:
                    yield dict(common,suite=args.suite,dataset=name,backend=b,workers=w,sigma=fixed)
    elif args.suite=='scale':
        for n in args.sizes:
            for d in args.dimensions:
                for w in args.workers:
                    yield dict(common,suite=args.suite,dataset=f'blobs-{n}-{d}',backend='rust',workers=w,sigma=None)
    elif args.suite=='bandwidth':
        for name in ['iris','moons','circles','wine','breast-cancer','unequal']:
            x,_=data(name)
            for s in [.15,.25,.35,.5,.75,1.,1.5,2.]:
                for b in ['rust','falcondale-default']:
                    yield dict(common,suite=args.suite,dataset=name,backend=b,workers=args.workers[-1],sigma=float(s*np.sqrt(x.shape[1])),relative_dimension_width=s)


def summarize(rows):
    comparisons=[]; groups={}
    for row in rows:
        if 'error' in row: continue
        key=(row['suite'],row['dataset'],row['workers'],row['sigma'],row['merge'])
        groups.setdefault(key,{})[row['backend']]=row
    for key, group in groups.items():
        if 'rust' not in group: continue
        a=group['rust']; la=np.asarray(a['labels'])
        for name,b in group.items():
            if name=='rust': continue
            if a['data_sha256'] != b['data_sha256']: raise RuntimeError('different inputs')
            lb=np.asarray(b['labels']); both=(la>=0)&(lb>=0)
            comparisons.append(dict(dataset=key[1],workers=key[2],sigma=key[3],backend=name,
                speedup=b['median_seconds']/a['median_seconds'],ari_all=float(adjusted_rand_score(la,lb)),
                ari_joint=float(adjusted_rand_score(la[both],lb[both])) if both.sum()>1 else None,
                both_assigned=int(both.sum()),assignment_agreement=float(np.mean((la>=0)==(lb>=0))),
                rust_peak_mib=a['peak_rss_mib'],competitor_peak_mib=b['peak_rss_mib']))
    selection=[]
    groups={}
    for r in rows:
        if r['suite']!='bandwidth' or 'error' in r: continue
        groups.setdefault((r['dataset'],r['backend']),[]).append(r)
    for (name,b), rr in groups.items():
        # Require full coverage; do not reward unassigned observations.
        admissible=[r for r in rr if r['assigned']==r['n'] and 2<=r['clusters']<=8 and r['smallest']>=max(3,int(np.ceil(.03*r['n']))) and r['silhouette'] is not None]
        if admissible:
            best=max(admissible,key=lambda r:r['silhouette'])
            selection.append(dict(dataset=name,backend=b,selected_sigma=best['sigma'],silhouette=best['silhouette'],ari_truth=best['ari_truth'],clusters=best['clusters'],admissible=len(admissible),evaluated=len(rr)))
        else: selection.append(dict(dataset=name,backend=b,admissible=0,evaluated=len(rr)))
    return dict(comparisons=comparisons,bandwidth_selection=selection)


def main():
    p=argparse.ArgumentParser(); p.add_argument('--suite',choices=['competitor','scale','bandwidth'],default='competitor'); p.add_argument('--workers',nargs='+',type=int,default=[1,24]); p.add_argument('--sizes',nargs='+',type=int,default=[5000,10000,20000]); p.add_argument('--dimensions',nargs='+',type=int,default=[2,16,64]); p.add_argument('--repeats',type=int,default=3); p.add_argument('--max-iter',type=int,default=500); p.add_argument('--timeout',type=float,default=300); p.add_argument('--output',type=Path,default=Path('comparison.json')); p.add_argument('--case'); p.add_argument('--limit',type=int); a=p.parse_args()
    if a.case:
        print(json.dumps(run_case(json.loads(a.case)),allow_nan=False)); return
    if min(a.workers)<1 or max(a.workers)>256 or min(a.sizes)<4 or min(a.dimensions)<1 or a.repeats<1 or a.max_iter<1 or a.timeout<=0: p.error('invalid benchmark arguments')
    result=dict(environment=dict(platform=platform.platform(),python=sys.version,versions=versions(),cpu_count=os.cpu_count(),threadpools=threadpool_info()),rows=[])
    plan=list(jobs(a)); plan=plan[:a.limit] if a.limit is not None else plan
    for i,case in enumerate(plan,1):
        print(f'{i}/{len(plan)} {case["dataset"]} {case["backend"]} workers={case["workers"]} sigma={case["sigma"]}',flush=True)
        env=dict(os.environ,OPENBLAS_NUM_THREADS=str(case['workers']),MKL_NUM_THREADS=str(case['workers']),OMP_NUM_THREADS=str(case['workers']),RAYON_NUM_THREADS=str(case['workers']))
        try:
            cp=subprocess.run([sys.executable,str(Path(__file__).resolve()),'--case',json.dumps(case)],env=env,capture_output=True,text=True,timeout=a.timeout)
            if cp.returncode: row=dict(case,error=f'exit {cp.returncode}',stderr=cp.stderr[-6000:])
            else: row=json.loads(cp.stdout.strip().splitlines()[-1])
        except subprocess.TimeoutExpired: row=dict(case,error='timeout',timeout_seconds=a.timeout)
        except (ValueError,IndexError) as e: row=dict(case,error=repr(e))
        result['rows'].append(row); result.update(summarize(result['rows']))
        a.output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
        print(row.get('error',f'{row.get("median_seconds",0):.3f}s'),flush=True)

if __name__=='__main__': main()
