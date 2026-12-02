"""Kernel and full-fit comparisons using identical data and thread budgets."""
import argparse
import json
import platform
import time
from pathlib import Path

import numba
import numpy as np
import scipy
from sklearn.datasets import load_iris, make_blobs, make_moons
from sklearn.metrics import adjusted_rand_score
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_info, threadpool_limits

from imci.cluster import QuantumClustering, QuantumPotential
from reference import classify_result, descend, numpy_batch, numba_batch, reference


def timed(fn, repeats):
    elapsed = []
    for _ in range(repeats):
        t = time.perf_counter()
        result = fn()
        elapsed.append(1000*(time.perf_counter()-t))
    return result, elapsed


def error(a,b):
    return float(np.max(np.abs(a-b)/np.maximum(1.,np.abs(b))))


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--workers', type=int, nargs='+', default=[1,4])
    p.add_argument('--repeats', type=int, default=3)
    p.add_argument('--sizes', type=int, nargs='+', default=[1000,2048])
    p.add_argument('--dimensions', type=int, nargs='+', default=[2,16,64,128])
    p.add_argument('--output', type=Path, default=Path('cluster-native-results.json'))
    p.add_argument('--skip-kernel', action='store_true')
    args=p.parse_args()
    if args.repeats<1 or min(args.workers)<1 or max(args.workers)>numba.config.NUMBA_NUM_THREADS or min(args.sizes)<4 or min(args.dimensions)<1:
        p.error('invalid repeats, workers, sizes or dimensions')
    rng=np.random.default_rng(2026)
    result=dict(environment=dict(platform=platform.platform(),processor=platform.processor(),numpy=np.__version__,numba=numba.__version__,scipy=scipy.__version__,threadpools=threadpool_info()),kernel=[],clustering=[])
    def save(): args.output.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    def record(kind,row):
        result[kind].append(row); print(json.dumps(row),flush=True); save()
    if not args.skip_kernel:
        for n,q,d in [(512,256,2),(2048,512,16),(8192,512,64),(2048,256,128)]:
            c,x=rng.normal(size=(n,d)),rng.normal(size=(q,d)); sigma=np.sqrt(d)/2
            rv=reference(c,x[:8],sigma)
            for w in args.workers:
                numba.set_num_threads(w)
                with threadpool_limits(limits=w,user_api='blas'):
                    model=QuantumPotential(c,sigma,workers=w)
                    def native():
                        v,g=model.evaluate(x)
                        return np.column_stack((v,g))
                    for name,fn in [('numpy',lambda:numpy_batch(c,x,sigma)),('numba',lambda:numba_batch(c,x,sigma)),('rust',native)]:
                        e=error(fn()[:8],rv)
                        if e>1e-10: raise RuntimeError((name,n,d,e))
                        _,times=timed(fn,args.repeats)
                        record('kernel',dict(backend=name,n=n,q=q,d=d,workers=w,median_ms=float(np.median(times)),times_ms=times,max_scaled_error=e))
    sets=[('iris',*load_iris(return_X_y=True),.65),('moons',*make_moons(n_samples=240,noise=.06,random_state=42),.25),('blobs',*make_blobs(n_samples=300,centers=4,n_features=8,cluster_std=.5,random_state=42),.55)]
    for n in args.sizes:
        for d in args.dimensions:
            x,y=make_blobs(n_samples=n,centers=4,n_features=d,cluster_std=.5,random_state=42)
            sets.append((f'blobs-{n}-{d}',x,y,.45*np.sqrt(d)))
    for dataset,c,truth,sigma in sets:
        c=StandardScaler().fit_transform(c)
        for w in args.workers:
            numba.set_num_threads(w)
            with threadpool_limits(limits=w,user_api='blas'):
                # Exclude JIT compilation, but include model construction and grouping.
                numba_batch(c[:8],c[:4],sigma)
                def native_fit():
                    f=QuantumClustering(sigma,workers=w).fit(c).result_
                    return dict(labels=f.labels,centers=f.centers,endpoints=f.endpoints,statuses=f.statuses,evaluations=int(f.evaluations.sum()))
                baseline=None
                for name,fn in [('numpy',lambda:classify_result(c,sigma,descend(c,sigma,numpy_batch))),('numba',lambda:classify_result(c,sigma,descend(c,sigma,numba_batch))),('rust',native_fit)]:
                    f,times=timed(fn,args.repeats)
                    if baseline is None: baseline=f
                    assigned=f['labels']>=0
                    jointly_assigned=assigned&(baseline['labels']>=0)
                    row=dict(dataset=dataset,n=len(c),d=c.shape[1],sigma=float(sigma),workers=w,backend=name,median_ms=float(np.median(times)),times_ms=times,assigned=int(assigned.sum()),clusters=len(f['centers']),evaluations=int(f['evaluations']),status_counts={str(k):int(v) for k,v in zip(*np.unique(f['statuses'],return_counts=True))},ari_reference=float(adjusted_rand_score(baseline['labels'],f['labels'])),ari_jointly_assigned=float(adjusted_rand_score(baseline['labels'][jointly_assigned],f['labels'][jointly_assigned])) if jointly_assigned.any() else None,assignment_agreement=float(np.mean(assigned==(baseline['labels']>=0))),ari_truth=float(adjusted_rand_score(truth[assigned],f['labels'][assigned])) if assigned.any() else None)
                    record('clustering',row)
    save()


if __name__=='__main__': main()
