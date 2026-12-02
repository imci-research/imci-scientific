"""Check independent numerical baselines without the compiled extension."""
import json
from pathlib import Path

import numba
import numpy as np
from sklearn.datasets import load_iris, make_blobs, make_moons
from sklearn.metrics import adjusted_rand_score
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from reference import classify_result, descend, numpy_batch, numba_batch, reference


def main():
    rng=np.random.default_rng(42)
    results={"kernel":[], "clustering":[]}
    numba.set_num_threads(1)
    with threadpool_limits(limits=1,user_api='blas'):
        for d in (1,2,16,64,128):
            c,x=rng.normal(size=(37,d)),rng.normal(size=(19,d))
            for sigma in (.25,1.,4.):
                expected=reference(c,x,sigma)
                for name,fn in [('numpy',numpy_batch),('numba',numba_batch)]:
                    actual=fn(c,x,sigma)
                    e=float(np.max(np.abs(actual-expected)/np.maximum(1.,np.abs(expected))))
                    assert e<1e-10,(name,d,sigma,e)
                    results['kernel'].append(dict(backend=name,d=d,sigma=sigma,max_scaled_error=e))
        sets=[('iris',*load_iris(return_X_y=True),.65),('moons',*make_moons(n_samples=240,noise=.06,random_state=42),.25),('blobs',*make_blobs(n_samples=300,centers=4,n_features=8,cluster_std=.5,random_state=42),.55)]
        for name,c,_,sigma in sets:
            c=StandardScaler().fit_transform(c)
            a=classify_result(c,sigma,descend(c,sigma,numpy_batch))
            b=classify_result(c,sigma,descend(c,sigma,numba_batch))
            ari=float(adjusted_rand_score(a['labels'],b['labels']))
            assert ari==1.0,(name,ari)
            results['clustering'].append(dict(dataset=name,ari=ari,numpy_assigned=int((a['labels']>=0).sum()),numba_assigned=int((b['labels']>=0).sum()),numpy_clusters=len(a['centers']),numba_clusters=len(b['centers'])))
        c=np.array([[-1.],[-1.],[-1.],[0.],[1.],[1.],[1.]])
        r=classify_result(c,.8,descend(c,.8,numpy_batch))
        assert r['labels'][3]==-1 and r['statuses'][3]=='nonminimum'
        results['symmetric_maximum_rejected']=True
    print(json.dumps(results,indent=2))


if __name__=='__main__': main()
