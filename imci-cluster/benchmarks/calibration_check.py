"""Compare calibrated automatic selection with held-out explicit fits."""
import argparse
import json
from pathlib import Path
import statistics
import time

import numpy as np
from imci.cluster import QuantumClustering
from imci.cluster.calibrate import _same_partition
from imci.cluster import _calibration as cal
from imci.cluster._cuda import cuda_module


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--workers', type=int, default=24)
    p.add_argument('--batch-size', type=int, default=4096)
    p.add_argument('--repeats', type=int, default=2)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    if a.repeats < 1:
        p.error('repeats must be positive')
    cp = cuda_module(required=True)
    if cal.load_profile(cp, a.workers, a.batch_size) is None:
        raise RuntimeError('run calibration explicitly before this check')
    rows = []
    for n, d in ((512,2),(512,16),(2048,4),(2048,16),(5000,2),(5000,32)):
        rng = np.random.default_rng(2026)
        x = np.concatenate((rng.normal(-2,.2,(n//2,d)),rng.normal(2,.2,(n-n//2,d))))
        timings, backends, labels, first = {}, {}, {}, {}
        for mode in ('rust','fused','matrix','auto'):
            device = 'cpu' if mode=='rust' else ('auto' if mode=='auto' else 'cuda')
            backend = mode if mode in ('matrix','fused') else 'auto'
            elapsed = []
            for i in range(a.repeats+1):
                t=time.perf_counter()
                q=QuantumClustering(.45*np.sqrt(d),workers=a.workers,batch_size=a.batch_size,
                    device=device,backend=backend).fit(x)
                seconds=time.perf_counter()-t
                if i==0:
                    first[mode]=seconds
                    backends[mode]=q.backend_
                    labels[mode]=q.labels_.copy()
                else:
                    elapsed.append(seconds)
                    assert q.backend_==backends[mode]
                    assert _same_partition(q.labels_,labels[mode])
                assert np.all(q.labels_>=0)
            timings[mode]=statistics.median(elapsed)
        assert all(_same_partition(labels['rust'],v) for v in labels.values())
        best=min(('rust','fused','matrix'),key=timings.get)
        row=dict(n=n,d=d,timings=timings,first_seconds=first,selected=backends['auto'],
                 fastest=best,auto_over_fastest=timings['auto']/timings[best],partition_agreement=True)
        rows.append(row)
        a.output.write_text(json.dumps(rows,indent=2,allow_nan=False)+'\n')
        print(json.dumps(row),flush=True)


if __name__=='__main__':
    main()
