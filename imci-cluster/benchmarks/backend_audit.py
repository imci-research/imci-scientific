"""Independent 80-digit arithmetic audit of the integrated evaluators."""
import argparse
from decimal import Decimal, localcontext
import json
from pathlib import Path

import numpy as np


def reference(c, x, sigma):
    with localcontext() as ctx:
        ctx.prec = 80
        s = Decimal.from_float(float(sigma))
        t = [[(Decimal.from_float(float(a))-Decimal.from_float(float(b)))/s for a,b in zip(x,p)] for p in c]
        u = [sum(z*z for z in r)/2 for r in t]
        w = [(min(u)-a).exp() for a in u]
        total = sum(w)
        w = [a/total for a in w]
        v = sum(a*b for a,b in zip(w,u))
        g = [sum(a*(1+v-b)*r[j] for a,b,r in zip(w,u,t)) for j in range(len(x))]
        return np.array([float(v), *(float(z) for z in g)])


def run(host_only=False):
    from imci.cluster import _cuda, QuantumPotential
    cp = None if host_only else _cuda.cuda_module(required=True)
    c0 = np.array([[-1.,0.],[1.,0.],[.25,0.]])
    rows = []
    for geometry in ['axis','rotated','translated']:
        m = np.array([[.6,.8],[-.8,.6]]) if geometry=='rotated' else np.eye(2)
        origin = np.array([1e8,-1e8]) if geometry=='translated' else np.zeros(2)
        c = c0 @ m + origin
        for sigma in [.3,1.,2.]:
            q = np.array([[x,y] for x in [-1.25,0.,.37,2.] for y in [0.,1e4,1e8]]) @ m + origin
            expected = np.stack([reference(c,x,sigma) for x in q])
            methods = {}
            if host_only:
                v,g = _cuda.MatrixGaussian(np,c,sigma,32).evaluate(q)
                methods['numpy-matrix'] = np.column_stack((v,g))
            else:
                for name, cls in [('matrix',_cuda.MatrixGaussian),('fused',_cuda.FusedGaussian)]:
                    v,g = cls(cp,c,sigma,32).evaluate(q)
                    methods[name] = np.column_stack((v,g))
                v,g = QuantumPotential(c,sigma,workers=1).evaluate(q)
                methods['rust'] = np.column_stack((v,g*sigma))
            for name, actual in methods.items():
                for i,(r,z) in enumerate(zip(expected,actual)):
                    e = np.abs(z-r)/np.maximum(1.,np.abs(r))
                    tang = abs((z[1:]-r[1:])@m[0])
                    rows.append(dict(geometry=geometry,mode=name,sigma=sigma,query=q[i].tolist(),
                        max_scaled_error=float(e.max()) if np.isfinite(e).all() else None,
                        tangent_error=float(tang) if np.isfinite(tang) else None))
    summary = []
    for name in sorted({r['mode'] for r in rows}):
        for geometry in ['axis','rotated','translated']:
            rr = [r for r in rows if r['mode']==name and r['geometry']==geometry]
            e = [r['max_scaled_error'] for r in rr if r['max_scaled_error'] is not None]
            t = [r['tangent_error'] for r in rr if r['tangent_error'] is not None]
            summary.append(dict(mode=name,geometry=geometry,probes=len(rr),nonfinite=len(rr)-len(e),
                                max_scaled_error=max(e,default=None),max_tangent_error=max(t,default=None)))
    return dict(host_only=host_only,summary=summary,rows=rows)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--host-only',action='store_true')
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    result=run(a.host_only)
    a.output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps(result['summary'],indent=2))


if __name__=='__main__':
    main()
