import argparse
from decimal import Decimal, localcontext
import json
from pathlib import Path
import numpy as np
import numba
from threadpoolctl import threadpool_limits
from reference import numpy_batch, numba_batch
from imci.cluster import QuantumPotential

def native_batch(c, x, sigma):
    v, g = QuantumPotential(c, sigma, workers=1).evaluate(x)
    return np.column_stack((v, g))


def decimal_reference(c,x,sigma):
    with localcontext() as ctx:
        ctx.prec=80
        s=Decimal.from_float(float(sigma))
        rows=[[ (Decimal.from_float(float(v))-Decimal.from_float(float(w)))/s for v,w in zip(x,row)] for row in c]
        u=[sum(t*t for t in row)/2 for row in rows]
        lo=min(u); w=[(lo-v).exp() for v in u]; z=sum(w); w=[v/z for v in w]
        v=sum(a*b for a,b in zip(w,u)); grad=[]
        for j in range(len(x)):
            grad.append(sum(a*(1+v-b)*row[j] for a,b,row in zip(w,u,rows))/s)
        return np.array([float(v),*(float(t) for t in grad)])


def main():
    p=argparse.ArgumentParser(); p.add_argument('--output',default='audit.json');a=p.parse_args()
    numba.set_num_threads(1)
    bs={'numpy':numpy_batch,'numba':numba_batch,'rust':native_batch}
    c=np.array([[-1.,0.],[1.,0.],[.25,0.]])
    probes=[(c,np.array([x,y]),s) for x in (-1.25,0.,.37,2.) for y in (0.,1e4,1e8) for s in (.3,1.,2.)]
    rows=[]
    with threadpool_limits(limits=1,user_api='blas'):
        for c,x,s in probes:
            expected=decimal_reference(c,x,s)
            for name,f in bs.items():
                actual=f(c,x[None,:],s)[0]; e=np.abs(actual-expected)/np.maximum(1.,np.abs(expected))
                rows.append(dict(backend=name,x=x.tolist(),sigma=s,max_scaled_error=float(e.max()),transverse_gradient_abs_error=float(abs(actual[1]-expected[1]))))
    summary={name:{'probes':sum(r['backend']==name for r in rows),'max_scaled_error':max(r['max_scaled_error'] for r in rows if r['backend']==name),'max_transverse_gradient_abs_error':max(r['transverse_gradient_abs_error'] for r in rows if r['backend']==name)} for name in bs}
    print(summary);Path(a.output).write_text(json.dumps(dict(summary=summary,rows=rows),indent=2)+'\n')
    assert summary['numba']['max_scaled_error']<1e-10
    assert summary['rust']['max_scaled_error']<1e-10

if __name__=='__main__':main()
