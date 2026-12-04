"""Compare exact integer transportation subproblems on identical CSR graphs."""
import argparse
import csv
from time import perf_counter
import numpy as np
from ortools.graph.python import min_cost_flow
from imci.assign._native import TransportGraph
from scale import instance

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--output",default="transport.csv")
    args=parser.parse_args()
    results=[]
    for n,k,degree in [(1024,64,5),(16384,256,5),(100000,1024,5)]:
        ptr,dst,d,old,a,cap=instance(n,k,degree,42)
        rows=np.repeat(np.arange(n,dtype=np.int32),degree)
        targets=(n+dst).astype(np.int32)
        supply=np.r_[np.ones(n,dtype=np.int64),-cap]
        t=perf_counter()
        solver=min_cost_flow.SimpleMinCostFlow()
        arcs=solver.add_arcs_with_capacity_and_unit_cost(
            rows,targets,np.ones(len(d),dtype=np.int64),d)
        solver.set_nodes_supplies(np.arange(n+k,dtype=np.int32),supply)
        status=solver.solve()
        assert status==solver.OPTIMAL, status
        ref_cost=int(solver.optimal_cost())
        flows=solver.flows(arcs)
        assert np.all((flows==0)|(flows==1))
        assert np.array_equal(np.bincount(rows[flows==1],minlength=n),np.ones(n,dtype=np.int64))
        assert np.array_equal(np.bincount(dst[flows==1],minlength=k),cap)
        assert ref_cost==int(d[flows==1].sum())
        ort_seconds=perf_counter()-t
        t=perf_counter()
        graph=TransportGraph(ptr.tolist(),dst.tolist(),old.tolist(),k)
        z,_,work=graph.solve(d.tolist(),300_000_000,False)
        if z is None:
            native_cost=None
            exact=False
        else:
            z=np.asarray(z)
            sel=dst==z[rows]
            assert sel.sum()==n and np.array_equal(np.bincount(z,minlength=k),cap)
            native_cost=int(d[sel].sum())
            exact=native_cost==ref_cost
            assert exact,(native_cost,ref_cost)
        native_seconds=perf_counter()-t
        result=dict(n=n,k=k,edges=len(d),ortools_seconds=ort_seconds,
                    native_seconds=native_seconds,ortools_objective=ref_cost,
                    native_objective=native_cost,native_work=work,exact=exact)
        results.append(result)
        print(result,flush=True)
    with open(args.output,"w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=results[0])
        writer.writeheader()
        writer.writerows(results)
    if not all(r["exact"] for r in results):
        raise SystemExit("transport scaling gate failed")

if __name__=="__main__":
    main()
