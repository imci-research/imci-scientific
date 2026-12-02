import numpy as np
from numba import njit, prange
from scipy.spatial import cKDTree


def inputs(c,x,sigma):
    c,x=(np.ascontiguousarray(v,dtype=np.float64) for v in (c,x))
    if c.ndim!=2 or x.ndim!=2 or not c.size or not x.size or c.shape[1]!=x.shape[1]:
        raise ValueError('incompatible center and query arrays')
    if not np.isfinite(c).all() or not np.isfinite(x).all() or not np.isfinite(sigma) or sigma<=0 or not np.isfinite(1./sigma):
        raise ValueError('finite inputs and positive finite inverse bandwidth required')
    return c,x,float(sigma)


def reference(c,x,sigma):
    c,x,sigma=inputs(c,x,sigma)
    t=(x[:,None,:]-c[None,:,:])/sigma
    u=.5*np.einsum('qnd,qnd->qn',t,t)
    w=np.exp(u.min(axis=1,keepdims=True)-u); w/=w.sum(axis=1,keepdims=True)
    v=np.einsum('qn,qn->q',w,u)
    mt=np.einsum('qn,qnd->qd',w,t)
    cov=np.einsum('qn,qn,qnd->qd',w,u-v[:,None],t)
    return np.column_stack((v,(mt-cov)/sigma))


def numpy_batch(c,x,sigma,block=64):
    c,x,sigma=inputs(c,x,sigma)
    origin=c[0].copy(); cs,xs=(c-origin)/sigma,(x-origin)/sigma
    c2=np.einsum('nd,nd->n',cs,cs)
    out=np.empty((len(x),x.shape[1]+1))
    for i in range(0,len(x),block):
        xb=xs[i:i+block]
        u=.5*(np.einsum('qd,qd->q',xb,xb)[:,None]+c2)-xb@cs.T
        lo=u.min(axis=1,keepdims=True); du=u-lo
        w=np.exp(-du); w/=w.sum(axis=1,keepdims=True)
        m=np.einsum('qn,qn->q',w,du)
        out[i:i+len(xb),0]=lo[:,0]+m
        out[i:i+len(xb),1:]=(xb-w@cs+(w*(du-m[:,None]))@cs)/sigma
    if not np.isfinite(out).all(): raise FloatingPointError('nonfinite result')
    return out


@njit(parallel=True,cache=True)
def fused(c,x,sigma):
    n,d=c.shape; inv=1./sigma
    out=np.empty((len(x),d+1))
    for i in prange(len(x)):
        nearest=0; u0=np.inf
        for k in range(n):
            u=0.
            for j in range(d):
                t=(x[i,j]-c[k,j])*inv; u+=t*t
            u*=.5
            if u<u0: u0=u; nearest=k
        a=np.zeros(d); b=np.zeros(d); z=0.; s=0.
        for k in range(n):
            du=0.
            for j in range(d):
                delta=(c[nearest,j]-c[k,j])*inv
                du+=delta*((x[i,j]-c[nearest,j])*inv+.5*delta)
            w=np.exp(-du); wd=w*du; z+=w; s+=wd
            for j in range(d):
                delta=(c[nearest,j]-c[k,j])*inv
                a[j]+=w*delta; b[j]+=wd*delta
        mu=s/z; out[i,0]=u0+mu
        for j in range(d):
            out[i,j+1]=((x[i,j]-c[nearest,j])*inv+(1.+mu)*(a[j]/z)-b[j]/z)*inv
    return out


def numba_batch(c,x,sigma):
    y=fused(*inputs(c,x,sigma))
    if not np.isfinite(y).all(): raise FloatingPointError('nonfinite result')
    return y


def descend(centers,sigma,backend,max_iter=500,grad_tol=1e-6,merge_tol=1e-2):
    # Batched Armijo descent; -1 labels are unresolved. Small gradients alone
    # do not establish that an endpoint is a minimum.
    c=np.ascontiguousarray(centers,dtype=np.float64); x=c.copy()
    status=np.zeros(len(x),dtype=np.int8); step=np.full(len(x),sigma*sigma); evaluations=0
    residuals=np.full(len(x),np.nan)
    for _ in range(max_iter):
        ids=np.flatnonzero(status==0)
        if not len(ids): break
        y=backend(c,x[ids],sigma); evaluations+=len(ids)
        g=y[:,1:]; norm2=np.einsum('ij,ij->i',g,g)
        residuals[ids]=np.sqrt(norm2)*sigma
        done=norm2<=(grad_tol/sigma)**2; status[ids[done]]=1
        ids,g,norm2,val=ids[~done],g[~done],norm2[~done],y[~done,0]
        for _ in range(40):
            if not len(ids): break
            trial=x[ids]-step[ids,None]*g; v=backend(c,trial,sigma)[:,0]; evaluations+=len(ids)
            good=v<=val-1e-4*step[ids]*norm2
            x[ids[good]]=trial[good]; step[ids[good]]=np.minimum(step[ids[good]]*1.5,16*sigma*sigma)
            ids,g,norm2,val=ids[~good],g[~good],norm2[~good],val[~good]; step[ids]*=.5
        status[ids]=2
    active=np.flatnonzero(status==0)
    if len(active):
        g=backend(c,x[active],sigma)[:,1:]; evaluations+=len(active)
        residuals[active]=np.linalg.norm(g,axis=1)*sigma
        status[active[residuals[active]<=grad_tol]]=1
    ids=np.flatnonzero(status==1); labels=np.full(len(x),-1,dtype=np.int64); parent=np.arange(len(ids))
    def root(i):
        while parent[i]!=i: parent[i]=parent[parent[i]]; i=parent[i]
        return i
    if len(ids):
        for i,j in cKDTree(x[ids]).query_pairs(merge_tol*sigma,output_type='ndarray'):
            a,b=root(i),root(j); parent[max(a,b)]=min(a,b)
        _,labels[ids]=np.unique([root(i) for i in range(len(ids))],return_inverse=True)
    return dict(endpoints=x,labels=labels,status=status,residuals=residuals,evaluations=evaluations)


def classify_result(c, sigma, result, merge_tol=1e-2, curvature_tol=1e-7):
    """Curvature check at least-residual representative of each component."""
    labels = result['labels'].copy()
    status = np.where(result['status']==1, 'stationary', 'unresolved').astype('U32')
    centers = []
    evaluations = result['evaluations']
    ids = np.flatnonzero(labels >= 0)
    residuals = result["residuals"]
    original = labels.copy()
    for label in np.unique(original[ids]):
        members = np.flatnonzero(original == label)
        rep = members[np.argmin(residuals[members])]
        x = result['endpoints'][rep]
        t = (x-c)/sigma
        u = 0.5*np.einsum('nd,nd->n', t,t)
        w = np.exp(u.min()-u); w /= w.sum()
        dt = t-w@t
        h = np.eye(c.shape[1]) + (dt.T*(w*(u-w@u-2)))@dt
        lo = np.linalg.eigvalsh(h)[0]
        evaluations += 1
        if lo > curvature_tol:
            labels[members] = len(centers); status[members] = 'assigned'; centers.append(x.copy())
        else:
            labels[members] = -1; status[members] = 'nonminimum' if lo < -curvature_tol else 'degenerate'
    return dict(result, labels=labels, statuses=status, centers=np.asarray(centers).reshape(-1,c.shape[1]), evaluations=evaluations)
