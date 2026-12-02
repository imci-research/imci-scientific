#define INF __longlong_as_double(0x7ff0000000000000LL)
#define QNAN __longlong_as_double(0x7ff8000000000000LL)
// One block per trajectory. Centers are stored feature-major.
// The potential and gradient use nearest-anchor relative squared distances.
#define B 128
#define W (B / 32)

template<bool Min> __device__ double reduce(double v, double *scratch) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    for (int k = 16; k; k >>= 1) {
        double z = __shfl_down_sync(0xffffffffu, v, k);
        v = Min ? fmin(v, z) : v + z;
    }
    if (!lane) scratch[warp] = v;
    __syncthreads();
    if (!warp) {
        v = lane < W ? scratch[lane] : (Min ? INF : 0.0);
        for (int k = 16; k; k >>= 1) {
            double z = __shfl_down_sync(0xffffffffu, v, k);
            v = Min ? fmin(v, z) : v + z;
        }
        if (!lane) scratch[0] = v;
    }
    __syncthreads();
    v = scratch[0];
    __syncthreads();
    return v;
}

__device__ double moments(const double *c, int n, int d, double inv,
    const double *q, double *g, double *u, double *w, double *red, bool grad) {
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    double best = INF;
    int idx = n;
    for (int i = tid; i < n; i += B) {
        double z = 0.0;
        for (int j = 0; j < d; ++j) {
            double t = (q[j] - c[(unsigned long long)j*n+i])*inv;
            z += 0.5*t*t;
        }
        if (z < best) { best = z; idx = i; }
    }
    double base = reduce<true>(best, red);
    if (!isfinite(base)) return QNAN;
    int anchor = (int)reduce<true>(best == base ? (double)idx : (double)n, red);
    double lo = 0.0;
    bool bad = false;
    for (int i = tid; i < n; i += B) {
        double z = 0.0;
        for (int j = 0; j < d; ++j) {
            const double a = c[(unsigned long long)j*n+anchor];
            const double delta = (a - c[(unsigned long long)j*n+i])*inv;
            z += delta*((q[j]-a)*inv + 0.5*delta);
        }
        u[i] = z;
        bad |= !isfinite(z);
        lo = fmin(lo,z);
    }
    if (__syncthreads_or(bad)) return QNAN;
    lo = reduce<true>(lo,red);
    double sum = 0.0, sum_u = 0.0;
    for (int i = tid; i < n; i += B) {
        double z = u[i]-lo, weight = exp(-z);
        u[i] = z; w[i] = weight;
        if (weight > 0.0) { sum += weight; sum_u += weight*z; }
    }
    sum = reduce<false>(sum,red);
    sum_u = reduce<false>(sum_u,red);
    if (!(sum > 0.0) || !isfinite(sum) || !isfinite(sum_u)) return QNAN;
    const double mean = sum_u/sum, v = (base+lo)+mean;
    if (!grad || !isfinite(v)) return v;
    // Each warp accumulates one feature at a time; all centers contribute.
    // Using centered u and relative coordinates avoids large common terms.
    for (int j = warp; j < d; j += W) {
        const double a = c[(unsigned long long)j*n+anchor];
        double md = 0.0, cov = 0.0, du_sum = 0.0;
        for (int i = lane; i < n; i += 32) {
            const double wi = w[i];
            if (wi == 0.0) continue;
            const double delta = (a-c[(unsigned long long)j*n+i])*inv;
            const double wd = wi*(u[i]-mean);
            md += wi*delta; cov += wd*delta; du_sum += wd;
        }
        for (int k=16; k; k >>= 1) {
            md += __shfl_down_sync(0xffffffffu,md,k);
            cov += __shfl_down_sync(0xffffffffu,cov,k);
            du_sum += __shfl_down_sync(0xffffffffu,du_sum,k);
        }
        if (!lane) {
            md /= sum;
            g[j] = (q[j]-a)*inv + md - (cov-du_sum*md)/sum;
        }
    }
    __syncthreads();
    bad = false;
    for (int j=tid; j<d; j+=B) bad |= !isfinite(g[j]);
    if (__syncthreads_or(bad)) return QNAN;
    return v;
}

extern "C" __global__ void qc_eval(const double *c, int n, int d, double inv,
    const double *starts, double *values, double *grads, double *work) {
    extern __shared__ double q[];
    __shared__ double red[W];
    const unsigned long long row = blockIdx.x, off = row*d;
    double *g = q+d, *u = work+row*(unsigned long long)n*2, *w = u+n;
    for (int j=threadIdx.x; j<d; j+=B) q[j] = starts[off+j];
    __syncthreads();
    double v = moments(c,n,d,inv,q,g,u,w,red,true);
    if (!threadIdx.x) values[row] = v;
    for (int j=threadIdx.x; j<d; j+=B) grads[off+j] = isfinite(v) ? g[j] : QNAN;
}

extern "C" __global__ void qc_solve(const double *c, int n, int d, double inv,
    double sigma, const double *starts, double tol, int max_iter,
    double *endpoints, double *residuals, int *statuses, int *iterations,
    int *evaluations, double *work) {
    extern __shared__ double q[];
    __shared__ double red[W];
    const int tid = threadIdx.x;
    const unsigned long long row = blockIdx.x, off = row*d;
    double *trial=q+d, *g=q+2*d, *u=work+row*(unsigned long long)n*2, *w=u+n;
    for (int j=tid; j<d; j+=B) q[j]=starts[off+j];
    __syncthreads();
    double step=1.0, residual=QNAN;
    int status=2, it=0, ev=0;
    for (it=0; it<=max_iter; ++it) {
        double v=moments(c,n,d,inv,q,g,u,w,red,true);
        ++ev;
        if (!isfinite(v)) { status=3; residual=QNAN; break; }
        double r2=0.0;
        for (int j=tid; j<d; j+=B) r2+=g[j]*g[j];
        r2=reduce<false>(r2,red); residual=sqrt(r2);
        if (!isfinite(residual)) { status=3; break; }
        if (residual<=tol) { status=0; break; }
        if (it==max_iter) break;
        bool accepted=false;
        for (int k=0; k<40; ++k) {
            bool changed=false, bad=false;
            for (int j=tid; j<d; j+=B) {
                trial[j]=q[j]-(step*g[j])*sigma;
                changed |= trial[j]!=q[j]; bad |= !isfinite(trial[j]);
            }
            int any=__syncthreads_or(changed), invalid=__syncthreads_or(bad);
            if (any && !invalid) {
                ++ev;
                double tv=moments(c,n,d,inv,trial,g,u,w,red,false);
                if (isfinite(tv) && tv<=v-1e-4*step*r2 && tv<=v) {
                    for (int j=tid; j<d; j+=B) q[j]=trial[j];
                    __syncthreads();
                    step=fmin(16.0,step*1.5); accepted=true; break;
                }
            }
            step*=0.5;
        }
        if (!accepted) { status=1; break; }
    }
    for (int j=tid; j<d; j+=B) endpoints[off+j]=q[j];
    if (!tid) { residuals[row]=residual; statuses[row]=status; iterations[row]=it; evaluations[row]=ev; }
}
