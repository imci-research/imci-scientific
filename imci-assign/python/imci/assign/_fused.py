"""CUDA row-block selection and refinement."""

SOURCE = r"""
#define BLOCK 256
#define WARPS 8
#define CAP 128

__device__ __forceinline__ bool less_pair(double a, int i, double b, int j) {
    return a < b || (a == b && i < j);
}

extern "C" __global__
void fused_select(
    const float* raw, const double* x, const double* centers,
    const long long* old, const double* weights, const double* potential,
    const double* xerr, const double* cerr, const double* pmax,
    const double* screen_error, int gemm,
    long long first, long long k, long long dim, int width, double multiplier,
    long long* out_index, double* out_cost, double* out_min, int* status,
    int* counts, int profiling
) {
    const double inf = __longlong_as_double(0x7ff0000000000000LL);
    const int t = threadIdx.x, lane = t & 31, warp = t / 32;
    const long long row = blockIdx.x, i = first + row;
    const int hist = (int)old[i];
    const double penalty = multiplier * weights[i];
    extern __shared__ double scores[];
    __shared__ double vals[WARPS], cutoff, envelope;
    __shared__ int ids[WARPS], cutoff_id, invalid, count;
    __shared__ int candidate[CAP];
    __shared__ double costs[CAP], refined[CAP];
    if (t == 0) {
        invalid = count = status[row] = 0;
        if (profiling) {
            counts[2*row] = 0;
            counts[2*row+1] = 0;
        }
        cutoff = -inf;
        cutoff_id = -1;
    }
    __syncthreads();
    double largest = 0.0;
    for (int j = t; j < k; j += BLOCK) {
        double d = raw[row*k+j];
        double s = d + (j == hist ? 0.0 : penalty) - potential[j];
        scores[j] = s;
        if (!isfinite(d) || !isfinite(s)) atomicOr(&invalid, 1);
        largest = fmax(largest, d);
    }
    for (int step = 16; step > 0; step /= 2)
        largest = fmax(largest, __shfl_down_sync(0xffffffffu, largest, step));
    if (lane == 0) vals[warp] = largest;
    __syncthreads();
    if (t == 0) {
        largest = 0.0;
        for (int w = 0; w < WARPS; ++w) largest = fmax(largest, vals[w]);
        // Same numerical error envelope as the unfused scan.
        double gamma = 32.0 * 1.1920928955078125e-7 * ((dim+31)/32+8);
        double rounding = gamma/(1.0-gamma)*largest + 1e-30;
        double e = sqrt((double)dim)*(xerr[i]+cerr[0]);
        double err = rounding + 2.0*sqrt(largest+rounding)*e + e*e;
        envelope = 2.0*err + 64.0*2.220446049250313e-16*(dim+8)*
            (1.0+largest+err+pmax[0]+fabs(penalty));
        if (gemm) {
            // GEMM uses an absolute norm-based error bound, not a relative
            // bound on the potentially cancellation-dominated distances.
            const double err = screen_error[row];
            envelope = err + 64.0*2.220446049250313e-16*(dim+8)*
                (1.0+largest+err+pmax[0]+fabs(penalty));
        }
        if (!isfinite(envelope)) invalid = 1;
    }
    __syncthreads();
    if (invalid) {
        if (t == 0) status[row] = 1;
        return;
    }
    // Successive block minima determine the kth score without a full sort.
    for (int rank = 0; rank < width; ++rank) {
        double prev = cutoff, best = inf;
        int prev_id = cutoff_id, id = 2147483647;
        for (int j = t; j < k; j += BLOCK) {
            double s = scores[j];
            if (less_pair(prev, prev_id, s, j) && less_pair(s, j, best, id)) {
                best = s;
                id = j;
            }
        }
        for (int step = 16; step > 0; step /= 2) {
            double v = __shfl_down_sync(0xffffffffu, best, step);
            int j = __shfl_down_sync(0xffffffffu, id, step);
            if (less_pair(v, j, best, id)) { best = v; id = j; }
        }
        if (lane == 0) { vals[warp] = best; ids[warp] = id; }
        __syncthreads();
        if (t == 0) {
            best = inf;
            id = 2147483647;
            for (int w = 0; w < WARPS; ++w)
                if (less_pair(vals[w], ids[w], best, id)) {
                    best = vals[w]; id = ids[w];
                }
            cutoff = best;
            cutoff_id = id;
        }
        __syncthreads();
    }
    double threshold = cutoff + 2.0*envelope;
    for (int j = t; j < k; j += BLOCK) {
        if (j == hist || scores[j] <= threshold) {
            int pos = atomicAdd(&count, 1);
            if (pos < CAP) candidate[pos] = j;
        }
    }
    __syncthreads();
    if (t == 0 && profiling) counts[2*row] = count;
    if (count > CAP || count < width || count*4 >= k) {
        if (t == 0) status[row] = 1;
        return;
    }
    if (t == 0 && profiling) counts[2*row+1] = count;
    // Match the FP64 reference warp reduction for all retained pairs.
    for (int pos = warp; pos < count; pos += WARPS) {
        int j = candidate[pos];
        double sum = 0.0;
        for (long long d = lane; d < dim; d += 32) {
            double delta = x[i*dim+d] - centers[(long long)j*dim+d];
            sum += delta*delta;
        }
        for (int step = 16; step > 0; step /= 2)
            sum += __shfl_down_sync(0xffffffffu, sum, step);
        if (lane == 0) {
            double s = sum + (j == hist ? 0.0 : penalty) - potential[j];
            costs[pos] = sum;
            refined[pos] = s;
            if (!isfinite(sum) || !isfinite(s)) atomicOr(&invalid, 1);
        }
    }
    __syncthreads();
    if (invalid) {
        if (t == 0) status[row] = 1;
        return;
    }
    if (t == 0) {
        long long offset = row*(width+1);
        for (int pos = 0; pos < count; ++pos)
            if (candidate[pos] == hist) {
                out_index[offset+width] = hist;
                out_cost[offset+width] = costs[pos];
            }
        // Secondary destination key makes compaction order immaterial.
        for (int rank = 0; rank < width; ++rank) {
            int best = -1;
            for (int pos = 0; pos < count; ++pos)
                if (isfinite(refined[pos]) &&
                    (best < 0 || less_pair(refined[pos], candidate[pos],
                                         refined[best], candidate[best])))
                    best = pos;
            if (best < 0) { status[row] = 1; return; }
            out_index[offset+rank] = candidate[best];
            out_cost[offset+rank] = costs[best];
            if (rank == 0) out_min[row] = refined[best];
            refined[best] = inf;
        }
    }
}
"""
