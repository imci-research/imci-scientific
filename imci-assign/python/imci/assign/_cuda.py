"""CUDA distance and reduced-cost scans."""

import math
import operator

import numpy as np


_SOURCE = r"""
extern "C" __global__
void distance_scores(
    const double* x, const double* centers, const long long* old,
    const double* weights, const double* potential,
    long long first, long long rows, long long k, long long dim,
    double multiplier, double* costs, double* scores
) {
    // One warp per pair; contiguous coordinate loads and FP64 reduction.
    const int lane = threadIdx.x & 31;
    const long long pair = (long long)blockIdx.x * (blockDim.x / 32)
                         + threadIdx.x / 32;
    if (pair >= rows * k) return;
    const long long i = first + pair / k;
    const long long j = pair % k;
    double sum = 0.0;
    for (long long d = lane; d < dim; d += 32) {
        double delta = x[i * dim + d] - centers[j * dim + d];
        sum += delta * delta;
    }
    for (int step = 16; step > 0; step /= 2)
        sum += __shfl_down_sync(0xffffffffu, sum, step);
    if (lane == 0) {
        costs[pair] = sum;
        const double penalty = j == old[i] ? 0.0 : multiplier * weights[i];
        scores[pair] = sum + penalty - potential[j];
    }
}

extern "C" __global__
void screen_distances(
    const float* x, const float* centers, long long first,
    long long rows, long long k, long long dim, float* raw
) {
    const int lane = threadIdx.x & 31;
    const long long pair = (long long)blockIdx.x * (blockDim.x / 32)
                         + threadIdx.x / 32;
    if (pair >= rows * k) return;
    const long long i = first + pair / k;
    const long long j = pair % k;
    float sum = 0.0f;
    for (long long d = lane; d < dim; d += 32) {
        float delta = x[i * dim + d] - centers[j * dim + d];
        sum += delta * delta;
    }
    for (int step = 16; step > 0; step /= 2)
        sum += __shfl_down_sync(0xffffffffu, sum, step);
    if (lane == 0) raw[pair] = sum;
}

extern "C" __global__
void refine_distances(
    const double* x, const double* centers, const long long* rows,
    const long long* cols, long long first, long long count, long long dim,
    double* raw
) {
    const int lane = threadIdx.x & 31;
    const long long pair = (long long)blockIdx.x * (blockDim.x / 32)
                         + threadIdx.x / 32;
    if (pair >= count) return;
    const long long i = first + rows[pair];
    const long long j = cols[pair];
    double sum = 0.0;
    for (long long d = lane; d < dim; d += 32) {
        double delta = x[i * dim + d] - centers[j * dim + d];
        sum += delta * delta;
    }
    for (int step = 16; step > 0; step /= 2)
        sum += __shfl_down_sync(0xffffffffu, sum, step);
    if (lane == 0) raw[pair] = sum;
}
"""


class CudaVectorCosts:
    def __init__(self, x, centers, old, weights, device, tile_pairs, precision="fp64"):
        try:
            import cupy as cp
        except ImportError as exc:
            raise ImportError("CUDA requires the imci-assign[cuda12] extra") from exc

        device = operator.index(device)
        tile_pairs = operator.index(tile_pairs)
        n, dim = x.shape
        k = len(centers)
        if device < 0 or not k <= tile_pairs <= 2**27:
            raise ValueError("device must be nonnegative and tile_pairs between k and 2**27")
        if not np.isfinite(x).all() or not np.isfinite(centers).all():
            raise ValueError("invalid vector inputs")
        if precision not in ("fp64", "mixed", "fused", "gemm"):
            raise ValueError("precision must be 'fp64', 'mixed', 'fused' or 'gemm'")
        self.precision = precision
        self.cp = cp
        self.device = device
        self.n, self.k, self.dim = n, k, dim
        self.tile_rows = min(n, tile_pairs // k)
        with cp.cuda.Device(device):
            self.x = cp.asarray(x, dtype=cp.float64, order="C")
            self.centers = cp.asarray(centers, dtype=cp.float64, order="C")
            self.old = cp.asarray(old, dtype=cp.int64, order="C")
            self.weights = cp.asarray(weights, dtype=cp.float64, order="C")
            self.kernel = cp.RawKernel(
                _SOURCE, "distance_scores", options=("--fmad=false",),
            )

            self.screen = None
            self.refine = None
            self.fused = None
            self.gemm = None
            self.profile = None
            self.gemm_tiles = 0
            self.fused_fallback_tiles = 0
            if precision in ("mixed", "fused", "gemm") and dim <= 4096:
                # The screening error model assumes normal FP32 arithmetic,
                # with a separate absolute allowance for underflow.
                maximum = max(float(np.max(np.abs(x))), float(np.max(np.abs(centers))))
                if maximum <= 1e15:
                    self.x32 = self.x.astype(cp.float32)
                    self.centers32 = self.centers.astype(cp.float32)
                    self.x_error = cp.max(cp.abs(self.x-self.x32), axis=1)
                    self.center_error = cp.max(cp.abs(self.centers-self.centers32))
                    self.screen = cp.RawKernel(
                        _SOURCE, "screen_distances", options=("--fmad=false", "--ftz=false"),
                    )
                    self.refine = cp.RawKernel(
                        _SOURCE, "refine_distances", options=("--fmad=false",),
                    )
                    if precision in ("fused", "gemm"):
                        from ._fused import SOURCE
                        self.fused = cp.RawKernel(
                            SOURCE, "fused_select", options=("--fmad=false",),
                        )
                        if precision == "gemm" and maximum <= 60000 and k <= 4096:
                            from ._gemm import GemmScreen
                            self.gemm = GemmScreen(cp, self.x, self.centers)

    def _mark(self, stage):
        if self.profile is not None:
            self.profile.mark(stage)

    def _fp64_tile(self, first, last, width, p, multiplier):
        cp = self.cp
        rows = last-first
        raw = cp.empty((rows, self.k), dtype=cp.float64)
        scores = cp.empty_like(raw)
        pairs = rows*self.k
        if self.profile is not None:
            self.profile.add("fp64_pairs", pairs)
            self.profile.add("fp64_tiles", 1)
        self.kernel(
            ((pairs+3)//4,), (128,),
            (self.x, self.centers, self.old, self.weights, p,
             np.int64(first), np.int64(rows), np.int64(self.k),
             np.int64(self.dim), np.float64(multiplier), raw, scores),
        )
        if not bool(cp.isfinite(raw).all() & cp.isfinite(scores).all()):
            raise ValueError("distance or reduced cost overflow")
        indices = cp.argsort(scores, axis=1)[:, :width]
        selected = cp.take_along_axis(raw, indices, axis=1)
        historical = self.old[first:last, None]
        historical_cost = cp.take_along_axis(raw, historical, axis=1)
        return (
            cp.asnumpy(cp.concatenate((indices, historical), axis=1)),
            cp.asnumpy(cp.concatenate((selected, historical_cost), axis=1)),
            cp.asnumpy(scores.min(axis=1)),
        )

    def _mixed_tile(self, first, last, width, p, multiplier):
        cp = self.cp
        rows = last-first
        pairs = rows*self.k
        if self.screen is None or width*4 >= self.k:
            return self._fp64_tile(first, last, width, p, multiplier)
        raw = cp.empty((rows, self.k), dtype=cp.float32)
        self.screen(
            ((pairs+3)//4,), (128,),
            (self.x32, self.centers32, np.int64(first), np.int64(rows),
             np.int64(self.k), np.int64(self.dim), raw),
        )
        if not bool(cp.isfinite(raw).all()):
            return self._fp64_tile(first, last, width, p, multiplier)

        # Let S be the exact squared distance between rounded FP32 inputs.
        # Each coordinate subtraction, square, lane accumulation and warp
        # reduction incurs rounding. Use a deliberately loose gamma bound
        # plus an absolute underflow allowance. If F is the computed value,
        # |S-F| <= gamma/(1-gamma)*F + allowance.
        gamma = 32*np.finfo(np.float32).eps*((self.dim+31)//32+8)
        fmax = raw.max(axis=1).astype(cp.float64)
        rounding = gamma/(1-gamma)*fmax + 1e-30
        # The input conversion changes a difference vector by at most e
        # in Euclidean norm (triangle inequality).
        e = math.sqrt(self.dim)*(self.x_error[first:last]+self.center_error)
        distance_error = rounding + 2*cp.sqrt(fmax+rounding)*e + e*e
        hist = self.old[first:last]
        penalty = multiplier*self.weights[first:last]
        scores = raw.astype(cp.float64)
        scores += penalty[:, None]
        r = cp.arange(rows)
        scores[r, hist] = raw[r, hist]
        scores -= p[None, :]
        # Allow for FP64 distance reduction and score arithmetic, including
        # cancellation and threshold addition. This is a numerical envelope,
        # not a directed-rounding interval certificate.
        envelope = 2*distance_error + (
            64*np.finfo(np.float64).eps*(self.dim+8)
            * (1+fmax+distance_error+cp.abs(p).max()+cp.abs(penalty))
        )
        if not bool(cp.isfinite(scores).all() & cp.isfinite(envelope).all()):
            return self._fp64_tile(first, last, width, p, multiplier)
        cutoff = cp.partition(scores, width-1, axis=1)[:, width-1]
        # If every score differs from its FP64 counterpart by at most E,
        # any candidate above the approximate kth score + 2E cannot enter
        # the FP64 top k. Include equality and the historical destination.
        eligible = scores <= (cutoff+2*envelope)[:, None]
        eligible[r, hist] = True
        ii, jj = cp.nonzero(eligible)
        count = int(ii.size)
        if count*4 >= pairs:
            return self._fp64_tile(first, last, width, p, multiplier)
        # nonzero returns strided column views; RawKernel takes flat pointers.
        ii = cp.ascontiguousarray(ii, dtype=cp.int64)
        jj = cp.ascontiguousarray(jj, dtype=cp.int64)
        if self.profile is not None:
            self.profile.add("mixed_refined_pairs", count)
        refined = cp.empty(count, dtype=cp.float64)
        self.refine(
            ((count+3)//4,), (128,),
            (self.x, self.centers, ii, jj, np.int64(first),
             np.int64(count), np.int64(self.dim), refined),
        )
        # Use the same FP64 operation order as the reference tile.
        exact = refined + cp.where(jj == hist[ii], 0.0, penalty[ii]) - p[jj]
        if not bool(cp.isfinite(refined).all() & cp.isfinite(exact).all()):
            return self._fp64_tile(first, last, width, p, multiplier)
        ii, jj, refined, exact, hist = (
            cp.asnumpy(v) for v in (ii, jj, refined, exact, hist)
        )
        order = np.lexsort((jj, exact, ii))
        ii, jj, refined, exact = (v[order] for v in (ii, jj, refined, exact))
        counts = np.bincount(ii, minlength=rows)
        starts = np.cumsum(counts)-counts
        if np.any(counts < width):
            raise RuntimeError("incomplete candidate refinement")
        selected = np.arange(count)-np.repeat(starts, counts) < width
        historical = jj == hist[ii]
        return (
            np.column_stack((jj[selected].reshape(rows, width), hist)),
            np.column_stack((refined[selected].reshape(rows, width), refined[historical])),
            exact[starts],
        )


    def _fused_tile(self, first, last, width, p, multiplier):
        cp = self.cp
        if self.fused is None or width > 16 or self.k > 4096 or width*4 >= self.k:
            if self.profile is not None:
                self.profile.add("unsupported_tiles", 1)
            result = self._mixed_tile(first, last, width, p, multiplier)
            self._mark("fallback")
            return result
        rows = last-first
        pairs = rows*self.k
        if self.profile is not None:
            self.profile.add("screened_pairs", pairs)
            self.profile.add("fused_attempted_rows", rows)
        use_gemm = self.gemm is not None
        if use_gemm:
            raw, envelope = self.gemm.tile(first, last)
            self.gemm_tiles += 1
        else:
            raw = cp.empty((rows, self.k), dtype=cp.float32)
            self.screen(
                ((pairs+3)//4,), (128,),
                (self.x32, self.centers32, np.int64(first), np.int64(rows),
                 np.int64(self.k), np.int64(self.dim), raw),
            )
            envelope = self.x_error
        self._mark("screening")
        indices = cp.empty((rows, width+1), dtype=cp.int64)
        costs = cp.empty((rows, width+1), dtype=cp.float64)
        minima = cp.empty(rows, dtype=cp.float64)
        status = cp.empty(rows, dtype=cp.int32)
        potential_max = cp.abs(p).max()
        profiling = self.profile is not None
        counts = cp.empty((rows, 2), dtype=cp.int32) if profiling else status
        self.fused(
            (rows,), (256,),
            (raw, self.x, self.centers, self.old, self.weights, p,
             self.x_error, self.center_error, potential_max, envelope,
             np.int32(use_gemm), np.int64(first), np.int64(self.k), np.int64(self.dim),
             np.int32(width), np.float64(multiplier),
             indices, costs, minima, status, counts, np.int32(profiling)),
            shared_mem=self.k*8,
        )
        self._mark("selection_refinement")
        failed = bool(status.any())
        self._mark("status_check")
        if profiling:
            observed = cp.asnumpy(counts)
            self.profile.add("fused_eligible_pairs", int(observed[:, 0].sum(dtype=np.int64)))
            self.profile.add("fused_refined_pairs", int(observed[:, 1].sum(dtype=np.int64)))
            self.profile.add("fused_failed_rows", int(cp.asnumpy(status).sum(dtype=np.int64)))
            if use_gemm:
                self.profile.add("gemm_tiles", 1)
            self._mark("telemetry")
        if failed:
            self.fused_fallback_tiles += 1
            if profiling:
                self.profile.add("fallback_tiles", 1)
                self.profile.add("fallback_rows", rows)
            result = self._mixed_tile(first, last, width, p, multiplier)
            self._mark("fallback")
            return result
        result = cp.asnumpy(indices), cp.asnumpy(costs), cp.asnumpy(minima)
        self._mark("host_transfer")
        return result

    def scan(self, width, potential, multiplier, workers=1):
        cp = self.cp
        width = operator.index(width)
        potential = np.asarray(potential, dtype=np.float64)
        multiplier = float(multiplier)
        if (
            not 1 <= width <= self.k or potential.shape != (self.k,)
            or not np.isfinite(potential).all()
            or not math.isfinite(multiplier) or multiplier < 0
        ):
            raise ValueError("invalid candidate scan controls")
        ptr = np.empty(self.n+1, dtype=np.int64)
        ptr[0] = 0
        size = self.n * min(width+1, self.k)
        dst = np.empty(size, dtype=np.int64)
        costs = np.empty(size, dtype=np.float64)
        minima = np.empty(self.n, dtype=np.float64)
        offset = 0
        with cp.cuda.Device(self.device):
            p = cp.asarray(potential, dtype=cp.float64, order="C")
            self._mark("scan_setup")
            for first in range(0, self.n, self.tile_rows):
                last = min(self.n, first+self.tile_rows)
                rows = last-first
                if self.profile is not None:
                    self.profile.add("tiles", 1)
                tile = {"fp64": self._fp64_tile, "mixed": self._mixed_tile,
                        "fused": self._fused_tile, "gemm": self._fused_tile}[self.precision]
                all_indices, all_costs, minima[first:last] = tile(
                    first, last, width, p, multiplier,
                )

                if self.precision in ("fp64", "mixed"):
                    self._mark("direct_scan")
                # Convert to sorted, unique CSR rows on the host.
                order = np.argsort(all_indices, axis=1, kind="stable")
                all_indices = np.take_along_axis(all_indices, order, axis=1)
                all_costs = np.take_along_axis(all_costs, order, axis=1)
                keep = np.ones(all_indices.shape, dtype=bool)
                keep[:, 1:] = all_indices[:, 1:] != all_indices[:, :-1]
                counts = keep.sum(axis=1, dtype=np.int64)
                count = int(counts.sum())
                dst[offset:offset+count] = all_indices[keep]
                costs[offset:offset+count] = all_costs[keep]
                ptr[first+1:last+1] = offset + np.cumsum(counts)
                offset += count
                if self.profile is not None:
                    self.profile.mark("csr_assembly", synchronize=False)
        lower = math.fsum(minima)
        if self.profile is not None:
            self.profile.mark("bound_sum", synchronize=False)
        if not math.isfinite(lower):
            raise ValueError("bound overflow")
        return ptr, dst[:offset], costs[:offset], lower
