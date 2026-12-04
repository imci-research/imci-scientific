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
"""


class CudaVectorCosts:
    def __init__(self, x, centers, old, weights, device, tile_pairs):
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
        self.cp = cp
        self.device = device
        self.n, self.k, self.dim = n, k, dim
        self.tile_rows = min(n, tile_pairs // k)
        with cp.cuda.Device(device):
            self.x = cp.asarray(x, dtype=cp.float64, order="C")
            self.centers = cp.asarray(centers, dtype=cp.float64, order="C")
            self.old = cp.asarray(old, dtype=cp.int64)
            self.weights = cp.asarray(weights, dtype=cp.float64)
            self.kernel = cp.RawKernel(
                _SOURCE, "distance_scores", options=("--fmad=false",),
            )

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
            p = cp.asarray(potential)
            for first in range(0, self.n, self.tile_rows):
                last = min(self.n, first+self.tile_rows)
                rows = last-first
                raw = cp.empty((rows, self.k), dtype=cp.float64)
                scores = cp.empty_like(raw)
                pairs = rows*self.k
                self.kernel(
                    ((pairs+3)//4,), (128,),
                    (self.x, self.centers, self.old, self.weights, p,
                     np.int64(first), np.int64(rows), np.int64(self.k),
                     np.int64(self.dim), np.float64(multiplier), raw, scores),
                )
                if not bool(cp.isfinite(raw).all() & cp.isfinite(scores).all()):
                    raise ValueError("distance or reduced cost overflow")
                # Stable score order resolves equal scores by destination index.
                indices = cp.argsort(scores, axis=1)[:, :width]
                selected = cp.take_along_axis(raw, indices, axis=1)
                historical = self.old[first:last, None]
                historical_cost = cp.take_along_axis(raw, historical, axis=1)
                all_indices = cp.asnumpy(cp.concatenate((indices, historical), axis=1))
                all_costs = cp.asnumpy(cp.concatenate((selected, historical_cost), axis=1))
                minima[first:last] = cp.asnumpy(scores.min(axis=1))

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
        lower = math.fsum(minima)
        if not math.isfinite(lower):
            raise ValueError("bound overflow")
        return ptr, dst[:offset], costs[:offset], lower
