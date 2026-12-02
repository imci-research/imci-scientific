"""Sampled scale-space diagnostics for Gaussian quantum clustering."""
from dataclasses import dataclass
import math
import operator

import numpy as np


def _sigma(value):
    a = np.asarray(value)
    if a.ndim != 0 or np.iscomplexobj(a.item()):
        raise ValueError("bandwidth must be a real scalar")
    value = float(a.item())
    if not math.isfinite(value) or value <= 0:
        raise ValueError("bandwidth must be finite and positive")
    return value


@dataclass(frozen=True)
class BandwidthPartition:
    """Partition of the same observations at one bandwidth; -1 is unresolved."""

    sigma: float
    labels: np.ndarray
    backend: str | None = None

    def __post_init__(self):
        sigma = _sigma(self.sigma)
        labels = np.asarray(self.labels)
        if (labels.ndim != 1 or not len(labels) or labels.dtype.kind not in "iu"
                or np.any(labels < -1) or np.any(labels > np.iinfo(np.int64).max)):
            raise ValueError("expected nonempty integer labels >= -1 in int64 range")
        labels = labels.astype(np.int64, copy=True)
        labels.setflags(write=False)
        object.__setattr__(self, "sigma", sigma)
        object.__setattr__(self, "labels", labels)

    @property
    def n_clusters(self):
        return len(np.unique(self.labels[self.labels >= 0]))

    @property
    def coverage(self):
        return float(np.mean(self.labels >= 0))


def _pair_counts(a, b):
    if a.labels.shape != b.labels.shape:
        raise ValueError("inconsistent observation count")
    pairs, counts = np.unique(np.column_stack((a.labels, b.labels)), axis=0,
                              return_counts=True)
    rows, rc = np.unique(a.labels, return_counts=True)
    cols, cc = np.unique(b.labels, return_counts=True)
    return pairs, counts, dict(zip(map(int, rows), map(int, rc))), dict(zip(map(int, cols), map(int, cc)))


def _choose2(n):
    n = int(n)
    return n * (n - 1) // 2


def _ari(a, b):
    _, counts, rows, cols = _pair_counts(a, b)
    n = _choose2(len(a.labels))
    ab = sum(_choose2(c) for c in counts)
    aa = sum(_choose2(c) for c in rows.values())
    bb = sum(_choose2(c) for c in cols.values())
    # Integer arithmetic avoids overflow and cancellation in the adjusted index.
    denominator = n * (aa + bb) - 2 * aa * bb
    return 2 * (n * ab - aa * bb) / denominator if denominator else 1.0


@dataclass(frozen=True)
class MembershipLink:
    source: int
    target: int
    count: int
    source_fraction: float
    target_fraction: float
    jaccard: float


@dataclass(frozen=True)
class BandwidthTransition:
    start: float
    end: float
    ari: float
    links: tuple[MembershipLink, ...]


@dataclass(frozen=True)
class StableInterval:
    start: float
    end: float
    samples: int
    n_clusters: int
    min_ari: float

    @property
    def log_span(self):
        return math.log(self.end) - math.log(self.start)


@dataclass(frozen=True)
class BandwidthAnalysis:
    partitions: tuple[BandwidthPartition, ...]
    transitions: tuple[BandwidthTransition, ...]
    stable_intervals: tuple[StableInterval, ...]


def analyze_bandwidths(partitions, *, ari_threshold=0.9, min_clusters=2,
                       max_clusters=None, min_cluster_size=1):
    """Analyze observed partitions without choosing an optimal bandwidth.

    Unresolved observations are included as label -1 in transition links and
    ARI, but incomplete partitions cannot form stable intervals. Stability
    requires equal cluster counts and all pairwise ARIs at least the threshold.
    Intervals describe sampled bandwidths only, not intervening values.
    """
    samples = tuple(partitions)
    if not samples or any(not isinstance(p, BandwidthPartition) for p in samples):
        raise ValueError("expected BandwidthPartition objects")
    samples = tuple(sorted(samples, key=lambda p: p.sigma))
    if (len({p.sigma for p in samples}) != len(samples)
            or len({len(p.labels) for p in samples}) != 1):
        raise ValueError("expected unique bandwidths for the same observations")
    a = np.asarray(ari_threshold)
    if a.ndim != 0 or np.iscomplexobj(a.item()):
        raise ValueError("ari_threshold must be a real scalar")
    threshold = float(a.item())
    minimum = operator.index(min_clusters)
    maximum = max(minimum, len(samples[0].labels)) if max_clusters is None else operator.index(max_clusters)
    size = operator.index(min_cluster_size)
    if not 0 <= threshold <= 1 or minimum < 1 or size < 1 or maximum < minimum:
        raise ValueError("invalid stability criteria")
    counts = [np.unique(p.labels, return_counts=True)[1] for p in samples]
    clusters = [p.n_clusters for p in samples]
    eligible = [p.coverage == 1 and minimum <= k <= maximum and int(c.min()) >= size
                for p, k, c in zip(samples, clusters, counts)]
    cache = {}

    def agreement(i, j):
        if (i, j) not in cache:
            cache[i, j] = _ari(samples[i], samples[j])
        return cache[i, j]

    transitions = []
    for i, (a, b) in enumerate(zip(samples, samples[1:])):
        pairs, counts, rows, cols = _pair_counts(a, b)
        links = []
        for (u, v), c in zip(pairs, counts):
            u, v, c = int(u), int(v), int(c)
            links.append(MembershipLink(u, v, c, c / rows[u], c / cols[v],
                                        c / (rows[u] + cols[v] - c)))
        transitions.append(BandwidthTransition(a.sigma, b.sigma, agreement(i, i+1), tuple(links)))
    intervals = []
    for i, a in enumerate(samples):
        if not eligible[i]:
            continue
        last = i
        lowest = 1.0
        for j in range(i+1, len(samples)):
            if not eligible[j] or clusters[j] != clusters[i]:
                break
            pair_min = min(agreement(k, j) for k in range(i, j))
            if pair_min < threshold:
                break
            lowest = min(lowest, pair_min)
            last = j
        if last > i:
            intervals.append(StableInterval(a.sigma, samples[last].sigma, last-i+1,
                                            clusters[i], lowest))
    # Keep inclusion-maximal intervals; do not imply a nested hierarchy.
    intervals = [a for a in intervals if not any(
        b.start <= a.start and b.end >= a.end and (b.start < a.start or b.end > a.end)
        for b in intervals)]
    intervals.sort(key=lambda p: (-p.log_span, p.start, p.end))
    return BandwidthAnalysis(samples, tuple(transitions), tuple(intervals))


def scan_bandwidths(X, sigmas, *, ari_threshold=0.9, min_clusters=2,
                    max_clusters=None, min_cluster_size=1, **fit_options):
    """Fit QC independently at specified bandwidths and return scale diagnostics."""
    from .api import QuantumClustering, _matrix

    x = _matrix(X)
    widths = sorted(_sigma(s) for s in sigmas)
    if not widths or len(set(widths)) != len(widths):
        raise ValueError("expected nonempty unique bandwidths")
    samples = []
    for sigma in widths:
        model = QuantumClustering(sigma, **fit_options).fit(x)
        samples.append(BandwidthPartition(sigma, model.labels_, model.backend_))
    return analyze_bandwidths(samples, ari_threshold=ari_threshold, min_clusters=min_clusters,
                              max_clusters=max_clusters, min_cluster_size=min_cluster_size)
