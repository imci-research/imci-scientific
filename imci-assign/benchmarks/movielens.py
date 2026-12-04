"""MovieLens 25M user embeddings in a fixed historical item basis."""

import hashlib
from pathlib import Path
from zipfile import ZipFile

import numpy as np


def fixture(archive, n, k, dim, seed):
    import pandas as pd
    import scipy
    from scipy.sparse import csr_matrix
    import sklearn
    from sklearn.cluster import MiniBatchKMeans
    from sklearn.decomposition import TruncatedSVD
    from sklearn.preprocessing import normalize

    archive = Path(archive)
    with archive.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest() if hasattr(
            hashlib, "file_digest"
        ) else _sha256(f)
    # MovieLens 25M uses consecutive user IDs from 1 to 162541.
    if not 1 <= n <= 162541:
        raise ValueError("MovieLens sample size must be in [1, 162541]")
    rng = np.random.default_rng(seed)
    users = np.sort(rng.choice(np.arange(1, 162542), size=n, replace=False))
    with ZipFile(archive) as z, z.open("ml-25m/ratings.csv") as f:
        parts = []
        for frame in pd.read_csv(f, chunksize=500000, dtype={
            "userId": "int32", "movieId": "int32",
            "rating": "float32", "timestamp": "int64",
        }):
            parts.append(frame[frame.userId.isin(users)])
    ratings = pd.concat(parts, ignore_index=True)
    del parts
    ratings.sort_values(["userId", "timestamp", "movieId"], inplace=True)
    row = np.searchsorted(users, ratings.userId.to_numpy())
    _, col = np.unique(ratings.movieId.to_numpy(), return_inverse=True)
    values = ratings.rating.to_numpy()
    counts = np.bincount(row, minlength=n)
    if np.any(counts < 20):
        raise ValueError("unexpected MovieLens user coverage")
    start = np.r_[0, np.cumsum(counts[:-1])]
    historical = np.arange(len(row))-start[row] < (4*counts[row]//5)
    shape = (n, int(col.max())+1)
    prior = csr_matrix((values[historical], (row[historical], col[historical])), shape=shape)
    updated = csr_matrix((values, (row, col)), shape=shape)
    del ratings, row, col, values
    prior = normalize(prior, norm="l2", copy=False)
    updated = normalize(updated, norm="l2", copy=False)
    # Fit once on historical observations. Both snapshots use the same
    # item basis, avoiding rotations between independently fitted SVDs.
    svd = TruncatedSVD(n_components=dim, n_iter=7, random_state=seed)
    x0 = normalize(svd.fit_transform(prior), norm="l2")
    x1 = normalize(svd.transform(updated), norm="l2")
    del prior, updated
    model = MiniBatchKMeans(n_clusters=k, random_state=seed, n_init=3,
                           batch_size=4096, max_iter=100)
    old = model.fit_predict(x0).astype(np.int64)
    cap = np.bincount(old, minlength=k)
    centers = np.asarray(model.cluster_centers_, dtype=np.float64).copy()
    x = x1.astype(np.float64)
    sums = np.zeros_like(centers)
    np.add.at(sums, old, x)
    nonempty = cap > 0
    centers[nonempty] = sums[nonempty]/cap[nonempty, None]
    meta = dict(
        source="GroupLens MovieLens 25M (2019-11-21)",
        source_url="https://grouplens.org/datasets/movielens/25m/",
        sha256=digest, sampled_users=n, ratings=int(counts.sum()),
        historical_ratings=int(historical.sum()),
        updated_ratings=int(counts.sum()),
        rated_movies=shape[1], nonempty_centers=int(nonempty.sum()),
        snapshot_split="first 80 percent of each user's ratings by timestamp; ties by movie ID",
        embedding="L2-normalized rating rows projected onto historical truncated SVD basis, L2-normalized again",
        migration_weights="unit", pandas=pd.__version__, scipy=scipy.__version__,
        sklearn=sklearn.__version__,
    )
    return (x, centers, old, np.ones(n, dtype=np.int64)), meta


def _sha256(f):
    digest = hashlib.sha256()
    for part in iter(lambda: f.read(1024*1024), b""):
        digest.update(part)
    return digest.hexdigest()


def nearest_reference(x, centers, old, weights):
    """Chunked nearest-center reference, without occupancy or budget constraints."""
    cap = np.bincount(old, minlength=len(centers))
    occupancy = np.zeros_like(cap)
    objective = 0.0
    migration = 0
    for start in range(0, len(x), 4096):
        end = min(start+4096, len(x))
        chunk = x[start:end]
        distances = (chunk*chunk).sum(axis=1)[:, None] + (
            centers*centers
        ).sum(axis=1)[None, :] - 2*chunk@centers.T
        labels = np.argmin(distances, axis=1)
        delta = chunk-centers[labels]
        objective += float((delta*delta).sum())
        migration += int(weights[start:end][labels != old[start:end]].sum())
        occupancy += np.bincount(labels, minlength=len(centers))
    return dict(unconstrained_objective=objective,
                unconstrained_migration=migration,
                unconstrained_occupancy_l1=int(np.abs(occupancy-cap).sum()))
