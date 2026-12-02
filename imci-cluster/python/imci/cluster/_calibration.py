"""Local, explicitly generated timing profiles for backend selection."""
from functools import lru_cache
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import tempfile
import warnings

import numpy as np

_SCHEMA = 1
_BACKENDS = ("rust", "fused", "matrix")


def profile_directory():
    override = os.environ.get("IMCI_CLUSTER_CALIBRATION_DIR")
    if override:
        return Path(override).expanduser()
    if os.name == "nt":
        base = Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData" / "Local"))
    else:
        base = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
    return base / "imci" / "cluster" / "calibration"


@lru_cache(maxsize=1)
def implementation_id():
    from . import _native
    h = hashlib.sha256()
    for path in (Path(_native.__file__), *(Path(__file__).with_name(name) for name in
                 ("api.py", "_cuda.py", "_qc.cu", "_calibration.py", "calibrate.py"))):
        with path.open("rb") as f:
            for block in iter(lambda: f.read(1024 * 1024), b""):
                h.update(block)
    return h.hexdigest()


def cpu_identity():
    model = os.environ.get("PROCESSOR_IDENTIFIER") or platform.processor() or platform.machine()
    try:
        with open("/proc/cpuinfo", encoding="utf-8") as f:
            for line in f:
                if line.startswith("model name"):
                    model = line.split(":", 1)[1].strip()
                    break
    except (OSError, ValueError):
        pass
    return model


def fingerprint(cp, workers, batch_size):
    rt = cp.cuda.runtime
    dev = int(rt.getDevice())
    props = rt.getDeviceProperties(dev)
    def val(key):
        x = props.get(key)
        return x.hex() if isinstance(x, bytes) and key == "uuid" else (
            x.decode(errors="replace") if isinstance(x, bytes) else str(x))
    try:
        affinity = len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        affinity = os.cpu_count()
    return {"schema": _SCHEMA, "implementation": implementation_id(),
            "system": platform.system(), "machine": platform.machine(),
            "release": platform.release(), "cpu": cpu_identity(), "cpu_count": affinity,
            "workers": workers, "batch_size": batch_size,
            "rayon_threads": os.environ.get("RAYON_NUM_THREADS") if workers == 0 else None,
            "python": platform.python_version(), "numpy": np.__version__, "cupy": cp.__version__,
            "driver": int(rt.driverGetVersion()), "runtime": int(rt.runtimeGetVersion()),
            "device": dev, "gpu": {k: val(k) for k in ("name", "uuid", "major", "minor",
                 "totalGlobalMem", "pciBusID", "pciDeviceID")}}


def profile_path(identity):
    key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    return profile_directory() / (key + ".json")


def save_profile(identity, rows):
    path = profile_path(identity)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Readers must never see a partially written profile.
    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump({"identity": identity, "rows": rows}, f, indent=2, allow_nan=False)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)
    return path


def load_profile(cp, workers, batch_size):
    try:
        identity = fingerprint(cp, workers, batch_size)
        path = profile_path(identity)
        if path.stat().st_size > 4 * 1024 * 1024:
            return None
        data = json.loads(path.read_text(encoding="utf-8"))
        if data["identity"] != identity or not isinstance(data["rows"], list):
            return None
        rows = data["rows"]
        if not rows or len(rows) > 1024:
            return None
        seen = set()
        for row in rows:
            n, d = row["n"], row["d"]
            if type(n) is not int or type(d) is not int or min(n, d) < 1 or (n, d) in seen:
                return None
            seen.add((n, d))
            for backend, timing in row["timings"].items():
                if backend not in _BACKENDS or not math.isfinite(timing["seconds"]) or timing["seconds"] <= 0:
                    return None
                if backend != "rust" and (type(timing["batch"]) is not int or not 1 <= timing["batch"] <= n):
                    return None
            if "rust" not in row["timings"]:
                return None
        return rows
    except (OSError, ValueError, TypeError, KeyError, AttributeError, RuntimeError, OverflowError):
        return None


def notify(workers, batch_size):
    warnings.warn("No matching IMCI Cluster calibration. Run "
                  f"python -m imci.cluster.calibrate --workers {workers} --batch-size {batch_size} "
                  "for hardware-specific backend selection. Uncalibrated auto uses CPU; "
                  "explicit CUDA requests use CUDA. Explicit backend overrides do not need calibration.", RuntimeWarning, stacklevel=3)


def estimate(rows, n, d, batches, requested, allowed):
    """Interpolate log relative times on the measured rectangular grid.

    Outside the grid use the nearest boundary, not a purported extrapolation
    of the absolute fit time. Reject unmeasured/failed GPU grid corners.
    """
    ns = sorted({r["n"] for r in rows})
    ds = sorted({r["d"] for r in rows})
    def axis(grid, x):
        if x <= grid[0]: return [(grid[0], 1.)]
        if x >= grid[-1]: return [(grid[-1], 1.)]
        j = next(i for i, v in enumerate(grid) if v >= x)
        if grid[j] == x: return [(x, 1.)]
        a, b = grid[j-1], grid[j]
        w = math.log(x/a)/math.log(b/a)
        return [(a, 1-w), (b, w)]
    corners = {(r["n"], r["d"]): r["timings"] for r in rows}
    weighted = [(corners.get((a,b), {}), a, wa*wb) for a,wa in axis(ns,n) for b,wb in axis(ds,d)]
    scores = {}
    for backend in allowed:
        if backend == "rust":
            scores[backend] = 0.
            continue
        if backend not in batches or not all(backend in t and "rust" in t for t,_,_ in weighted):
            continue
        log_ratio = 0.
        for t, sample_n, w in weighted:
            # Penalize tighter live memory limits relative to the measured
            # fraction of a requested batch. This is a conservative proxy.
            observed = t[backend]["batch"] / min(requested, sample_n)
            current = batches[backend] / min(requested, n)
            penalty = max(1., observed/current)
            log_ratio += w * (math.log(t[backend]["seconds"]) - math.log(t["rust"]["seconds"]) + math.log(penalty))
        scores[backend] = log_ratio
    outside = n < ns[0] or n > ns[-1] or d < ds[0] or d > ds[-1]
    return scores, outside
