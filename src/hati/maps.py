"""Field-wide searches on registered images or matched-filter planes."""

from dataclasses import dataclass

import numpy as np

from . import _backend
from .motion import _numbers, _times, linear_offsets


@dataclass(frozen=True)
class MotionMap:
    """At each pixel, retain the strongest supported trial. Missing index is -1."""

    snr: np.ndarray
    index: np.ndarray
    flux: np.ndarray
    coverage: np.ndarray
    velocities: np.ndarray | None

    @property
    def velocity(self):
        """Materialize (height, width, 2) rates only when requested."""
        if self.velocities is None:
            raise ValueError("Supply velocity labels for explicit paths")
        result = self.velocities[self.index]
        result[self.index < 0] = np.nan
        return result


def velocity_map(
    cube,
    velocities,
    *,
    times=None,
    reference_time=None,
    weights=None,
    min_coverage=0.4,
    backend="auto",
):
    """Scan pixel rates in background-subtracted frames with inverse-variance weights.

    Missing or masked samples contribute zero. Default variance is one.
    Offsets round to the nearest pixel (ties to even). S/N is a local score.
    """
    data = np.ma.asarray(cube)
    if data.ndim != 3 or min(data.shape) < 1 or data.dtype.kind not in "iuf":
        raise ValueError("Expected a real (frames, height, width) cube")
    n = len(data)
    t = _times(n, times)
    if t.max() == t.min():
        raise ValueError("Need at least two distinct times")
    v = _numbers(velocities, "velocities")
    if v.ndim != 2 or v.shape[1] != 2:
        raise ValueError("Expected (trials, 2) velocities")
    paths = linear_offsets(t, v, reference_time=reference_time)
    w = np.ones(n) if weights is None else _numbers(weights, "weights")
    if w.shape != (n,) or np.any(w <= 0):
        raise ValueError("Expected one positive inverse variance per frame")
    # Uniform inverse variance cancels from flux and coverage. Count valid
    # frames exactly and restore the noise units on the final score.
    scale = w[0] if np.all(w == w[0]) else 1.0
    if scale != 1.0:
        w = np.ones(n)
    valid = ~np.ma.getmaskarray(data) & np.isfinite(data.data)
    weight = np.where(valid, w.astype("f4")[:, None, None], 0.0)
    signal = np.multiply(data.data, weight, where=valid, out=np.zeros_like(weight))
    result = search_map(
        signal,
        weight,
        paths,
        full_weight=w.astype("f4").sum(),
        velocities=v,
        min_coverage=min_coverage,
        backend=backend,
    )
    if scale != 1.0:
        np.multiply(result.snr, np.sqrt(scale), out=result.snr)
    return result


def search_map(
    numerator,
    weight,
    offsets,
    *,
    full_weight,
    velocities=None,
    min_coverage=0.4,
    backend="auto",
):
    """Search matched-filter numerator and weight planes, including curved tracks.

    Input shape is (frames, height, width). Encode gaps as zero in BOTH planes.
    Trial offsets are (trials, frames, 2), sampled at output + round(dx, dy).
    Coverage must strictly exceed min_coverage times the nominal full weight.
    For equal scores the first trial wins. Invalid pixels have zero flux and
    coverage, index -1 and score -inf. Optional velocities label the paths.
    """
    a, b = np.asanyarray(numerator), np.asanyarray(weight)
    if a.ndim != 3 or min(a.shape) < 1 or b.shape != a.shape:
        raise ValueError("Expected matching nonempty frame cubes")
    if any(np.ma.is_masked(x) or x.dtype.kind not in "iuf" for x in (a, b)):
        raise ValueError("Expected real arrays. Zero both planes at masked pixels.")
    a, b = np.asarray(a, dtype="f4"), np.asarray(b, dtype="f4")
    if not np.isfinite(a).all() or not np.isfinite(b).all() or b.min() < 0:
        raise ValueError("Use finite planes and nonnegative weights")
    if b.min() == 0 and np.any((b == 0) & (a != 0)):
        raise ValueError("Zero the numerator wherever weight is zero")
    full = np.float32(full_weight)
    if not np.isfinite(full) or full <= 0 or not 0 <= min_coverage <= 1:
        raise ValueError("Expected positive full_weight and coverage in [0, 1]")
    n, h, w = a.shape
    p = _numbers(offsets, "offsets")
    if p.ndim != 3 or p.shape[1:] != (n, 2):
        raise ValueError("Expected (trials, frames, 2) offsets")
    if velocities is not None:
        velocities = _numbers(velocities, "velocities").copy()
        if velocities.shape != (len(p), 2):
            raise ValueError("Expected one velocity pair per trial")
    paths = np.clip(np.rint(p), [-w, -h], [w, h]).astype("i4")
    limit = full * np.float32(min_coverage)
    if _backend(backend):
        from ._map_gpu import winners
    else:
        winners = _cpu
    return MotionMap(*winners(a, b, paths, full, limit), velocities)


def _cpu(a, b, paths, full, limit):
    _, h, w = a.shape
    best = np.full((h, w), -np.inf, "f4")
    index = np.full((h, w), -1, "i4")
    flux, cov, total, mass, score = np.zeros((5, h, w), "f4")
    for k, path in enumerate(paths):
        total.fill(0)
        mass.fill(0)
        for frame, weights, (x, y) in zip(a, b, path, strict=True):
            left, right = max(0, -x), min(w, w - x)
            top, bottom = max(0, -y), min(h, h - y)
            dst = np.s_[top:bottom, left:right]
            src = np.s_[top + y : bottom + y, left + x : right + x]
            total[dst] += frame[src]
            mass[dst] += weights[src]
        ok = mass > limit
        np.sqrt(mass, out=score)
        np.divide(total, score, where=ok, out=score)
        keep = ok & (score > best)
        np.copyto(best, score, where=keep)
        np.copyto(index, k, where=keep)
        np.divide(total, mass, out=flux, where=keep)
        np.divide(mass, full, out=cov, where=keep)
    return best, index, flux, cov
