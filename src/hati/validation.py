"""Fixed-position checks for moving-source catalogs."""

from typing import NamedTuple

import numpy as np

from .motion import _numbers, _times


class TrackChecks(NamedTuple):
    predicted: np.ndarray
    first: np.ndarray
    last: np.ndarray
    fixed: np.ndarray
    reversed: np.ndarray
    shuffled: np.ndarray


def _pairs(values, name):
    a = np.asarray(values)
    if (
        a.ndim != 2
        or a.shape[1] != 2
        or a.dtype.kind not in "iuf"
        or np.ma.is_masked(values)
        or not np.isfinite(a).all()
    ):
        raise ValueError(f"Expected finite {name} pairs")
    return a.astype(float, copy=False)


def check_tracks(
    cube, xy, paths, *, times=None, weights=None, shuffles=16, seed=0, min_coverage=0.4
):
    """Score supplied positions, never recentering on a control peak.

    xy is (candidates, 2) in pixels. paths is (candidates, frames, 2)
    relative to xy. Round positions and offsets separately, ties to even.
    Input frames must be background-subtracted. Supply
    positive per-frame inverse variances, or whiten the images to unit noise.
    Returns local nearest-pixel S/N for each control. Shuffled scores have
    shape (candidates, shuffles). These diagnostics do not correct for trials.
    """
    data = np.asanyarray(cube)
    if (
        data.ndim != 3
        or min(data.shape) < 1
        or len(data) < 4
        or data.dtype.kind not in "iuf"
    ):
        raise ValueError("Expected at least four real frames")
    n, h, w = data.shape
    t = _times(n, times)
    if np.unique(t).size != n:
        raise ValueError("Exposure times must be distinct")
    xy = _pairs(xy, "position")
    if (xy < 0).any() or (xy > [w - 1, h - 1]).any():
        raise ValueError("Reference positions lie outside the image")
    if np.shape(paths) != (len(xy), n, 2):
        raise ValueError("Supply one offset per frame and candidate")
    paths = _pairs(np.asanyarray(paths).reshape(-1, 2), "offset").reshape(len(xy), n, 2)
    if not 0 <= min_coverage <= 1 or not isinstance(shuffles, int) or shuffles < 0:
        raise ValueError("Use coverage in [0,1] and nonnegative integer shuffles")
    wt = np.ones(n) if weights is None else _numbers(weights, "weights")
    if wt.shape != (n,) or (wt <= 0).any():
        raise ValueError("Supply a positive inverse variance per frame")
    scale = wt[0] if np.all(wt == wt[0]) else 1.0
    if scale != 1.0:
        wt = np.ones(n)
    order = np.argsort(t)
    first, last = np.array_split(order, 2)

    def score(delta, idx):
        # Gather just the requested samples, even on a full detector.
        q = np.rint(xy[:, None, :]) + np.rint(delta[:, idx])
        inside = ((q >= 0) & (q < [w, h])).all(axis=-1)
        x, y = np.clip(q, 0, [w - 1, h - 1]).astype(np.intp).transpose(2, 0, 1)
        samples = np.ma.asarray(data[idx, y, x], dtype=float).filled(np.nan)
        keep = inside & np.isfinite(samples)
        mass = (wt[idx] * keep).sum(1)
        signal = (wt[idx] * np.where(keep, samples, 0)).sum(1)
        # Mirror the map's float32 support comparison in frame order.
        # Preserve higher precision for the diagnostic score itself.
        samples_in_order = np.argsort(idx)
        weights32 = wt[idx[samples_in_order]].astype("f4")
        support = np.cumsum(weights32 * keep[:, samples_in_order], axis=1)[:, -1]
        ok = support > np.float32(min_coverage) * weights32.sum()
        return np.divide(
            signal * np.sqrt(scale),
            np.sqrt(mass),
            out=np.full(len(xy), np.nan),
            where=ok,
        )

    rng = np.random.default_rng(seed)
    shuffled = np.empty((len(xy), shuffles))
    for i in range(shuffles):
        # Draw permutations in chronological order, as in verify_track.
        permutation = np.empty_like(order)
        permutation[order] = rng.permutation(order)
        shuffled[:, i] = score(paths[:, permutation], order)
    return TrackChecks(
        score(paths, order),
        score(paths, first),
        score(paths, last),
        score(np.zeros_like(paths), order),
        score(-paths, order),
        shuffled,
    )


def match_injections(
    planted,
    found,
    *,
    radius,
    planted_velocity=None,
    found_velocity=None,
    velocity_radius=None,
    baseline=None,
):
    """Match planted to detected (x,y) pairs, returning detection indices or -1.

    Optionally veto detections within radius of any unmodified-image peak.
    Optional velocity tolerances use the same units as the supplied rates.
    Match nearest pairs first, then injection and detection order for ties.
    Crowded matches are greedy. Use sparse injections for completeness tests.
    """
    planted = _pairs(planted, "planted")
    found = _pairs(found, "found")
    if not np.isfinite(radius) or radius < 0:
        raise ValueError("Use a nonnegative pixel radius")
    rates = any(
        v is not None for v in (planted_velocity, found_velocity, velocity_radius)
    )
    if rates:
        pv = _pairs(planted_velocity, "planted velocity")
        fv = _pairs(found_velocity, "found velocity")
        if (
            pv.shape != planted.shape
            or fv.shape != found.shape
            or velocity_radius is None
            or not np.isfinite(velocity_radius)
            or velocity_radius < 0
        ):
            raise ValueError(
                "Provide both sets of velocities and a nonnegative velocity radius"
            )
    if baseline is not None:
        baseline = _pairs(baseline, "baseline")
    matches = np.full(len(planted), -1, dtype=np.intp)
    available = np.ones(len(found), bool)
    pairs = []
    for i, point in enumerate(planted):
        dist = np.hypot(*(found - point).T)
        eligible = dist <= radius
        if rates:
            eligible &= np.hypot(*(fv - pv[i]).T) <= velocity_radius
        pairs.extend((dist[j], i, j) for j in np.flatnonzero(eligible))
    for _, i, j in sorted(pairs):
        if matches[i] != -1 or not available[j]:
            continue
        available[j] = False
        if baseline is None or not (np.hypot(*(baseline - found[j]).T) <= radius).any():
            matches[i] = j
    return matches
