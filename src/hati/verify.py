"""Fixed-position controls for a predicted moving source."""

import numpy as np


def _contrast(image):
    """Center excess in scaled background MAD units, not a false-alarm probability."""
    y, x = np.array(image.shape) // 2
    yy, xx = np.ogrid[: image.shape[0], : image.shape[1]]
    radius = np.hypot(yy - y, xx - x)
    sky = image[(radius >= 5) & (radius <= 14) & np.isfinite(image)]
    if len(sky) < 50 or not np.isfinite(image[y, x]):
        return None
    background = np.median(sky)
    scale = 1.4826 * np.median(np.abs(sky - background))
    if not np.isfinite(scale) or scale <= 0:
        return None
    return (float(image[y, x]) - float(background)) / float(scale)


def verify_track(
    cube,
    offsets,
    times,
    *,
    origin=None,
    weights=None,
    backend="auto",
    sigma=1.05,
    min_coverage=0.65,
    tile_size=None,
    shuffles=0,
    seed=0,
):
    """Measure a preselected center pixel on one visit and both chronological halves.

    Offsets are (dx, dy) in pixels, times are distinct numeric midpoints in
    any consistent unit. Optional positive weights stay with their frames. The fixed path is the position at mid-visit, obtained
    by interpolation unless an explicit origin is given. The reversed path
    reflects the offsets about that position. Optional time shuffles reuse
    the full stack. No optimization or significance calibration is performed.
    """
    from . import MetalStack

    cube = np.asanyarray(cube)
    if (
        cube.ndim != 3
        or min(cube.shape[1:]) < 29
        or any(k % 2 == 0 for k in cube.shape[1:])
    ):
        raise ValueError("Use odd cutout dimensions of at least 29 pixels")
    if np.ma.is_masked(offsets) or np.ma.is_masked(times):
        raise ValueError("Times and offsets must be unmasked")
    offsets = np.asarray(offsets, dtype=float)
    times = np.asarray(times, dtype=float)
    n = len(cube)
    if weights is not None:
        weights = np.asanyarray(weights)
        if weights.shape != (n,):
            raise ValueError("Expected one weight per frame")
    if n < 4 or times.shape != (n,) or np.shape(offsets) != (n, 2):
        raise ValueError("Need at least four frames, each with a time and offset")
    if not np.isfinite(times).all() or np.unique(times).size != n:
        raise ValueError("Exposure midpoints must be finite and distinct")
    if not np.isfinite(offsets).all() or np.any(
        np.abs(offsets) > np.array(cube.shape[:0:-1]) // 2
    ):
        raise ValueError(
            "Track leaves the cutout. Increase the size or adjust the center."
        )
    if (
        not isinstance(shuffles, int)
        or shuffles < 0
        or not isinstance(seed, int)
        or seed < 0
    ):
        raise ValueError("Expected nonnegative integer shuffles and seed")
    order = np.argsort(times, kind="stable")
    if origin is None:
        mid = times.min() / 2 + times.max() / 2
        origin = [np.interp(mid, times[order], axis[order]) for axis in offsets.T]
    origin = np.asarray(origin, dtype=float)
    if origin.shape != (2,) or not np.isfinite(origin).all():
        raise ValueError("Expected a finite reference offset")
    halves = np.array_split(order, 2)
    scores = {}
    paths = {
        "predicted": offsets,
        "fixed": np.broadcast_to(origin, offsets.shape),
        "reversed": 2 * origin - offsets,
    }
    for name, indices in zip(("first", "last", "all"), [*halves, order], strict=True):
        engine = MetalStack(
            cube[indices],
            weights=None if weights is None else weights[indices],
            backend=backend,
            batch=1,
            sigma=sigma,
            min_coverage=min_coverage,
            tile_size=tile_size,
        )
        scores[name] = {
            k: _contrast(engine.coadd(p[indices])) for k, p in paths.items()
        }
    rng = np.random.default_rng(seed)
    shuffled = [
        _contrast(engine.coadd(offsets[rng.permutation(order)]))
        for _ in range(shuffles)
    ]
    return {
        "schema": "hati.track.v1",
        "backend": engine.backend,
        "frames": n,
        "split_sizes": [len(part) for part in halves],
        "origin_px": origin.tolist(),
        "min_coverage": float(min_coverage),
        "shuffle_seed": seed,
        "shuffled_contrast_mad": shuffled,
        "sigma_px": float(sigma),
        "center_contrast_mad": scores,
        "note": "Fixed-pixel diagnostics only. Null means insufficient support or background scatter.",
    }
