"""Plant a point source in a registered cube to test recovery."""

from math import ceil, erf, floor, hypot, sqrt

import numpy as np

from .motion import _numbers


def _profile(center, sigma, size):
    # Integrate the normalized Gaussian over pixel boundaries. Do not
    # renormalize at the detector edge or redistribute light from bad pixels.
    lo = max(0, floor(center - 7 * sigma))
    hi = min(size, ceil(center + 7 * sigma) + 1)
    if hi <= lo:
        return slice(0, 0), np.empty(0)
    scale = sqrt(2) * sigma
    cdf = np.fromiter(
        (erf((i - 0.5 - center) / scale) for i in range(lo, hi + 1)), float
    )
    return slice(lo, hi), np.diff(cdf) * 0.5


def inject_source(cube, offsets, flux, *, sigma, xy=None, trail=None):
    """Return a copy with one Gaussian source added along a known path.

    The source is at xy + offsets[i] in frame i. The default xy is the
    central pixel (width // 2, height // 2). Offsets and optional full
    exposure trail vectors are (dx, dy) in pixels. Pass a scalar or a value
    per frame for total flux and Gaussian sigma in pixels. A single trail
    vector applies to all frames. No random noise is added.
    """
    data = np.asanyarray(cube)
    if data.ndim != 3 or min(data.shape) < 1 or data.dtype.kind not in "iuf":
        raise ValueError("Expected a nonempty real frame cube")
    n, h, w = data.shape
    delta = _numbers(offsets, "offsets")
    center = _numbers((w // 2, h // 2) if xy is None else xy, "xy")
    if delta.shape != (n, 2) or center.shape != (2,):
        raise ValueError("Expected one xy pair and one offset pair per frame")
    counts = np.broadcast_to(_numbers(flux, "flux"), (n,))
    widths = np.broadcast_to(_numbers(sigma, "sigma"), (n,))
    if np.any(counts < 0) or np.any(widths <= 0):
        raise ValueError("Flux must be nonnegative and sigma must be positive")
    trails = _numbers((0, 0) if trail is None else trail, "trail")
    if trails.shape not in ((2,), (n, 2)):
        raise ValueError("Expected one trail vector or one per frame")
    trails = np.broadcast_to(trails, (n, 2))
    out = data.astype(np.result_type(data.dtype, np.float32), copy=True)
    for frame, (x, y), (dx, dy), total, width in zip(
        out, delta + center, trails, counts, widths, strict=True
    ):
        # Midpoint quadrature along a constant-speed exposure. Resolve the
        # narrower of the PSF and a pixel with at least four samples.
        steps = max(1, ceil(4 * hypot(dx, dy) / min(1, width)))
        if steps > 4096:
            raise ValueError("Trail requires more than 4096 substeps per frame")
        for j in range(steps):
            t = (j + 0.5) / steps - 0.5
            cols, px = _profile(x + t * dx, width, w)
            rows, py = _profile(y + t * dy, width, h)
            frame[rows, cols] += (total / steps) * np.outer(py, px)
    return out
