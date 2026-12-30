"""Portable shift-and-stack and propagation of independent input variances."""

import numpy as np


def gaussian(sigma):
    if not np.isfinite(sigma) or not 0 <= sigma <= 16:
        raise ValueError("sigma must be between 0 and 16 pixels")
    radius = int(4 * sigma + 0.5)
    if radius == 0:
        return np.ones(1)
    g = np.exp(-0.5 * (np.arange(-radius, radius + 1) / sigma) ** 2)
    return g / g.sum()


def _axis(image, delta, g, squared=False):
    """Apply smoothing after translation along the last axis, with zero extension.

    A source pixel can reach the same output via both sides of an interpolation.
    Add the two coefficients BEFORE squaring for variance, including at edges.
    """
    n = image.shape[-1]
    base = int(np.floor(delta))
    frac = delta - base
    radius = len(g) // 2
    out = np.zeros(image.shape, dtype=np.float64)
    for i in range(len(g) + 1):
        k = i - radius
        step = base + k
        lo, hi = max(0, -step), min(n, n - step)
        if hi <= lo:
            continue
        # The two possible intermediate samples are j+k and j+k-1.
        mid = np.arange(lo, hi) + k
        coeff = np.zeros(hi - lo)
        if i < len(g):
            coeff += (1 - frac) * g[i] * ((mid >= 0) & (mid < n))
        if i:
            coeff += frac * g[i - 1] * ((mid > 0) & (mid <= n))
        if squared:
            coeff *= coeff
        out[..., lo:hi] += image[..., lo + step : hi + step] * coeff
    return out


def filtered(image, dx, dy, g, squared=False):
    return _axis(_axis(image, dx, g, squared).T, dy, g, squared).T


def cpu_stack(data, valid, weights, trials, g):
    """Return numerator, filtered weight and central fractional frame coverage."""
    n, h, w = data.shape
    num, gain, coverage = np.zeros((3, len(trials), h, w), dtype=np.float64)
    for j, offsets in enumerate(trials):
        for frame, ok, weight, (dx, dy) in zip(
            data, valid, weights, offsets, strict=True
        ):
            num[j] += weight * filtered(frame, dx, dy, g)
            gain[j] += weight * filtered(ok, dx, dy, g)
            coverage[j] += filtered(ok, dx, dy, [1.0])
    return num, gain, coverage / n


def noise_variance(variance, valid, weights, trials, g):
    """Compute Var(filtered weighted sum). Unit variance needs no input maps."""
    _n, h, w = valid.shape
    out = np.zeros((len(trials), h, w), dtype=np.float64)
    uniform = variance is None and valid.strides == (0, 0, 0)
    if uniform:
        row, col = np.ones(w), np.ones(h)
    for j, offsets in enumerate(trials):
        for i, (dx, dy) in enumerate(offsets):
            if uniform:
                term = np.outer(_axis(col, dy, g, True), _axis(row, dx, g, True))
            else:
                v = (
                    valid[i]
                    if variance is None
                    else np.where(valid[i], variance[i], 0.0)
                )
                term = filtered(v, dx, dy, g, True)
            out[j] += float(weights[i]) ** 2 * term
    return out
