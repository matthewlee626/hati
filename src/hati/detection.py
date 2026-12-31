"""Extract local maxima from a two-dimensional score or motion map."""

import numpy as np


def _maxima(image, valid, threshold, radius):
    y, x = np.nonzero(valid & (image >= threshold))
    if radius == 0 or not len(x):
        return y, x
    # Sparse candidates are common in large images and need no extra plane.
    if len(x) * (2 * radius + 1) ** 2 < image.size // 4 or len(x) < 128:
        use = []
        for j, i in zip(y, x, strict=True):
            box = np.s_[
                max(0, j - radius) : j + radius + 1, max(0, i - radius) : i + radius + 1
            ]
            use.append(
                image[j, i] == np.max(image[box], where=valid[box], initial=-np.inf)
            )
        return y[use], x[use]
    work = np.where(valid, image, -np.inf)
    try:
        from scipy.ndimage import maximum_filter
    except ImportError:
        # Separable square maximum, without allocating a window cube.
        for axis in range(2):
            src = work.swapaxes(0, axis)
            dst = src.copy()
            for k in range(1, min(radius + 1, len(src))):
                np.maximum(dst[k:], src[:-k], out=dst[k:])
                np.maximum(dst[:-k], src[k:], out=dst[:-k])
            work = dst.swapaxes(0, axis)
    else:
        work = maximum_filter(work, size=2 * radius + 1, mode="constant", cval=-np.inf)
    keep = work[y, x] == image[y, x]
    return y[keep], x[keep]


def find_candidates(
    scores, *, threshold, radius=3, border=0, center=None, search_radius=None
):
    """List every local maximum above or equal to a threshold, including ties.

    Pass a 2D score array or a MotionMap. radius is the half-width of a
    square, so 3 uses a 7x7 neighborhood. An optional circular search uses
    (x, y) and radius in pixels. Apply both exclusions BEFORE comparing
    neighbors. Output is sorted by descending score, then y, then x.
    """
    field = hasattr(scores, "velocities") and hasattr(scores, "snr")
    image = np.asanyarray(scores.snr if field else scores)
    if image.ndim != 2 or image.dtype.kind not in "iuf" or not image.size:
        raise ValueError("Expected a nonempty real 2D score map")
    if any(not isinstance(k, (int, np.integer)) or k < 0 for k in (radius, border)):
        raise ValueError("Use nonnegative integer radius and border")
    if not np.isscalar(threshold) or not np.isfinite(threshold):
        raise ValueError("Use a finite score threshold")
    h, w = image.shape
    radius = min(int(radius), max(h, w))
    valid = ~np.ma.getmaskarray(image) & np.isfinite(np.asarray(image))
    image = np.asarray(image, dtype=np.result_type(image.dtype, np.float32))
    if border:
        valid[:border] = valid[-border:] = False
        valid[:, :border] = valid[:, -border:] = False
    if (center is None) != (search_radius is None):
        raise ValueError("Provide both center and search_radius")
    if center is not None:
        center = np.asarray(center, dtype=float)
        if (
            center.shape != (2,)
            or not np.isfinite(center).all()
            or not np.isscalar(search_radius)
            or not np.isfinite(search_radius)
            or search_radius < 0
        ):
            raise ValueError("Use finite (x,y) and a nonnegative search radius")
        y, x = np.ogrid[:h, :w]
        valid &= (x - center[0]) ** 2 + (y - center[1]) ** 2 <= search_radius**2
    dtype = [("x", "i8"), ("y", "i8"), ("snr", "f8")]
    if field:
        valid &= scores.index >= 0
        dtype += [
            ("index", "i4"),
            ("vx", "f8"),
            ("vy", "f8"),
            ("flux", "f8"),
            ("coverage", "f8"),
        ]
    y, x = _maxima(image, valid, threshold, radius)
    order = np.argsort(-image[y, x], kind="stable")
    y, x = y[order], x[order]
    result = np.empty(len(y), dtype=dtype)
    result["x"], result["y"], result["snr"] = x, y, image[y, x]
    if field:
        for key in ("index", "flux", "coverage"):
            result[key] = getattr(scores, key)[y, x]
        if scores.velocities is None:
            result["vx"] = result["vy"] = np.nan
        else:
            result["vx"], result["vy"] = scores.velocities[result["index"]].T
    return result
