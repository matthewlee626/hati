"""Reject outliers after motion alignment."""

from typing import NamedTuple

import numpy as np

from . import _backend
from .motion import _numbers


class RobustStack(NamedTuple):
    mean: np.ndarray
    used: np.ndarray
    rejected: np.ndarray


def robust_stack(
    cube,
    offsets,
    *,
    method="sigma_clip",
    sigma=3.0,
    iterations=3,
    weights=None,
    min_count=1,
    backend="auto",
):
    """Nearest-pixel stack with outlier rejection and optional custom weights.

    Offsets are (dx,dy) per frame, rounded to nearest with ties to even.
    Weights are per frame or broadcastable pixel maps in the input coordinates.
    Nonfinite data, masked samples and zero weights never count as rejections.
    Clip around the unweighted mean using population standard deviation,
    or remove one brightest sample per pixel (first on ties). Apply weights
    after rejection. Below min_count, return NaN and preserve both counts.
    """
    data = np.asanyarray(cube)
    if data.ndim != 3 or not data.size or data.dtype.kind not in "iuf":
        raise ValueError("Expected a real frame cube")
    n, h, w = data.shape
    if method not in ("sigma_clip", "drop_max"):
        raise ValueError("Choose sigma_clip or drop_max")
    if (
        not isinstance(iterations, int)
        or not 1 <= iterations <= 100
        or not np.isfinite(sigma)
        or sigma <= 0
    ):
        raise ValueError("Use a positive sigma and 1 to 100 iterations")
    if not isinstance(min_count, int) or min_count < 1:
        raise ValueError("min_count must be a positive integer")
    p = _numbers(offsets, "offsets")
    if p.shape != (n, 2):
        raise ValueError("Expected one (dx, dy) offset per frame")
    path = np.clip(np.rint(p), [-w, -h], [w, h]).astype("i4")
    wt = np.asanyarray(1 if weights is None else weights)
    if wt.dtype.kind not in "iuf" or np.ma.is_masked(wt):
        raise ValueError("Use real weights, with zero for excluded pixels")
    if wt.ndim == 1:
        if wt.shape != (n,):
            raise ValueError("Need one weight per frame")
        wt = wt[:, None, None]
    wt = np.asarray(wt, dtype="f4")
    if not np.isfinite(wt).all() or wt.min() < 0:
        raise ValueError("Weights must be finite and nonnegative")
    # Only relative weights affect a mean. Avoid overflowing sum(w * x)
    # when the user supplies large but finite inverse variances.
    if wt.max() > 1:
        scaled = wt / wt.max()
        if np.any((wt > 0) & (scaled < np.finfo("f4").tiny)):
            raise ValueError("Weight range exceeds float32 precision")
        wt = scaled
    a = np.asarray(data, dtype="f4")
    valid = np.isfinite(a) & ~np.ma.getmaskarray(data)
    weight = np.where(valid, np.broadcast_to(wt, a.shape), np.float32(0))
    if not valid.all():
        a = np.where(valid, a, np.float32(0))
    count = 0 if method == "drop_max" else iterations
    compute = _metal if _backend(backend) else _cpu
    mean, used, rejected = compute(a, weight, path, count, np.float32(sigma))
    mean[used < min_count] = np.nan
    return RobustStack(mean, used, rejected)


def _cpu(a, weight, path, iterations, sigma):
    n, h, w = a.shape
    result = np.empty((h, w), "f4")
    used = np.empty((h, w), "i4")
    rejected = np.empty_like(used)
    rows = max(1, 2**20 // (w * n))
    for start in range(0, h, rows):
        end = min(h, start + rows)
        x = np.zeros((n, end - start, w), "f4")
        wt = np.zeros_like(x)
        for j, (dx, dy) in enumerate(path):
            lo, hi = max(0, -dx), min(w, w - dx)
            top, bottom = max(start, -dy), min(end, h - dy)
            if bottom <= top or hi <= lo:
                continue
            dst = np.s_[j, top - start : bottom - start, lo:hi]
            src = np.s_[j, top + dy : bottom + dy, lo + dx : hi + dx]
            x[dst] = a[src]
            wt[dst] = weight[src]
        keep = wt > 0
        initial = keep.sum(0)
        if not iterations:
            highest = np.where(keep, x, -np.inf).argmax(axis=0)
            np.put_along_axis(keep, highest[None], False, axis=0)
        for _ in range(iterations):
            denom = np.maximum(keep.sum(0), 1)
            center = x.sum(0, where=keep, dtype=float) / denom
            dist = abs(x - center)
            spread = np.sqrt(np.square(dist).sum(0, where=keep) / denom)
            bad = keep & (dist > sigma * spread)
            if not bad.any():
                break
            keep[bad] = False
        wt[~keep] = 0
        total = wt.sum(0, dtype=float)
        total[total == 0] = 1
        np.divide(
            np.multiply(wt, x, dtype=float).sum(0),
            total,
            out=result[start:end],
        )
        used[start:end] = keep.sum(0)
        rejected[start:end] = initial - used[start:end]
    return result, used, rejected


def _metal(a, weight, path, iterations, sigma):
    import Metal
    import objc

    from ._gpu import _pipeline, _runtime, view

    device, queue, _ = _runtime()
    n, h, w = a.shape
    if a.size >= 2**32 or max(h, w) >= 2**30 or n > 4096:
        raise ValueError("Metal limits exceeded. Use a smaller stack.")

    def alloc(size):
        if size > device.maxBufferLength():
            raise MemoryError("Use a smaller cutout")
        buf = device.newBufferWithLength_options_(
            size, Metal.MTLResourceStorageModeShared
        )
        if buf is None:
            raise MemoryError("Metal allocation failed")
        return buf

    def upload(x):
        buf = alloc(x.nbytes)
        view(buf, x.dtype).reshape(x.shape)[:] = x
        return buf

    with objc.autorelease_pool():
        output = [alloc(h * w * 4) for _ in range(3)]
        args = [
            upload(x)
            for x in [
                a,
                weight,
                path,
                np.array([w, h, n, iterations], "u4"),
                np.array([sigma], "f4"),
            ]
        ]
        cmd = queue.commandBuffer()
        enc = cmd.computeCommandEncoder()
        enc.setComputePipelineState_(_pipeline("robust_stack"))
        for i, buf in enumerate(args + output):
            enc.setBuffer_offset_atIndex_(buf, 0, i)
        enc.dispatchThreads_threadsPerThreadgroup_((w, h, 1), (32, 8, 1))
        enc.endEncoding()
        cmd.commit()
        cmd.waitUntilCompleted()
        if cmd.error():
            raise RuntimeError(str(cmd.error()))
        return [
            view(buf, dtype).reshape(h, w).copy()
            for buf, dtype in zip(output, ("f4", "i4", "i4"), strict=True)
        ]
