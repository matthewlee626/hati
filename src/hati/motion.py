"""Convenience functions for paths in array coordinates, independent of telescope."""

from __future__ import annotations

from math import prod
from typing import TYPE_CHECKING, NamedTuple

import numpy as np

if TYPE_CHECKING:
    from . import Peaks


def _numbers(value, name):
    a = np.asanyarray(value)
    if (
        np.ma.is_masked(a)
        or a.dtype.kind not in "iuf"
        or not np.isfinite(a).all()
        or not a.size
    ):
        raise ValueError(f"{name} must contain finite, unmasked numbers")
    return np.asarray(a, dtype=float)


def velocity_grid(vx, vy):
    """All pairs of x and y rates. The x rate varies fastest."""
    x, y = _numbers(vx, "vx"), _numbers(vy, "vy")
    if x.ndim > 1 or y.ndim > 1:
        raise ValueError("Provide one-dimensional rates")
    return np.column_stack((np.tile(x, y.size), np.repeat(y, x.size)))


def linear_offsets(times, velocity, *, reference_time=None):
    """Sample one or many (vx, vy) rates at the frame midpoints in input order.

    Use matching units, e.g. hours and pixels/hour. The default reference is
    halfway between the first and last times chronologically. One velocity
    yields (frames, 2) and a collection yields (trials, frames, 2).
    """
    t, v = _numbers(times, "times"), _numbers(velocity, "velocity")
    if t.ndim != 1 or v.ndim not in (1, 2) or v.shape[-1] != 2:
        raise ValueError("Expected 1D times and one or more (vx, vy) pairs")
    ref = (
        (t.min() + t.max()) / 2
        if reference_time is None
        else _numbers(reference_time, "reference_time")
    )
    if np.ndim(ref):
        raise ValueError("reference_time must be scalar")
    return (t - ref)[:, None] * v[..., None, :]


def _times(n, times):
    if times is None:
        return np.arange(n)
    t = _numbers(times, "times")
    if t.shape != (n,):
        raise ValueError("Provide one midpoint per frame")
    return t


def shift_and_stack(
    cube,
    offsets=None,
    *,
    velocity=None,
    times=None,
    reference_time=None,
    sigma=0,
    backend="auto",
    **options,
):
    """Return a 2D weighted mean for a known path, without smoothing by default.

    Pass either per-frame (dx, dy) offsets or one (vx, vy) velocity.
    Without times, velocity is in pixels per frame. Missing output is NaN.
    Additional options such as mask and weights go to MetalStack.
    """
    from . import MetalStack

    if (offsets is None) == (velocity is None):
        raise ValueError("Supply exactly one of offsets or velocity")
    if velocity is not None:
        offsets = linear_offsets(
            _times(len(cube), times), velocity, reference_time=reference_time
        )
    elif times is not None or reference_time is not None:
        raise ValueError("Explicit offsets already specify each frame's motion")
    options.setdefault("batch", 1)
    return MetalStack(cube, sigma=sigma, backend=backend, **options).coadd(offsets)


class SearchResult(NamedTuple):
    """Best smoothed mean image, peak coordinates and responses for every trial."""

    image: np.ndarray
    velocity: np.ndarray
    xy: tuple[int, int]
    index: int
    peaks: Peaks
    backend: str


def search(
    cube,
    velocities,
    *,
    times=None,
    reference_time=None,
    border=0,
    backend="auto",
    **options,
):
    """Scan pixel velocities and keep only one image and per-trial peaks.

    Ranking uses the stack response, not a detection probability. The returned
    mean uses the same smoothing as the search (default sigma=1.05 pixels).
    """
    from . import MetalStack, Peaks, metal_available

    v = _numbers(velocities, "velocities")
    if v.ndim != 2 or v.shape[1] != 2:
        raise ValueError("Expected a (trials, 2) array of velocities")
    t = _times(len(cube), times)
    if t.size < 2 or t.max() == t.min():
        raise ValueError("Motion search requires at least two distinct times")
    # Amortize Metal command submission on small cutouts. Bound search
    # scratch to about 40 MiB unless even the default six paths exceed it.
    if "batch" not in options and options.get("tile_size") is None and backend != "cpu":
        capacity = min(len(v), 2**21 // max(1, prod(np.shape(cube)[1:])))
        # Two smaller submissions avoid a large one-use allocation on short grids.
        if len(v) <= 512:
            capacity = min(capacity, 128)
        if capacity > 6 and len(t) <= 4096 and metal_available():
            options["batch"] = capacity
    engine = MetalStack(cube, backend=backend, **options)
    # Limit path storage when searching many rates over a long series.
    peaks = Peaks(np.empty(len(v), "f4"), np.empty(len(v), int), np.empty(len(v), int))
    block = max(engine.batch, (1_000_000 // (len(t) * engine.batch)) * engine.batch)
    for start in range(0, len(v), block):
        group = slice(start, start + block)
        paths = linear_offsets(t, v[group], reference_time=reference_time)
        for dest, src in zip(peaks, engine.peaks(paths, border=border), strict=True):
            dest[group] = src
    if not np.isfinite(peaks.value).any():
        raise ValueError("No trial has valid coverage inside the search border")
    i = int(np.nanargmax(peaks.value))
    image = engine.coadd(linear_offsets(t, v[i], reference_time=reference_time))
    return SearchResult(
        image, v[i].copy(), (int(peaks.x[i]), int(peaks.y[i])), i, peaks, engine.backend
    )
