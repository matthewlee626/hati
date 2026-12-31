"""Shift-and-stack with explicit sampling, mask support and noise propagation."""

from concurrent.futures import ThreadPoolExecutor
from threading import Lock
from typing import NamedTuple

import numpy as np

from ._math import cpu_stack, gaussian, noise_variance
from .verify import verify_track
from .motion import SearchResult, linear_offsets, search, shift_and_stack, velocity_grid

__all__ = [
    "MetalStack",
    "Peaks",
    "SearchResult",
    "StackStats",
    "linear_offsets",
    "metal_available",
    "search",
    "shift_and_stack",
    "velocity_grid",
    "verify_track",
]


class Peaks(NamedTuple):
    """Largest supported response and its pixel per trial. Missing peaks use NaN, -1, -1."""

    value: np.ndarray
    y: np.ndarray
    x: np.ndarray


class StackStats(NamedTuple):
    """Weighted mean and its variance. Missing estimates are NaN."""

    mean: np.ndarray
    variance: np.ndarray
    coverage: np.ndarray

    @property
    def snr(self):
        """For background-subtracted images with independent input noise."""
        return self.mean / np.sqrt(self.variance)


def _backend(name):
    if name not in ("auto", "cpu", "metal"):
        raise ValueError("backend must be auto, cpu or metal")
    if name != "cpu":
        try:
            from . import _gpu
        except ImportError as exc:
            if name == "metal":
                raise RuntimeError("Metal backend requires macOS and PyObjC") from exc
        else:
            if _gpu.default_device() is not None:
                return _gpu.DeviceStack
            if name == "metal":
                raise RuntimeError("No Metal GPU found")
    return None


def metal_available():
    """Whether the Apple bindings and a Metal device are available."""
    return _backend("auto") is not None


class MetalStack:
    """Reusable engine. Inputs use frame, row, column order. True masks exclude pixels.

    Offsets sample (x+dx, y+dy) in cube pixels. Positive per-frame weights are
    independent of interpolation. See statistics() for variance-aware comparisons.
    """

    def __init__(
        self,
        cube,
        batch=6,
        weights=None,
        *,
        interpolation="bilinear",
        mask=None,
        variance=None,
        sigma=1.05,
        min_coverage=0.65,
        backend="auto",
        tile_size=None,
    ):
        data = np.asanyarray(cube)
        if data.ndim != 3 or min(data.shape) < 1 or data.dtype.kind not in "iuf":
            raise ValueError("Expected a nonempty real frame cube")
        self.n, self.h, self.w = data.shape
        if not isinstance(batch, int) or batch < 1:
            raise ValueError("batch must be a positive integer")
        if tile_size is not None and (not isinstance(tile_size, int) or tile_size < 1):
            raise ValueError("tile_size must be a positive integer")
        if interpolation not in ("nearest", "bilinear"):
            raise ValueError("interpolation must be nearest or bilinear")
        if not 0 <= min_coverage <= 1:
            raise ValueError("min_coverage must be in [0,1]")
        self._kernel = gaussian(sigma)
        self._bilinear = interpolation == "bilinear"
        self._threshold = min_coverage
        self._tile = tile_size
        if np.ma.is_masked(weights):
            raise ValueError("Masked weights are ambiguous. Remove excluded frames.")
        w = (
            np.ones(self.n)
            if weights is None
            else np.array(weights, dtype=float, copy=True)
        )
        if w.shape != (self.n,) or not np.all(np.isfinite(w) & (w > 0)):
            raise ValueError("Each frame requires a finite positive weight")
        w /= w.max()
        if w.min() < 1e-15:
            raise ValueError("Relative weights span more than 15 orders of magnitude")
        self._scale = w.sum() / np.linalg.norm(w)
        self._weights = w.astype("f4")
        self._device = _backend(backend)
        self.backend = "metal" if self._device else "cpu"
        if self._device and self.n > 4096:
            if backend == "metal":
                raise ValueError("Metal supports up to 4096 frames per trajectory")
            self._device = None
            self.backend = "cpu"
        if self._device:
            # Allow larger batches on small fields without increasing the
            # previous 32-path cap for large frames. Each motion uses 16 B.
            limit = max(32, min(256, 2**21 // (self.h * self.w)))
            batch = min(batch, limit, 4096 // self.n)
        self.batch = batch
        self._lock = Lock()
        self._data = np.asarray(data)
        self._masks = [
            np.broadcast_to(m, data.shape)
            for m in (np.ma.getmask(data), mask)
            if m is not None and m is not np.ma.nomask
        ]
        self._variance = None
        if variance is not None:
            v = np.asanyarray(variance)
            if v.dtype.kind not in "iuf":
                raise ValueError("Expected real input variances")
            self._variance = np.broadcast_to(np.asarray(v), data.shape)
            if np.ma.is_masked(v):
                self._masks.append(np.broadcast_to(np.ma.getmaskarray(v), data.shape))
        self._gpu = None
        if tile_size is None:
            self._data, self._valid, self._variance = self._prepare(np.s_[:, :, :])
            if self._device:
                self._gpu = self._device(
                    self._data,
                    self._valid,
                    self._weights,
                    self._bilinear,
                    self.batch,
                    self._kernel,
                )
                self._data = None
            self._masks = []

    def _prepare(self, region):
        raw = self._data[region]
        # Min/max also reject NaN and infinity. The common unmasked case
        # can skip allocating a full-size boolean array.
        limit = float(np.finfo(np.float32).max) / (4 * self.n)
        if not self._masks and self._variance is None and raw.dtype == np.float32:
            if raw.min() >= -limit and raw.max() <= limit:
                return raw, np.broadcast_to(True, raw.shape), None
        valid = np.isfinite(raw)
        for mask in self._masks:
            valid &= ~np.asarray(mask[region], dtype=bool)
        v = None
        if self._variance is not None:
            v = self._variance[region]
            valid &= np.isfinite(v) & (v > 0)
        with np.errstate(over="ignore"):
            data = np.asarray(raw, dtype=np.float32)
        if valid.all():
            valid = np.broadcast_to(True, data.shape)
        else:
            data = np.where(valid, data, 0.0)
        # Leave room for interpolation, summation and paired Gaussian taps.
        if data.min() < -limit or data.max() > limit:
            raise ValueError("Rescale the input for float32 accumulation")
        return data, valid, v

    def _trials(self, shifts):
        if np.ma.is_masked(shifts):
            raise ValueError("Each frame requires unmasked offsets")
        s = np.asarray(shifts, dtype=float)
        if (
            s.ndim != 3
            or s.shape[1:] != (self.n, 2)
            or len(s) == 0
            or not np.isfinite(s).all()
            or np.any(abs(s) > 1e8)
        ):
            raise ValueError("Expected finite shifts of shape (trials, frames, 2)")
        if not self._bilinear:
            s = np.rint(s)
        return s.astype("f4").astype(float)

    def _regions(self, trials):
        if self._tile is None:
            yield np.s_[:, :, :], np.s_[:, :, :], np.s_[:, :, :]
            return
        halo = int(np.ceil(np.abs(trials).max())) + len(self._kernel) // 2
        for y in range(0, self.h, self._tile):
            for x in range(0, self.w, self._tile):
                y1, x1 = min(y + self._tile, self.h), min(x + self._tile, self.w)
                a, b = max(0, y - halo), max(0, x - halo)
                yield (
                    np.s_[:, a : y1 + halo, b : x1 + halo],
                    np.s_[:, y - a : y1 - a, x - b : x1 - b],
                    np.s_[:, y:y1, x:x1],
                )

    def _allocate(self, count, stats, missing=0.0):
        shape = (count, self.h, self.w)
        if stats:
            result = StackStats(np.empty(shape), np.empty(shape), np.empty(shape, "f4"))
            if not self._device:
                result.mean.fill(np.nan)
                result.variance.fill(np.nan)
            return result
        return np.empty(shape, "f4") if self._device else np.full(shape, missing, "f4")

    def _run(self, trials, stats, result, missing=0.0, *, mean=False):
        scale = 1.0 if mean else self._scale
        for region, crop, dest in self._regions(trials):
            if self._tile is None:
                data, valid, v = self._data, self._valid, self._variance
                gpu = self._gpu
            else:
                data, valid, v = self._prepare(region)
                gpu = (
                    self._device(
                        data,
                        valid,
                        self._weights,
                        self._bilinear,
                        len(trials),
                        self._kernel,
                    )
                    if self._device
                    else None
                )
            if gpu is not None:
                if stats:
                    mean, var, coverage = gpu.run(
                        trials, 0, self._threshold, 0, variance=v, valid=valid
                    )
                    result.mean[dest] = mean[crop]
                    if gpu.noise_scale == 1:
                        result.variance[dest] = var[crop]
                    else:
                        # Restore extreme input units while copying to float64.
                        np.multiply(
                            var[crop],
                            gpu.noise_scale,
                            dtype=np.float64,
                            out=result.variance[dest],
                        )
                    result.coverage[dest] = coverage[crop]
                else:
                    result[dest] = gpu.run(trials, scale, self._threshold, missing)[
                        crop
                    ]
                continue
            raw, gain, coverage = cpu_stack(
                data, valid, self._weights, trials, self._kernel
            )
            raw, gain, coverage = raw[crop], gain[crop], coverage[crop]
            ok = (
                (coverage > 0)
                & (coverage.astype("f4", copy=False) >= np.float32(self._threshold))
                & (gain > 0)
            )
            if stats:
                result.coverage[dest] = coverage
                np.divide(raw, gain, out=result.mean[dest], where=ok)
                var = noise_variance(v, valid, self._weights, trials, self._kernel)[
                    crop
                ]
                np.divide(
                    var, gain.astype(float) ** 2, out=result.variance[dest], where=ok
                )
            else:
                np.divide(raw, gain, out=result[dest], where=ok)
                result[dest] *= scale
        return result

    def _batch(self, trials, stats):
        with self._lock:
            return self._run(trials, stats, self._allocate(len(trials), stats))

    def iter_batches(self, shifts, *, stats=False, prefetch=False):
        """Yield owned results in order, optionally overlapping with consumer work."""
        trials = self._trials(shifts)
        groups = (trials[i : i + self.batch] for i in range(0, len(trials), self.batch))
        if not prefetch:
            for group in groups:
                yield self._batch(group, stats)
            return
        with ThreadPoolExecutor(max_workers=1) as pool:
            pending = pool.submit(self._batch, next(groups), stats)
            for group in groups:
                ready = pending.result()
                pending = pool.submit(self._batch, group, stats)
                yield ready
            yield pending.result()

    def _collect(self, shifts, stats):
        trials = self._trials(shifts)
        out = self._allocate(len(trials), stats)
        # Fill the final arrays directly, including the last partial batch.
        for start in range(0, len(trials), self.batch):
            part = slice(start, start + self.batch)
            dst = StackStats(*(a[part] for a in out)) if stats else out[part]
            with self._lock:
                self._run(trials[part], stats, dst)
        return out

    def coadd(self, offsets):
        """Weighted mean image for one (frames, 2) path, NaN where unsupported.

        Keeps the engine's smoothing setting. Set sigma=0 for an unsmoothed image.
        """
        trials = self._trials(np.asanyarray(offsets)[None])
        with self._lock:
            out = self._allocate(1, False, np.nan)
            return self._run(trials, False, out, np.nan, mean=True)[0]

    def stack(self, shifts):
        """Owned float32 response maps. Below-threshold pixels are zero."""
        return self._collect(shifts, False)

    def peaks(self, shifts, *, border=0):
        """Strongest supported stack response per trial, optionally excluding a border.

        Ties select the first pixel in row-major order. A trial with no support
        returns NaN and coordinates (-1, -1).
        """
        if (
            not isinstance(border, int)
            or border < 0
            or 2 * border >= min(self.h, self.w)
        ):
            raise ValueError("border must leave at least one pixel")
        trials = self._trials(shifts)
        value = np.empty(len(trials), np.float32)
        index = np.empty(len(trials), np.int64)
        for i in range(0, len(trials), self.batch):
            group = trials[i : i + self.batch]
            part = slice(i, i + len(group))
            with self._lock:
                if self._gpu is not None:
                    value[part], index[part] = self._gpu.run(
                        group, self._scale, self._threshold, -np.inf, border
                    )
                else:
                    maps = self._run(
                        group,
                        False,
                        self._allocate(len(group), False, -np.inf),
                        -np.inf,
                    )
                    inner = maps[:, border : self.h - border, border : self.w - border]
                    flat = inner.reshape(len(group), -1)
                    j = flat.argmax(axis=1)
                    value[part] = flat[np.arange(len(group)), j]
                    y, x = np.divmod(j, inner.shape[2])
                    index[part] = (y + border) * self.w + x + border
        y, x = np.divmod(index, self.w)
        empty = np.isneginf(value)
        value[empty] = np.nan
        y[empty] = x[empty] = -1
        return Peaks(value, y, x)

    def statistics(self, shifts):
        """Return means, propagated variances and coverage. Assumes unit input
        variance when no variance was supplied. Variance propagation uses the selected backend.
        """
        return self._collect(shifts, True)
