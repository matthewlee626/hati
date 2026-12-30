# Working with archives

The optional `fits` extra adds Astropy and SciPy. The core array interface needs neither. FITS reading, astrometry and resampling run on the CPU. The stack, smoothing and trial search use the selected backend.

## Calibrated images to a tracked FITS product

```python
from pathlib import Path
from hati import shift_and_stack
from hati.archive import load_fits

files = sorted(Path("frames").glob("*.fits"))
seq = load_fits(files, (148.0171, 14.3716), size=257)
print(seq.times.utc.isot, seq.reference_time.utc.isot)

offsets = seq.offsets(speed=8.5, pa=292)
image = shift_and_stack(seq.cube, offsets)
seq.write("tracked.fits", image, offsets)
```

- Choose the science extension with `hdu="SCI"` or a zero-based index if more than one 2D image is present. Extract a common field from a list of separate files. Mosaic stitching and raw camera calibration are outside this loader.
- Times are read from `MJD-AVG` or `DATE-AVG`, otherwise from `MJD-OBS` or `DATE-OBS` plus half of `EXPTIME` in seconds. A date alone needs `TIME-OBS` or `UTC-OBS`. Check the instrument's time convention, especially if the archive uses a midpoint in a start-time keyword. Missing `TIMESYS` defaults to UTC. Input order is preserved.
- The grid is a small ICRS tangent plane with east to decreasing columns and north to increasing rows. `pixel_scale` is in arcsec/pixel and defaults to the first image's geometric mean scale. Use `origin="lower"` in Matplotlib for north up. Inspect the alignment of field stars. The loader trusts the supplied WCS and does no astrometric refinement.
- The default subtracts one scalar median per registered cutout. Set `subtract_background=False` for prepared images. Optional `subtract_static=True` removes a temporal median. This can suppress the target if it moves little. Correct differences in exposure, transparency and units before combining images.
- Pick a field wide enough for the entire track plus sky on both sides. Outside-detector samples and missing pixels are marked invalid. For a mask already on the registered grid, pass `mask=` to the stacker. Camera-specific data-quality flags are not automatically interpreted.
- Registration uses bilinear interpolation. It correlates the noise and does not perform flux-conserving photometric reprojection. Treat the image as a search product. Verify photometry and astrometry against the original frames.

## Curved motion

For a table of ICRS positions in decimal degrees, sampled at the times printed above, use

```python
import numpy as np
from astropy.coordinates import SkyCoord

ra, dec = np.loadtxt("positions.csv", delimiter=",", unpack=True)
path = seq.ephemeris_offsets(SkyCoord(ra, dec, unit="deg"))
tracked = shift_and_stack(seq.cube, path)
seq.write("curved.fits", tracked, path)
```

Use topocentric positions for the observing site. Each position maps to the center of the output. The WCS describes the reference grid. Stars trail on a moving stack. The output `TRACK` table stores `MJD_UTC`, `DX` and `DY` in input order. Separate output names protect earlier runs.

## Search on the registered grid

```python
from hati import linear_offsets, search, velocity_grid

rates = velocity_grid(np.arange(10, 21, 0.5), np.arange(-5, 6, 0.5))
best = search(seq.cube, rates, times=seq.hours, border=12)
print(best.velocity, best.xy, best.peaks.value[best.index])
path = linear_offsets(seq.hours, best.velocity)
seq.write("best.fits", best.image, path)
```

Here rates are pixels/hour. For the CLI, use `--velocities rates.csv` with one numeric vx,vy pair per trial. For a single path, use `--velocity VX VY` or `--offsets offsets.csv` with one dx,dy pair per file. An aligned `.npy` cube accepts the same options with velocities in pixels/frame and writes a 2D `.npy` output. Pass irregular times explicitly in Python.

## Array conventions

`linear_offsets(times, velocity, reference_time=None)` returns one offset per frame relative to the midpoint of the time span. A list of velocity pairs yields an array of shape (trials, frames, 2). Times can be uneven and unsorted. The point sampled for output (x, y) is (x + dx, y + dy). A positive dx follows a source moving toward larger columns.

`shift_and_stack(cube, offsets)` and `MetalStack(cube, sigma=0).coadd(offsets)` give the same unsmoothed 2D weighted mean. Use `MetalStack` directly to reuse GPU buffers or test arbitrary trajectories. `stack()` returns scaled response maps for multiple paths.

## Check a catalog against control tracks

```python
from hati.validation import check_tracks, match_injections

checks = check_tracks(seq.cube, [best.xy], [path], times=seq.hours, shuffles=32)
print(checks.first, checks.last, checks.fixed, checks.reversed)
```

Supply one (x, y) reference pixel and one (frames, 2) offset sequence per candidate.
For a catalog and a grid of paths, use `np.c_[cat["x"], cat["y"]]` and
`paths[cat["index"]]`. Use at least four background-subtracted exposures.
The CPU gathers only requested samples. It rounds positions and offsets
separately with ties to even and assumes independent unit noise unless you
supply per-frame inverse variances via `weights`. Missing samples get zero weight.
Coverage must exceed 0.4 by default within each time split.

Compare both chronological halves with the full-track result. A stationary
track uses zero offsets, the reversed control negates offsets and seeded
shuffles permute the path relative to the frames. Positions stay fixed.
Selection on the same data biases scores. These checks cannot establish
the false-alarm rate of a whole search.

Run the same search before and after planting artificial sources.
`match_injections(planted_xy, detected_xy, radius=2, baseline=original_xy)`
returns one detection index per plant or −1 for misses. The baseline veto
ignores matches near a pre-existing peak. Supply `planted_velocity`,
`found_velocity` and `velocity_radius` to require a motion match too.
Use sparse plants since nearest-first one-to-one matching is greedy.
Run `python bench_validation.py` for timings.

## What the numbers mean

- `stack(trials)` returns owned float32 maps. For each trial it sums weighted samples, smooths the sum and divides by the identically filtered valid weights. The map is this mean times `sum(w) / sqrt(sum(w**2))`. A constant field of ones in 16 equally weighted frames gives 4 everywhere with sufficient coverage. Rejected pixels are zero. **This response is unsuitable as a significance estimate.**
- `peaks(trials, border=0)` returns the largest supported response and its y and x coordinates per trial. It ignores the specified image border. Exact ties select the first pixel in row-major order. Missing peaks give `(NaN, -1, -1)`. Untiled Metal runs reduce candidate pixels on the GPU and finish the comparison on the CPU.
- `statistics(trials)` returns `mean`, `variance`, `coverage` and a derived `snr` equal to the mean divided by its standard deviation. Rejected estimates are NaN. Supply input noise variance in squared image units, broadcastable to the cube, or the model assumes unit variance. For per-frame values use shape `(frames, 1, 1)`. Variances do not set the weights.
- Variance propagation uses the selected backend. Metal accumulates each sample’s variance and its covariance with horizontal, vertical and diagonal neighbors. Two Gaussian passes combine them and divide by squared support. This accounts for detector pixels reused during interpolation. The CPU reference combines each pixel’s coefficients before squaring. Preexisting pixel correlations, background errors and the number of searched trials are outside this noise model. A peak SNR alone gives no search-wide false-alarm probability.

## Controls and limits

`mask=True` excludes a pixel. Masks broadcast to the cube and combine with NumPy masked arrays, nonfinite data and invalid or nonpositive variance. Missing interpolation taps contribute zero signal and zero weight. Coverage is the fraction of valid interpolation support across frames **before** smoothing, independent of frame weights. It must be positive and at least `min_coverage` (default 0.65).

**Change in 0.2** — interpolation defaults to `"bilinear"` with or without weights. To reproduce the old unweighted integer sampling, pass `interpolation="nearest"` (ties to even). Boundary normalization and partial coverage have changed. Use `sigma=1.05` for the default Gaussian or zero to disable it. Sigma is in pixels and ranges from 0 to 16. Positive per-frame weights are rescaled by their maximum. Weight ratios above 10¹⁵ are rejected.

With Metal, `statistics()` lazily allocates 16 extra bytes per output pixel in the active batch for covariance, plus a float32 cube for spatially varying input variance. Unit, scalar and per-frame noise avoid this cube. Extreme scales are converted back to the original units during the float64 output copy. Use `backend="cpu"` if the combined range of weights and variances exceeds Metal precision.

Keep input arrays unchanged while using the engine. Results remain valid across calls. Metal uses float32 and accepts up to 4,096 frames per trajectory. Trials split automatically into batches. For large cubes, use `tile_size=512` to limit device storage to a tile plus the shift and filter margins. Tile size does not limit the size of the returned maps. Stream full maps with `for maps in engine.iter_batches(trials, prefetch=True): ...` to overlap the next batch with consumer work. Set `stats=True` to stream statistics instead.

Run `python -m pip install pytest scipy` and `python -m pytest -q` from the repository root for the independent SciPy comparison, noise and injection tests. GPU cases skip without an available device.
