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

## Profiling Metal searches

On Apple silicon with stage timestamp support, run these from a checkout with
Hati installed. The optional cutout input takes a registered 16 × 81 × 81
array in a NumPy file or a `cube` entry in an NPZ file.

```sh
python profile_metal.py cutout --trials 256 --batch 128
python profile_metal.py ccd --trials 126 --batch 6
```

The JSON separates elapsed time for `MetalStack.peaks` from Metal command
buffer and encoder times. Each is a median across warm repetitions. GPU
counters run separately from the wall clock test. Input loading, allocation,
velocity construction and the final coadd in `search` are outside this timer.

On small images `search` groups more velocities per Metal submission.
Set `batch=` to request a particular size. The effective batch still depends
on frame count and image dimensions. For peak selection, `border` skips work
outside the search area while retaining the Gaussian footprint. Use a border
only when those edge pixels are outside your science region. Full coadds
always cover the original grid.

### Search timing on a 16 GB M1 Pro

These are warm, alternating measurements against `2f084ee`. The interval
shows the 10th and 90th percentiles for the new implementation across four
runs of the benchmark. Wall times include Python overhead.

| Input and path count | Pairs | Previous median | New median | 10th–90th |
| --- | ---: | ---: | ---: | ---: |
| 16 × 81 × 81, 256 | 92 | 16.38 ms | 2.73 ms | 2.52–3.37 ms |
| 16 × 81 × 81, 8,192 | 28 | 480.29 ms | 36.67 ms | 35.05–44.82 ms |
| 150 × 257 × 257, 81 | 44 | 30.57 ms | 14.50 ms | 13.81–15.64 ms |
| 60 × 2306 × 1024, 126 | 20 | 357.87 ms | 141.90 ms | 139.34–166.38 ms |

The first three use `search` on in-memory arrays and include stacker
construction and the winning coadd. The last uses prepared `MetalStack.peaks`
with a batch of six. The 81-pixel cutouts are real images with a 12-pixel
border. The larger inputs are synthetic with borders of 32 and 120 pixels.
All use bilinear interpolation and 1.05-pixel Gaussian smoothing. Individual
runs vary with system load. FITS reading and registration add separate costs.
