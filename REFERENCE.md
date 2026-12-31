# Working with archives

The optional `fits` extra adds Astropy and SciPy. The core array interface needs neither. FITS reading, astrometry and resampling run on the CPU. The stack, smoothing and trial search use the selected backend.

## Find multiple candidates

```python
import numpy as np
from hati.detection import find_candidates

snr = np.zeros((81, 81))
snr[22, 38], snr[60, 56] = 7.3, 6.1
peaks = find_candidates(snr, threshold=4.5, radius=3)
print(peaks[["x", "y", "snr"]])
```

Use a two-dimensional score image or pass a motion map with `snr`, `index`,
`velocities`, `flux` and `coverage`. The latter adds the winning trial index,
vx, vy, flux and coverage to the NumPy table. Missing rate labels yield NaN.
Filter nonfinite or masked samples and any excluded regions before finding
local maxima. The default 7 × 7 window keeps tied peaks, including flat plateaus.
Rows sort by descending score, then ascending y and x. Nearby unequal sources
within the window can hide each other. Set the radius for your image scale.

For a 5 arcsecond uncertainty at 0.47 arcseconds per pixel, pass
`center=(x, y), search_radius=5 / 0.47`. Use `border=8` to ignore eight edge
pixels on every side. The threshold is inclusive and in the units you provide.
Calibrate it with control fields before interpreting peaks. The CPU implementation
uses NumPy and optionally SciPy for dense fields. Run `python bench_detection.py`
with the FITS extra to check against SciPy.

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

## Reject bright artifacts

```python
from hati.robust import robust_stack

result = robust_stack(seq.cube, offsets, method="drop_max", min_count=3)
print(result.mean.shape, result.rejected.max())
```

Use registered frames and one (dx, dy) offset per exposure. Pass zero
offsets for prealigned stamps. Both methods round to the nearest pixel
with ties to even. Out-of-frame samples, masks, NaNs and zero weights are
missing. Supply nonnegative per-frame weights or input pixel maps with
`weights=`. The output counts distinguish rejected from missing samples.
Pixels with fewer than `min_count` retained samples have NaN means.

* `drop_max` removes one brightest sample per pixel, first in frame order
  on ties. This biases the mean downward. Use it to check whether one
  exposure dominates a detection.
* `sigma_clip` iteratively rejects values outside the unweighted mean
  ± `sigma` population standard deviations (defaults 3 and 3 iterations).
  The final mean uses your weights. In small stacks an outlier can inflate
  its own threshold. Rounding near the cutoff can differ between Metal
  and CPU. Compare retained counts when a decision is marginal.

Run `python bench_robust.py` to compare both methods on synthetic images.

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

## Verify a predicted track

Use at least four exposures of a single visit. Supply a topocentric ephemeris for the correct observatory. The CSV needs these three columns. Extra columns are ignored, except that any `target` and `site` labels must stay constant.

```csv
UTC,RA_ICRS_deg,Dec_ICRS_deg
2025-02-15T01:00:00Z,120.002,15.000
2025-02-15T01:15:00Z,120.000,15.001
2025-02-15T01:30:00Z,119.998,15.002
```

`--timed-ephemeris` interpolates the direction vector between neighboring samples at each exposure midpoint, including across RA zero. Use short steps that resolve curvature. Hati rejects extrapolation, duplicate times and interpolation across gaps longer than 30 minutes. It cannot check that the observatory or orbit is correct. For fast or sharply curved motion, provide per-exposure positions with `--ephemeris`.

In Python, the same checks can start from registered arrays or a FITS sequence. For example, with the files above in `frames/` and the table in `sky.csv`.

```python
from pathlib import Path
from hati import verify_track
from hati.archive import ephemeris_positions, load_fits

seq = load_fits(sorted(Path("frames").glob("*.fits")), (120, 15.001), size=257)
sky = ephemeris_positions("sky.csv", seq.times)
offsets = seq.ephemeris_offsets(sky)
report = verify_track(seq.cube, offsets, seq.hours, shuffles=16)
print(report["center_contrast_mad"])
```

- Use odd image dimensions of at least 29 pixels and distinct exposure times. The target must stay inside the cutout. Optional `weights=` follow the frames through sorting. NumPy CLI inputs use frame index as time.
- The `hati.track.v1` JSON gives `center_contrast_mad` for the first half, last half and all exposures. An odd extra frame goes in the first half. Each group compares the predicted path with a fixed sky position and motion reflected around that position. The fixed position is evaluated at mid-visit from the timed table, or interpolated from the offsets in Python unless you supply `origin=(dx, dy)`. Reflection is a control even for a curved path, where it need not equal a time reversal.
- Each score is the center pixel minus the median in a 5–14 pixel annulus, divided by 1.4826 times the median absolute deviation there. A missing center, fewer than 50 usable sky pixels or zero scatter yields `null`. Scores are diagnostic. Correlated noise and bright stars can affect them. Never interpret them as calibrated detection probabilities or as accounting for trials in a search.
- The CLI defaults to Gaussian smoothing at 1.05 pixels for diagnostics and saves an unsmoothed stack. Explicit `--sigma` sets both. `--shuffles N` permutes the full visit's path assignments N times with seed zero. The resulting scores appear in `shuffled_contrast_mad`. Check the chronological JSON `track` against the input-order FITS table using the zero-based input `index`.
- Select the position and motion before looking at these images. The command does no peak fitting. A position chosen from the same data requires an independent follow-up. With little drift the fixed and moving paths can overlap.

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

## Best motion at each pixel

To search the full field, give each trial an (x, y) velocity in pixels per time unit.
Use registered, sky-subtracted images with independent unit noise, or pass inverse
variances as one weight per frame. No smoothing is applied.

```python
from hati.maps import velocity_map

field = velocity_map(seq.cube, rates, times=seq.hours)
print(field.snr.shape)   # one score per output pixel
y, x = np.unravel_index(field.snr.argmax(), field.snr.shape)
if field.index[y, x] >= 0:
    print(rates[field.index[y, x]], field.flux[y, x], field.coverage[y, x])
```

`field.velocity` materializes two rate planes as an array of shape (height, width, 2).
Offsets round to the nearest pixel with ties to even. Refine promising rates
with the bilinear `shift_and_stack` function. The first trial wins an exact tie.
A pixel without enough data gets index −1, score −∞ and zero flux and coverage.

For curved paths or Roman-style matched filters, use
`hati.maps.search_map(A, B, offsets, full_weight=nominal, velocities=rates)`.
Supply a numerator A and nonnegative weight B per frame and pixel, both zero at gaps.
For ordinary images A is intensity times inverse variance and B is inverse variance.
Pass (trials, frames, 2) pixel offsets and optional rate labels. Each trial
sums the two planes along the path. Its score is ΣA / √ΣB, fitted flux is
ΣA / ΣB and coverage is ΣB / nominal. Supply the expected total weight
for a fully observed pixel. Coverage must exceed `min_coverage` (default 0.4).
A local score selected over many trials needs independent false-alarm checks.

Both backends keep one winner per pixel. Metal stores both float32 input cubes,
the offsets and four output planes on the device. Use smaller cutouts for inputs
that exceed the device buffer limit. Run `python bench_maps.py` to compare backends.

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

## Test recovery on your own background

Plant a source in a copy of registered frames using pixel coordinates. Keep its motion fixed in advance. This example uses an arbitrary total of 30 image counts per exposure. Replace it with a flux on your images’ scale.

```python
import numpy as np
from hati import linear_offsets, shift_and_stack
from hati.simulation import inject_source

cube = np.load("registered.npy")
path = linear_offsets(np.arange(len(cube)), (1.2, -0.7))
trial = inject_source(cube, path, flux=30, sigma=1.1, trail=(0.8, -0.4))
baseline = shift_and_stack(cube, path)
recovered = shift_and_stack(trial, path)
```

The source center is `xy + path[i]` in frame `i`. The default `xy` is the central pixel. The circular Gaussian is integrated over pixel boundaries. Set `sigma` in pixels to the measured FWHM divided by 2.355. Both sigma and total flux accept one value per frame. Optional `trail` gives the displacement **during** each exposure in pixels, either one vector or a vector per frame. The model assumes constant speed during an exposure. Light outside the image or on masked pixels is lost.

For a recovery study, repeat the real search at different fluxes and empty positions. Record misses as well as recoveries and run the same procedure on unmodified data. Inject before subtracting a temporal median if that step is part of the test. This model adds only expected signal. It omits source shot noise, detector effects and changes in the PSF across the field. Planting on the registered grid bypasses any losses from registration.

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
