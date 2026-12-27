# jovian-metal

Search a background-subtracted image cube for a moving point source. Supply trial trajectories in pixels. The package handles sampling, masking, smoothing and stacking. Any path described by one offset per frame works, including curved paths predicted by an orbit model.

Install from the repository root with `python -m pip install .`. Python 3.11+ and NumPy are required. On macOS pip also installs PyObjC. The default backend uses Metal when available and NumPy otherwise. Set `backend="metal"` to require a GPU or `backend="cpu"` to force NumPy.

## Recover a moving source

```python
import numpy as np
from jovian_metal import MetalStack

rng = np.random.default_rng(564)
y, x = np.mgrid[-24:25, -24:25]
motion = np.linspace([-12., 6.], [12., -6.], 16)
cube = rng.normal(size=(16, 49, 49))
for frame, (dx, dy) in zip(cube, motion):
    frame += 2 * np.exp(-((x - dx)**2 + (y - dy)**2) / 2)

trials = np.stack([np.zeros_like(motion), motion, -motion])
engine = MetalStack(cube, variance=1., batch=2)
peaks = engine.peaks(trials, border=6)
scores = engine.statistics(trials).snr
assert np.unravel_index(np.nanargmax(scores), scores.shape) == (1, 24, 24)
print(engine.backend, peaks, scores[:, 24, 24])
```

The cube has shape `(frames, height, width)`. Shifts have shape `(trials, frames, 2)`. Each pair `(dx, dy)` reads the detector at `(x + dx, y + dy)`. Positive x points right and positive y points down.

## Search speed on an Apple M1 Pro

One motion specifies how to align all frames. A single call to `peaks()` tests each motion across the image and returns its strongest supported position. For example, the CCD run below evaluated 126 motions across 2,361,344 output pixels each in 0.530 seconds with bilinear interpolation.

| Prepared input (frames × height × width) | Motions | Batch | Bilinear motions/s | Nearest motions/s |
| --- | ---: | ---: | ---: | ---: |
| CFHT CCD 20 (60 × 2306 × 1024) | 126 | 6 | 238 | 364 |
| CFHT July cutout (16 × 81 × 81) | 8,192 | 128 | 19,582 | 25,717 |

These are medians of five timed calls after one warm-up on a 16 GB M1 Pro. Timings include sampling, stacking, Gaussian smoothing and peak selection. They exclude image preparation, engine initialization, trajectory generation, variance propagation and candidate vetting. Both cases use equal frame weights and linear test motions at evenly spaced times. The peak search excludes a border of 120 pixels on the CCD and 12 on the cutout. The full maps are computed before applying the border.

Run the same workloads on deterministic synthetic noise with a Metal GPU. The original images are separate from this package. To time your own prepared cube with the corresponding shape, append `--cube path.npy` or `--cube path.npz` (key `cube`).

```sh
python benchmark.py cutout
python benchmark.py ccd
```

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
