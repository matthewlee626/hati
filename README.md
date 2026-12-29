# jovian-metal

**Find faint moving objects in archival images with Python and Apple Metal.** Stack along a known orbit, try a grid of velocities, or follow a different sky position in every exposure. The same code runs on a CPU with NumPy.

![One simulated exposure, a fixed-sky stack and the source recovered at the best trial motion](recovery.png)

*16 simulated exposures, 169 trial paths.* The search recovers the planted source moving 24 pixels right and 12 pixels up. The tick marks show the true position in the first frame and the midpoint position in both stacks. All three views use the same smoothing and display limits.

## Install and try it

From this checkout with Python 3.11 or later, run

```sh
python -m pip install '.[fits]'
python recovery.py
```

The [demo](recovery.py) needs no telescope files. On a Mac with Metal it prints

```text
metal | 169 paths | x=24, y=24
Displacement in pixels [ 24. -12.]
```

Use `python -m pip install .` for arrays alone. The default backend chooses Metal when available and otherwise runs on the CPU. Use `backend="metal"` to require the GPU or `backend="cpu"` to force NumPy.

## Stack archival FITS images

Start with calibrated exposures of the same field, on comparable flux scales, with a celestial WCS and exposure times. For example, suppose an object moves at 8.5 arcseconds per hour at position angle 292° east of north. Supply the predicted ICRS center in degrees halfway between the earliest and latest exposure midpoints.

```sh
jovian-metal frames/*.fits --center 148.0171 14.3716 --size 257 \
  --motion 8.5 292 --subtract-static -o tracked.fits
```

The command reads the cutouts, aligns the sky using each detector's WCS and removes a median background per frame. The optional `--subtract-static` removes the temporal median to suppress stars. Omit it for slow targets or fewer than three exposures. The output includes a WCS and a `TRACK` table with UTC midpoints and applied pixel offsets.

For an exact ephemeris, replace `--motion 8.5 292` with `--ephemeris positions.csv`. Supply one headerless row of `RA_deg,Dec_deg` per image **in input order**, evaluated at each exposure midpoint. Use `--hdu SCI` or an extension number for multi-image files. See [working with archives](REFERENCE.md#working-with-archives) for assumptions and checks.

## Work with arrays

For a known path, give one `(dx, dy)` pair per frame or a velocity and the exposure times. The result is a two-dimensional weighted mean in image units. Unsupported pixels are NaN.

```python
from jovian_metal import shift_and_stack

# cube has shape (4, height, width). Times are hours, velocity is pixels/hour.
times = [0, 0.05, 0.13, 0.21]
image = shift_and_stack(cube, velocity=(12, -3), times=times)
```

For a search, start with a registered, background-subtracted cube. Supply the velocities you want to test. Positive x increases the column index and positive y increases the row index.

```python
from jovian_metal import search, velocity_grid

grid = velocity_grid(range(-20, 21), range(-10, 11))
best = search(cube, grid, times=times, border=6)
print(best.backend, best.velocity, best.xy)
image = best.image
```

The search retains each trial's peak and the winning image. It smooths by 1.05 pixels by default. Set `sigma=0` to disable smoothing. A peak is a candidate for inspection. Compare the two halves of the sequence, a fixed stack and a reversed path before interpreting it.

## Performance

An M1 Pro with 16 GB of memory searched 256 paths through 16 synthetic 81 × 81 frames in **8.45 ms on Metal** and **3.01 s with this package's NumPy reference**. All 256 peak locations matched. These timings apply to the prepared cube and this particular CPU algorithm.

Run `python compare.py` for the same workload. It reports the median of five calls to `peaks()` after one warm-up, using bilinear sampling, a batch of 32 and a 12-pixel border. It includes smoothing and peak selection. FITS reading, registration, engine setup and variance estimation are outside the timer.

[API and numerical limits](REFERENCE.md) · [Larger GPU benchmarks](benchmark.py) · [CPU and Metal tests](test_stack.py)
