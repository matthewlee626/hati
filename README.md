# jovian-metal

**jovian-metal** is a Python package for GPU-accelerated shift-and-stack on Macs. It uses Apple Metal to align and combine exposures along a moving object’s path, making faint sources easier to see.

![A faint simulated source in one exposure, a blurred fixed-sky stack, and a sharp point in the motion-aligned stack](recovery.png)

*The demo tests 169 paths across 16 simulated exposures and recovers the source moving 24 pixels right and 12 pixels up.*

## Try it on your Mac

You’ll need Git and Python 3.11 or later. The [demo](recovery.py) generates its own images.

```sh
git clone https://github.com/matthewlee626/jovian-metal.git
cd jovian-metal
python3 -m venv .venv
source .venv/bin/activate
python -m pip install '.[fits]'
python recovery.py
```

The demo prints the backend, the peak pixel and the motion across the sequence.

```text
metal | 169 paths | x=24, y=24
Displacement in pixels [ 24. -12.]
```

For NumPy arrays alone, install with `python -m pip install .` to skip the FITS dependencies.

## Search for motion in Python

Run this from the repository root to reproduce the demo. The example treats the sequence as one hour long, so each trial velocity is in pixels per hour.

```python
import numpy as np
from jovian_metal import search, shift_and_stack, velocity_grid
from recovery import simulate

cube = simulate()
hours = np.linspace(0, 1, len(cube))
rates = range(-36, 37, 6)
best = search(cube, velocity_grid(rates, rates), times=hours, border=6)
print(best.backend, best.velocity, best.xy)

# Once you know the motion, stack directly without smoothing.
image = shift_and_stack(cube, velocity=best.velocity, times=hours)
```

For your own data, replace `simulate()` with a registered, background-subtracted array of shape `(frames, height, width)`. Use the actual exposure midpoints, even if they’re unevenly spaced. Positive x follows increasing column numbers and positive y follows increasing row numbers.

Both functions use Metal when available and fall back to NumPy on the CPU. To choose explicitly, pass `backend="metal"` or `backend="cpu"`.

## Stack archival FITS images

Use calibrated exposures of the same field with comparable flux scales, celestial coordinates (WCS) and exposure times in the headers.

```sh
jovian-metal frames/*.fits --center 148.0171 14.3716 --size 257 \
  --motion 8.5 292 -o tracked.fits
```

- `--center` gives the predicted right ascension and declination in ICRS degrees halfway between the earliest and latest exposure midpoints.
- `--motion` gives the speed in arcseconds per hour and position angle in degrees east of north.
- `--size 257` selects a 257 × 257 pixel cutout.

`tracked.fits` contains the aligned, background-subtracted stack and a `TRACK` table of UTC midpoints and pixel offsets.

For a curved path, replace `--motion 8.5 292` with `--ephemeris positions.csv`. Supply one headerless RA, Dec pair in degrees per exposure, in input order. See the [FITS guide](REFERENCE.md) for multiple image extensions, star subtraction and coordinate checks.

**Check a candidate** by stacking each half of the sequence separately. Look for a peak at the predicted position in both halves and a weaker signal when you reverse the motion. [How to interpret the scores](REFERENCE.md#what-the-numbers-mean)

## Performance

On a 16 GB M1 Pro, the [benchmark](compare.py) searched 256 paths through 16 synthetic 81 × 81 images. **Metal took 8.45 ms** and the NumPy reference took 3.01 s. Both found the same peak pixel for every path.

Run `python compare.py` to repeat the comparison. Times are medians of five runs after warm-up and cover stacking, smoothing and peak selection on prepared images. File loading, registration and GPU setup are excluded.
