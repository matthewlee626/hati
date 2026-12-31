# Hati

**GPU-accelerated shift-and-stack for astronomy in Python.** Hati uses Apple Metal on Macs and falls back to NumPy on the CPU. It works with calibrated FITS exposures and registered NumPy arrays.

A faint moon or asteroid can disappear into the noise of a single exposure. Hati shifts each frame to follow the object, then combines the frames. If you don’t know the motion, Hati can search a grid of trial velocities.

![A simulated source is hard to see in one exposure, trails in a fixed-sky stack and appears as a point in the motion-aligned stack](recovery.png)

*In this simulation, Hati tests 169 paths through 16 exposures. The best match follows the source 24 pixels right and 12 pixels up.*

## Install and try the demo

With Git and Python 3.11 or later, run the following in a terminal. The [demo](recovery.py) generates its own data.

```sh
git clone https://github.com/matthewlee626/hati.git
cd hati
python3 -m venv .venv
source .venv/bin/activate
python -m pip install '.[fits]'
python recovery.py
```

For arrays alone, use `python -m pip install .` to skip Astropy and SciPy.

On a Mac with Metal available, the demo prints

```text
metal | 169 paths | x=24, y=24
Displacement in pixels [ 24. -12.]
```

The first line reports the peak position halfway through the sequence. The second gives the total motion. On the CPU, the first line starts with `cpu`.

## Stack FITS images

For a target with a predicted position and motion, use `hati` from the terminal. Replace the example values with your own. The exposures should cover the same field, have comparable flux scales, and include celestial coordinates (WCS) and timing information in their headers.

```sh
hati frames/*.fits --center 148.0171 14.3716 --size 257 \
  --motion 8.5 292 -o tracked.fits
```

- `--center` sets the target’s right ascension and declination in ICRS degrees halfway between the earliest and latest exposure midpoints.
- `--motion` sets the speed in arcseconds per hour and the position angle in degrees east of north.
- `--size 257` selects a 257 × 257 pixel cutout.

Hati writes a background-subtracted stack to `tracked.fits`. The `TRACK` table records each exposure’s UTC midpoint and pixel offsets.

For a curved path, replace `--motion 8.5 292` with `--ephemeris positions.csv`. Supply one headerless RA, Dec pair in degrees per exposure, in input order. See the [FITS guide](REFERENCE.md) for image extensions, star subtraction and coordinate checks.

### Check a predicted path

If your CSV lists sky positions at regular intervals, use its `UTC`, `RA_ICRS_deg` and `Dec_ICRS_deg` columns to match the exposures by time.

```sh
hati frames/*.fits --center 120 15.001 --size 257 \
  --timed-ephemeris sky.csv --verify --shuffles 16 -o check.fits > check.json
```

Check that the predicted position stands out in **both halves** and weakens with fixed, reversed and shuffled motion. The JSON reports center contrast for each check. See the [CSV example and interpretation](REFERENCE.md#verify-a-predicted-track) before using the scores.

## Search for motion in Python

Run this example from the repository root. It treats the demo sequence as one hour of observations, so velocities are in pixels per hour.

```python
import numpy as np
import hati
from recovery import simulate

cube = simulate()
hours = np.linspace(0, 1, len(cube))
rates = range(-36, 37, 6)
best = hati.search(cube, hati.velocity_grid(rates, rates), times=hours, border=6)
print(best.backend, best.velocity, best.xy)

# Stack along the best path without smoothing.
image = hati.shift_and_stack(cube, velocity=best.velocity, times=hours)
```

For your own data, use a registered, background-subtracted array with shape `(frames, height, width)` and the actual exposure midpoints. Positive x follows increasing column numbers and positive y follows increasing row numbers. To choose a backend explicitly, pass `backend="metal"` or `backend="cpu"`.

**Check a candidate** by stacking each half of the sequence separately. Look for a peak at the predicted position in both halves and a weaker signal when you reverse the motion. [How to interpret the scores](REFERENCE.md#what-the-numbers-mean)

For a field with several moving sources, [map the best velocity at each pixel](REFERENCE.md#best-motion-at-each-pixel) with `hati.maps.velocity_map`.

## Performance

On a 16 GB M1 Pro, the [benchmark](compare.py) searched 256 paths through 16 synthetic 81 × 81 images. **Metal took 2.86 ms** with batches of 128 paths. The NumPy reference took 2.97 s with batches of 32. Both found the same peak pixel for every path.

Run `python compare.py` on a Mac with Metal to repeat the comparison. Times are medians of five runs after warm-up and cover stacking, smoothing and peak selection on prepared images. They exclude file loading, registration and GPU setup. See [Profiling Metal searches](REFERENCE.md#profiling-metal-searches) to time a different workload.

## About

Hati takes its name from the [Norse wolf that chases the Moon](https://science.nasa.gov/saturn/moons/hati/).

[MIT license](LICENSE) · Copyright © 2026 Matthew Lee
