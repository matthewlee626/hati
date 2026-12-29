"""Measure steady-state MetalStack.peaks throughput on a prepared image cube."""

import argparse
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np

from jovian_metal import MetalStack


def workload(case, path):
    rng = np.random.default_rng(564)
    if case == "ccd":
        shape, batch, border = (60, 2306, 1024), 6, 120
        # The CCD 20 survey grid, in binned pixels over a 3.095-hour visit.
        speed, angle = np.meshgrid(np.arange(85, 126, 2), np.arange(20, 31, 2))
        theta = np.deg2rad(angle.ravel())
        motion = np.column_stack([np.cos(theta), -np.sin(theta)])
        motion *= speed.reshape(-1, 1) * 3.095 / 2
    else:
        shape, batch, border = (16, 81, 81), 128, 12
        motion = rng.uniform(-20, 20, size=(8192, 2))
    time = np.linspace(-0.5, 0.5, shape[0])
    shifts = motion[:, None, :] * time[None, :, None]
    if path is None:
        cube = rng.standard_normal(shape, dtype=np.float32)
    elif path.suffix == ".npz":
        with np.load(path) as data:
            cube = data["cube"]
    else:
        cube = np.load(path, mmap_mode="r")
    if cube.shape != shape:
        raise ValueError(f"Expected {shape} for {case}, got {cube.shape}")
    return cube, shifts, batch, border


def measure(cube, shifts, batch, border, interpolation, repeats):
    engine = MetalStack(cube, backend="metal", interpolation=interpolation, batch=batch)
    print(f"{interpolation} batch size requested {batch}, effective {engine.batch}")
    reference = engine.peaks(shifts, border=border)
    if not np.isfinite(reference.value).all():
        raise ValueError("Some trials have no supported peak")
    times = []
    for _ in range(repeats):
        start = perf_counter()
        result = engine.peaks(shifts, border=border)
        times.append(perf_counter() - start)
        np.testing.assert_array_equal(result, reference)
    seconds = median(times)
    rate = len(shifts) / seconds
    print(
        f"{interpolation}: {seconds:.4f} s median, {rate:,.1f} motions/s, "
        f"{rate * cube.shape[1] * cube.shape[2] / 1e6:.1f} M output pixels/s"
    )
    print("  seconds:", " ".join(f"{t:.4f}" for t in times), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=["cutout", "ccd"])
    parser.add_argument(
        "--cube", type=Path, help="Optional .npy or .npz with key 'cube'"
    )
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    cube, shifts, batch, border = workload(args.case, args.cube)
    print(f"{cube.shape}, {len(shifts)} motions, border {border}")
    for mode in ("bilinear", "nearest"):
        measure(cube, shifts, batch, border, mode, args.repeats)


if __name__ == "__main__":
    main()
