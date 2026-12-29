"""Run with Python 3.11+ and jovian-metal. Use --plot with matplotlib for the README figure."""

import sys

import numpy as np

from jovian_metal import MetalStack, linear_offsets, search, velocity_grid


def simulate():
    rng = np.random.default_rng(564)
    y, x = np.mgrid[-24:25, -24:25]
    cube = rng.normal(size=(16, 49, 49))
    for frame, (dx, dy) in zip(cube, np.linspace([-12, 6], [12, -6], 16)):
        frame += 2 * np.exp(-((x - dx) ** 2 + (y - dy) ** 2) / 2)
    return cube


def plot(cube, engine, path):
    import matplotlib.pyplot as plt

    single = MetalStack(cube[:1]).stack(np.zeros((1, 1, 2)))[0]
    fixed, moving = engine.stack(np.stack([np.zeros_like(path), path]))
    fig = plt.figure(figsize=(10.2, 4.28), facecolor="#11161b")
    titles = ["One exposure", "Fixed sky", "Best motion"]
    captions = [
        "Frame 1 of 16",
        "16 frames  /  no shift",
        "16 frames  /  Δx +24, Δy −12 px",
    ]
    for i, field in enumerate((single, fixed, moving)):
        left = 0.021 + i * 0.323
        ax = fig.add_axes([left, 0.138, 0.312, 0.312 * 10.2 / 4.28])
        ax.imshow(field, cmap="gray", vmin=-0.57, vmax=1.68, interpolation="nearest")
        ax.set_axis_off()
        x, y = (12, 30) if i == 0 else (24, 24)
        for sign in (-1, 1):
            a = sign * np.array([5.4, 8.4])
            ax.plot(x + a, [y, y], lw=1, color="#ffc06c")
            ax.plot([x, x], y + a, lw=1, color="#ffc06c")
        fig.text(left, 0.922, titles[i], color="#f6f7f9", fontsize=13, weight="normal")
        fig.text(left, 0.058, captions[i], color="#c2ccd6", fontsize=10.4)
    fig.savefig("recovery.png", dpi=150)


if __name__ == "__main__":
    cube = simulate()
    # A unit time span makes the velocities total displacements in pixels.
    time = np.linspace(0, 1, len(cube))
    grid = velocity_grid(range(-36, 37, 6), range(-36, 37, 6))
    best = search(cube, grid, times=time, border=6)
    print(f"{best.backend} | {len(grid)} paths | x={best.xy[0]}, y={best.xy[1]}")
    print("Displacement in pixels", best.velocity)
    assert best.xy == (24, 24)
    np.testing.assert_array_equal(best.velocity, [24, -12])
    if "--plot" in sys.argv:
        plot(cube, MetalStack(cube), linear_offsets(time, best.velocity))
