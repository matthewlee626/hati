"""Compare CPU and Metal motion maps on the same seeded input."""

from time import perf_counter

import numpy as np

from hati import metal_available, velocity_grid
from hati.maps import velocity_map

if __name__ == "__main__":
    cube = np.random.default_rng(10).standard_normal((16, 256, 256), dtype="f4")
    rates = np.linspace(-2, 2, 21)
    grid = velocity_grid(rates, rates)
    reference = None
    for backend in ["cpu", "metal"] if metal_available() else ["cpu"]:
        elapsed = []
        for i in range(4):
            t = perf_counter()
            result = velocity_map(cube, grid, backend=backend)
            elapsed.append((perf_counter() - t) * 1000)
            if reference is None:
                reference = result
            np.testing.assert_array_equal(result.index, reference.index)
            np.testing.assert_allclose(result.snr, reference.snr, atol=2e-6)
        print(backend, "median ms", np.median(elapsed[1:]))
