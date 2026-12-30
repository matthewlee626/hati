"""Time both rejection methods on a shifted cube with planted outliers."""

from time import perf_counter

import numpy as np

from hati import metal_available
from hati.robust import robust_stack

if __name__ == "__main__":
    rng = np.random.default_rng(184)
    cube = rng.normal(size=(32, 257, 257)).astype("f4")
    cube[1, ::10, ::10] += 100
    path = rng.integers(-9, 10, (32, 2))
    for method in ["drop_max", "sigma_clip"]:
        ref = None
        for backend in ["cpu", "metal"] if metal_available() else ["cpu"]:
            elapsed = []
            for _ in range(6):
                t = perf_counter()
                result = robust_stack(cube, path, method=method, backend=backend)
                elapsed.append(1000 * (perf_counter() - t))
            if ref is None:
                ref = result
            print(
                method,
                backend,
                "median ms",
                np.median(elapsed[1:]),
                "different counts",
                np.count_nonzero(ref.used != result.used),
            )
            same = ref.used == result.used
            np.testing.assert_allclose(ref.mean[same], result.mean[same], atol=2e-6)
