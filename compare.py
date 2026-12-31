from statistics import median
from time import perf_counter

import numpy as np

from benchmark import workload
from hati import MetalStack

cube, shifts, _, border = workload("cutout", None)
shifts = shifts[:256]
results = {}
for backend in ("cpu", "metal"):
    batch = 128 if backend == "metal" else 32
    engine = MetalStack(cube, backend=backend, batch=batch, interpolation="bilinear")
    reference = engine.peaks(shifts, border=border)
    results[backend] = reference
    times = []
    for _ in range(5):
        start = perf_counter()
        out = engine.peaks(shifts, border=border)
        times.append(perf_counter() - start)
        np.testing.assert_array_equal(out, reference)
    print(backend, engine.batch, median(times), times, flush=True)

a, b = results["cpu"], results["metal"]
np.testing.assert_array_equal(a.x, b.x)
np.testing.assert_array_equal(a.y, b.y)
np.testing.assert_allclose(a.value, b.value, rtol=1e-5, atol=1e-6)
print(
    "Matched all 256 peak locations. Max absolute response difference",
    abs(a.value - b.value).max(),
)
