"""Time the full peak catalog and verify it against SciPy."""

from time import perf_counter

import numpy as np
from scipy.ndimage import maximum_filter

from hati.detection import find_candidates

if __name__ == "__main__":
    a = np.random.default_rng(6).standard_normal((2044, 2044), dtype="f4")
    a[::101, ::107] = 7
    for threshold in (4.5, 2):
        y, x = np.where((a == maximum_filter(a, size=7)) & (a >= threshold))
        elapsed = []
        for _ in range(8):
            t = perf_counter()
            result = find_candidates(a, threshold=threshold)
            elapsed.append((perf_counter() - t) * 1000)
            assert set(zip(result["y"], result["x"])) == set(zip(y, x))
        print(len(result), "peaks, median ms", np.median(elapsed[1:]))
