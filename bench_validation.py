"""Time sparse candidate controls and recovery matching on CPU."""

from time import perf_counter

import numpy as np

from hati.validation import check_tracks, match_injections

if __name__ == "__main__":
    rng = np.random.default_rng(50)
    cube = rng.standard_normal((32, 257, 257), dtype="f4")
    xy = rng.integers(24, 233, (300, 2))
    paths = rng.normal(size=(300, 1, 2)) * np.linspace(-6, 6, 32)[:, None]
    found = np.vstack([xy, rng.random((700, 2)) * 256])
    for name, fn in [
        ("32 shuffles", lambda: check_tracks(cube, xy, paths, shuffles=32)),
        ("match", lambda: match_injections(xy, found, radius=1)),
    ]:
        elapsed = []
        for _ in range(8):
            t = perf_counter()
            result = fn()
            elapsed.append(1000 * (perf_counter() - t))
        if name == "match":
            assert (result >= 0).all() and np.unique(result).size == 300
        else:
            assert np.isfinite(result.predicted).all()
        print(name, "median ms", np.median(elapsed[1:]))
