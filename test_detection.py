from types import SimpleNamespace

import numpy as np
import pytest
from scipy.ndimage import maximum_filter

from hati.detection import find_candidates


def test_shared_motion():
    a = np.zeros((15, 24))
    a[6, 8], a[8, 18], a[6, 9] = 9, 11, 6
    m = SimpleNamespace(
        snr=a,
        index=np.zeros_like(a, int),
        velocities=np.array([[0.2, -0.5]]),
        flux=a / 2,
        coverage=np.ones_like(a),
    )
    out = find_candidates(m, threshold=5)
    assert out["x"].tolist() == [18, 8]
    assert out["y"].tolist() == [8, 6]
    assert out["vx"].tolist() == [0.2, 0.2]
    assert out["vy"].tolist() == [-0.5, -0.5]
    assert out["flux"].tolist() == [5.5, 4.5]
    m.velocities = None
    assert np.isnan(find_candidates(m, threshold=5)["vx"]).all()


@pytest.mark.parametrize("threshold", [0, 3.2])
@pytest.mark.parametrize("fallback", [True, False])
def test_matches_scipy(threshold, fallback, monkeypatch):
    import sys

    if fallback:
        monkeypatch.setitem(sys.modules, "scipy.ndimage", None)
    a = np.random.default_rng(18).standard_normal((89, 123))
    a[5, 5:8] = 7
    a[1, 1] = np.inf
    a[7, 17] = np.nan
    clean = np.where(np.isfinite(a), a, -np.inf)
    y, x = np.where((clean == maximum_filter(clean, size=7)) & (clean >= threshold))
    order = np.argsort(-clean[y, x], kind="stable")
    cat = find_candidates(a, threshold=threshold)
    np.testing.assert_array_equal(cat["x"], x[order])
    np.testing.assert_array_equal(cat["y"], y[order])


def test_uncertainty_circle():
    a = np.ma.zeros((11, 13), dtype=int)
    a[5, 8:11] = [6, 7, 10]
    a[5, 9] = np.ma.masked
    cat = find_candidates(a, threshold=6, center=(6, 5), search_radius=3)
    assert cat.tolist() == [(8, 5, 6)]
    assert not len(find_candidates(a, threshold=5, border=6))
    assert not len(find_candidates(a, threshold=11))
    for kw in [
        {"radius": -1},
        {"center": [1, 2]},
        {"search_radius": -2, "center": (1, 2)},
        {"border": 0.5},
    ]:
        with pytest.raises(ValueError):
            find_candidates(a, threshold=1, **kw)
