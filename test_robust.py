import numpy as np
import pytest

from hati import metal_available
from hati.robust import robust_stack


@pytest.fixture(params=["cpu", "metal"])
def backend(request):
    if request.param == "metal" and not metal_available():
        pytest.skip("Metal unavailable")
    return request.param


def test_drop_max(backend):
    a = np.ma.array(np.zeros((4, 3, 5)), mask=False)
    a[:, 1, 2] = [3, 4, 4, 1]
    a.mask[0, 1, 2] = True
    a[1, 0, 1] = np.nan
    result = robust_stack(
        a, np.zeros((4, 2)), method="drop_max", weights=[1, 2, 3, 4], backend=backend
    )
    assert result.mean[1, 2] == pytest.approx(16 / 7)
    assert result.used[1, 2] == result.used[0, 1] == 2
    assert (result.rejected == 1).all()


def test_moving_and_edges(backend):
    a = np.zeros((16, 7, 26))
    p = np.c_[np.arange(16), np.zeros(16)]
    a[np.arange(16), 2, np.arange(16) + 1] = 5
    a[5, 2, 6] = 100
    a[10, 2, 11] = -8
    wt = np.ones_like(a)
    wt[1, 2, 2] = 0
    r = robust_stack(a, p, weights=wt, backend=backend, min_count=5)
    assert r.mean[2, 1] == 5 and r.used[2, 1] == 13 and r.rejected[2, 1] == 2
    assert np.isnan(r.mean[2, -1]) and r.used[2, -1] == 1
    assert not r.rejected[2, -1]


@pytest.mark.parametrize("method", ["sigma_clip", "drop_max"])
def test_scalar_reference(method, backend):
    rng = np.random.default_rng(10)
    a = rng.normal(size=(24, 6, 8))
    a[1, 4:] = 80
    w = rng.random(a.shape)
    w[:, 1, 2] = 0
    r = robust_stack(
        a, np.zeros((len(a), 2)), weights=w, backend=backend, method=method
    )
    for y, x in np.ndindex(a.shape[1:]):
        z = a[:, y, x]
        keep = w[:, y, x] > 0
        if not keep.any():
            assert np.isnan(r.mean[y, x]) and r.rejected[y, x] == 0
            continue
        if method == "sigma_clip":
            for _ in range(3):
                keep &= abs(z - z[keep].mean()) <= 3 * z[keep].std()
        else:
            keep[z.argmax()] = False
        assert r.used[y, x] == keep.sum()
        assert r.mean[y, x] == pytest.approx(
            np.average(z[keep], weights=w[keep, y, x]), abs=1e-6
        )


def test_invalid():
    for kw in [
        {"method": "none"},
        {"weights": [-1, 1]},
        {"sigma": 0},
        {"iterations": -1},
        {"min_count": 0},
    ]:
        with pytest.raises(ValueError):
            robust_stack(np.ones((2, 3, 4)), np.zeros((2, 2)), **kw)


@pytest.mark.parametrize("method", ["drop_max", "sigma_clip"])
def test_robust_weight_scale(backend, method):
    cube = np.full((5, 3, 3), 100, dtype="f4")
    result = robust_stack(
        cube, np.zeros((5, 2)), method=method, weights=[1e36] * 5, backend=backend
    )
    np.testing.assert_allclose(result.mean, 100, rtol=1e-6)


def test_unsupported_weight_range():
    with pytest.raises(ValueError, match="Weight range"):
        robust_stack(np.ones((2, 2, 2)), np.zeros((2, 2)), weights=[1e-25, 1e25])
