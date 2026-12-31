import numpy as np
import pytest

from hati import metal_available
from hati.maps import search_map, velocity_map


@pytest.fixture(params=["cpu", "metal"])
def backend(request):
    if request.param == "metal" and not metal_available():
        pytest.skip("Metal unavailable")
    return request.param


def test_brute_force(backend):
    rng = np.random.default_rng(3)
    b = rng.uniform(0.25, 2, (5, 8, 13)).astype("f4")
    b[:, 1:4, 4:9] = 0
    a = rng.standard_normal(b.shape).astype("f4") * b
    p = rng.uniform(-4, 4, (11, 5, 2))
    result = search_map(a, b, p, full_weight=6, backend=backend)
    for y, x in np.ndindex(a.shape[1:]):
        expected = (-np.inf, -1, 0, 0)
        for k, path in enumerate(np.rint(p).astype(int)):
            total = mass = 0.0
            for j, (dx, dy) in enumerate(path):
                if 0 <= x + dx < 13 and 0 <= y + dy < 8:
                    total += float(a[j, y + dy, x + dx])
                    mass += float(b[j, y + dy, x + dx])
            if mass > 2.4 and total / np.sqrt(mass) > expected[0]:
                expected = (total / np.sqrt(mass), k, total / mass, mass / 6)
        actual = [
            z[y, x] for z in (result.snr, result.index, result.flux, result.coverage)
        ]
        np.testing.assert_allclose(actual, expected, atol=2e-6)
    with pytest.raises(ValueError):
        _ = result.velocity


def test_two_movers_and_missing(backend):
    data = np.ma.zeros((5, 12, 23))
    data.mask = np.zeros_like(data.data, bool)
    data.mask[:, :, 0:4] = True
    for t in range(5):
        data[t, 4, 5 + t] = 4
        data[t, 6, 18 - t] = 7
    data[1, 4, 6] = np.nan
    r = velocity_map(data, [[1, 0], [-1, 0]], weights=[2, 1, 1, 1, 1], backend=backend)
    np.testing.assert_array_equal(r.velocity[[4, 6], [7, 16]], [[1, 0], [-1, 0]])
    np.testing.assert_allclose(r.snr[4, 7], 4 * np.sqrt(5), rtol=1e-6)
    assert r.flux[6, 16] == 7
    assert r.index[0, 0] == -1 and np.isnan(r.velocity[0, 0]).all()


def test_batch_boundary_and_ties(backend):
    data = np.full((2, 3, 8), -2.0)
    data[:, :, 3] = 5
    paths = np.zeros((514, 2, 2))
    paths[:512, :, 0] = 0.5
    paths[512:, :, 0] = 1.5
    r = search_map(data, np.ones_like(data), paths, full_weight=2, backend=backend)
    assert r.index[0, 1] == 512 and r.index[0, 3] == 0 and r.index[0, 0] == 0
    assert r.snr[0, 0] < 0


def test_strict_cut(backend):
    weights = np.array([[[0, 2, 3]]])
    r = search_map(weights, weights, [[[0, 0]]], full_weight=5, backend=backend)
    np.testing.assert_array_equal(r.index, [[-1, -1, 0]])
    assert np.isneginf(r.snr[0, 1]) and r.coverage[0, 1] == 0


def test_validation():
    a = np.ones((2, 3, 4))
    for bad in [a * -1, a * 0, a * np.nan, a[:1]]:
        with pytest.raises(ValueError):
            search_map(a, bad, np.zeros((1, 2, 2)), full_weight=1)
    with pytest.raises(ValueError):
        velocity_map(a, [[1, 2]], times=[1, 1])


@pytest.mark.parametrize("weight", [0.1, 1.0, 3.4])
def test_uniform_weights_count_frames_and_preserve_units(backend, weight):
    data = np.full((20, 1, 3), 2.0, dtype="f4")
    for x, count in enumerate((7, 8, 9)):
        data[count:, 0, x] = np.nan
    result = velocity_map(data, [[0, 0]], weights=np.full(20, weight), backend=backend)
    np.testing.assert_array_equal(result.index, [[-1, -1, 0]])
    assert result.coverage[0, 2] == pytest.approx(9 / 20)
    assert result.flux[0, 2] == pytest.approx(2)
    assert result.snr[0, 2] == pytest.approx(2 * np.sqrt(9 * weight))
