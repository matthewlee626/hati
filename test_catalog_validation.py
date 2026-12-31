import numpy as np
import pytest

from hati import metal_available
from hati.validation import check_tracks

# Companion modules arrive in separate PRs. Run these tests together when present.
velocity_map = pytest.importorskip("hati.maps").velocity_map
find_candidates = pytest.importorskip("hati.detection").find_candidates

backends = ["cpu", "metal"] if metal_available() else ["cpu"]


@pytest.mark.parametrize("backend", backends)
@pytest.mark.parametrize("n", [20, 60])
def test_strict_coverage_shared_by_catalog_and_checks(backend, n):
    cube = np.zeros((n, 5, 5), "f4")
    cube[:, 2, 2] = 20
    cube[2 * n // 5 :] = np.nan
    weights = np.full(n, 0.1)
    field = velocity_map(cube, [[0, 0]], weights=weights, backend=backend)
    cat = find_candidates(field, threshold=5)
    checks = check_tracks(cube, [[2, 2]], np.zeros((1, n, 2)), weights=weights)
    assert (len(cat), bool(np.isfinite(checks.predicted[0]))) == (0, False)


def test_equal_weights_at_coverage_boundary():
    for n in range(5, 101, 5):
        a = np.ones((n, 3, 3), "f4")
        a[2 * n // 5 :] = np.nan
        for w in [0.1, 0.2, 0.3, 0.7, 1.0, 1.3, 3.0]:
            weights = np.full(n, w)
            fld = velocity_map(a, [[0, 0]], weights=weights, backend="cpu")
            check = check_tracks(
                a, [[1, 1]], np.zeros((1, n, 2)), weights=weights, shuffles=0
            )
            assert fld.index[1, 1] == -1, (n, w)
            assert np.isnan(check.predicted[0]), (n, w)


@pytest.mark.parametrize("backend", backends)
def test_scores_after_weight_scaling(backend):
    rng = np.random.default_rng(71)
    cube = rng.standard_normal((20, 11, 12), dtype="f4")
    cube[rng.random(cube.shape) < 0.45] = np.nan
    y, x = np.indices(cube.shape[1:]).reshape(2, -1)
    pts = np.c_[x, y]
    for weights in (np.full(20, 0.1), np.full(20, 3.4), np.arange(1, 21) / 10):
        field = velocity_map(cube, [[0, 0]], weights=weights, backend=backend)
        checks = check_tracks(
            cube, pts, np.zeros((len(pts), 20, 2)), weights=weights, shuffles=0
        )
        good = field.index[y, x] >= 0
        np.testing.assert_array_equal(good, np.isfinite(checks.predicted))
        np.testing.assert_allclose(
            field.snr[y[good], x[good]], checks.predicted[good], atol=2e-6
        )
