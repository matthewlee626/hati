import numpy as np
import pytest

from hati.validation import check_tracks, match_injections


def test_controls():
    t = np.array([0, -1, 1, 2, -2])
    p = np.c_[t, t * 0]
    cube = np.ma.zeros((5, 10, 20))
    xy = np.array([[4, 4], [12, 5]])
    for x, y in xy:
        cube[np.arange(5), y, x + t] = np.where(t <= 0, 8, 4)
    args = cube, xy, np.stack([p, p])
    scores = check_tracks(*args, times=t, shuffles=21)
    np.testing.assert_allclose(scores.first, 8 * np.sqrt(3))
    np.testing.assert_allclose(scores.last, 4 * np.sqrt(2))
    np.testing.assert_allclose(scores.predicted, 32 / np.sqrt(5))
    np.testing.assert_allclose(scores.fixed, 8 / np.sqrt(5))
    np.testing.assert_allclose(scores.reversed, scores.fixed)
    np.testing.assert_equal(
        scores.shuffled, check_tracks(*args, times=t, shuffles=21).shuffled
    )
    assert scores.shuffled.shape == (2, 21)


def test_weighted_missing():
    cube = np.ma.ones((5, 4, 4))
    cube[0, 0, 0] = np.ma.masked
    cube[1, 0, 0] = np.nan
    path = np.zeros((1, 5, 2))
    path[0, 2, 1] = -1
    args = cube, [[0, 0]], path
    assert np.isnan(check_tracks(*args).predicted[0])
    result = check_tracks(*args, weights=[1, 1, 1, 2, 3], shuffles=0)
    assert np.isnan(result.first[0])
    assert result.predicted[0] == pytest.approx(np.sqrt(5))
    assert result.shuffled.shape == (1, 0)
    with pytest.raises(ValueError):
        check_tracks(*args, times=[0] * 5)
    assert not check_tracks(cube, np.empty((0, 2)), np.empty((0, 5, 2))).predicted.size


def test_one_to_one():
    positions = [[1, 2], [1.1, 2], [8, 2]]
    peaks = [[8, 2], [1.1, 2]]
    assert match_injections(positions, peaks, radius=0.5).tolist() == [-1, 1, 0]
    assert match_injections(
        positions, peaks, radius=0.5, baseline=[[8, 2]]
    ).tolist() == [-1, 1, -1]
    assert match_injections(
        positions,
        peaks,
        radius=0.5,
        planted_velocity=[[1, 1]] * 3,
        found_velocity=[[1, 1], [0, 0]],
        velocity_radius=0.4,
    ).tolist() == [-1, -1, 0]
    assert match_injections(positions, np.empty((0, 2)), radius=1).tolist() == [-1] * 3
    with pytest.raises(ValueError):
        match_injections(positions, peaks, radius=3, velocity_radius=1)


def test_half_pixel_offsets_round_before_translation():
    cube = np.zeros((4, 5, 5))
    cube[:, 1, 1] = 3
    r = check_tracks(cube, [[1, 1]], np.full((1, 4, 2), 0.5))
    assert r.predicted[0] == 6


def test_seeded_controls_respect_time_order():
    t = np.arange(5)
    path = np.array([np.c_[t - 2, t * 0]])
    cube = np.zeros((5, 9, 9))
    cube[t, 4, t + 2] = t + 1
    a = check_tracks(cube, [[4, 4]], path, times=t, shuffles=5)
    b = check_tracks(cube[::-1], [[4, 4]], path[:, ::-1], times=t[::-1], shuffles=5)
    np.testing.assert_array_equal(a.shuffled, b.shuffled)


@pytest.mark.parametrize("count", [7, 8, 9])
def test_uniform_coverage_is_strict(count):
    cube = np.full((20, 3, 3), 2.0)
    cube[count:] = np.nan
    checks = check_tracks(cube, [[1, 1]], np.zeros((1, 20, 2)), weights=[0.1] * 20)
    if count <= 8:
        assert np.isnan(checks.predicted[0])
    else:
        assert checks.predicted[0] == pytest.approx(2 * np.sqrt(0.9))
