from math import erf, sqrt

import numpy as np
import pytest

from hati import linear_offsets, shift_and_stack
from hati.simulation import inject_source


def test_integrated_flux_and_subpixel_centroids():
    cube = np.zeros((2, 49, 51), dtype=int)
    offsets = np.array([[0, 0], [0.35, -1.7]])
    model = inject_source(
        cube, offsets, [10, 15], sigma=[1, 1.2], trail=[[0, 0], [6, 1]]
    )
    assert model[0, 24, 25] == pytest.approx(10 * erf(0.5 / sqrt(2)) ** 2)
    assert not cube.any()
    np.testing.assert_allclose(model.sum(axis=(1, 2)), [10, 15], atol=1e-7)
    yy, xx = np.indices(model.shape[1:])
    for im, xy in zip(model, offsets + [25, 24], strict=True):
        np.testing.assert_allclose(
            [np.average(x, weights=im) for x in [xx, yy]], xy, atol=1e-6
        )
    assert model[1, 22, 22] > model[1, 19, 25]


def test_off_detector_and_masked():
    source = np.zeros((2, 31, 31), dtype="f4")
    cube = np.ma.array(source, mask=False, copy=True)
    cube.mask[1, 15, 0] = True
    cube[1, 16, 0] = np.nan
    out = inject_source(cube, [[0, 0], [0, 0]], 1, sigma=1, xy=(-0.5, 15))
    assert out[0].sum() == pytest.approx(0.5)
    assert out.mask[1, 15, 0] and np.isnan(out[1, 16, 0])
    assert np.nansum(out[1]) < 0.5
    assert not inject_source(source, [[200, 0], [0, -100]], 1, sigma=1).any()


def test_recover_trailing_source():
    cube = np.random.default_rng(530).normal(size=(16, 51, 51)).astype("f4")
    path = linear_offsets(np.arange(16), [1.2, -0.7])
    planted = inject_source(cube, path, 35, sigma=1.1, trail=(0.8, -0.4))
    image = shift_and_stack(planted, path)
    assert np.unravel_index(np.nanargmax(image), image.shape) == (25, 25)
    control = shift_and_stack(planted, -path)
    assert image[25, 25] > 3 * control[25, 25]


@pytest.mark.parametrize(
    "kw",
    [
        dict(flux=-1),
        dict(sigma=0),
        dict(trail=[1]),
        dict(xy=np.nan),
        dict(flux=[1, 2, 3]),
        dict(offsets=[[0, 0]]),
        dict(trail=(1e5, 0)),
    ],
)
def test_invalid_injections(kw):
    with pytest.raises(ValueError):
        inject_source(
            np.zeros((2, 5, 5)),
            **(dict(offsets=[[0, 0], [0, 0]], flux=1, sigma=1) | kw),
        )
