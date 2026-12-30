import numpy as np
import pytest

from hati import (
    MetalStack,
    linear_offsets,
    metal_available,
    search,
    shift_and_stack,
    velocity_grid,
)
from hati.cli import _parser, run


@pytest.fixture(params=["cpu", "metal"])
def backend(request):
    if request.param == "metal" and not metal_available():
        pytest.skip("Metal unavailable")
    return request.param


def test_irregular_motion(backend):
    t = np.array([1, 0, 3, 4, 6])
    v = np.array([2, -1])
    path = linear_offsets(t, v)
    np.testing.assert_array_equal(path, (t - 3)[:, None] * v)
    cube = np.zeros((len(t), 23, 25))
    for frame, (dx, dy) in zip(cube, path.astype(int), strict=True):
        frame[11 + dy, 12 + dx] = 5
    velocities = velocity_grid(np.arange(-3, 4), np.arange(-2, 3))
    result = search(
        cube, velocities, times=t, sigma=0, backend=backend, batch=4, border=4
    )
    assert result.backend == backend and result.xy == (12, 11)
    assert result.image[11, 12] == pytest.approx(5)
    np.testing.assert_array_equal(result.velocity, v)
    for kw in [{"offsets": path}, {"velocity": v, "times": t}]:
        image = shift_and_stack(cube, **kw, backend=backend, tile_size=8)
        np.testing.assert_allclose(image, result.image, atol=1e-5)
    assert shift_and_stack(
        cube, velocity=v, times=t, reference_time=0, backend=backend
    )[14, 6] == pytest.approx(5)


def test_coadd_preserves_units(backend):
    data = np.arange(3 * 9 * 11).reshape(3, 9, 11)
    mask = np.zeros_like(data, bool)
    mask[:, 2:6, 4:9] = True
    path = np.array([[0.3, 0], [0, 0], [-0.3, -1]])
    engine = MetalStack(data, weights=[1, 2, 3], mask=mask, backend=backend)
    out = engine.coadd(path)
    assert np.isnan(out[3, 6])
    np.testing.assert_allclose(
        out, engine.statistics(path[None]).mean[0], rtol=1e-5, atol=1e-5
    )
    np.testing.assert_allclose(
        shift_and_stack(data, np.zeros((3, 2)), backend=backend, weights=[1, 2, 3]),
        np.average(data, axis=0, weights=[1, 2, 3]),
        rtol=1e-6,
    )


def test_input_errors():
    data = np.ones((3, 7, 7))
    assert linear_offsets([0, 1, 2], [[1, 0], [0, 2]]).shape == (2, 3, 2)
    for kwargs in [
        {},
        {"offsets": [(0, 0)] * 3, "velocity": (0, 0)},
        {"velocity": (0, 0), "times": [0]},
        {"offsets": np.ma.array(np.zeros((3, 2)), mask=True)},
        {"velocity": (np.nan, 1)},
    ]:
        with pytest.raises(ValueError):
            shift_and_stack(data, **kwargs)
    with pytest.raises(ValueError, match="coverage"):
        search(data, [[1, 2]], mask=True)
    with pytest.raises(ValueError, match="distinct"):
        search(data, [[1, 2]], times=[1, 1, 1])


def test_npy_cli(tmp_path):
    cube = np.zeros((3, 9, 9))
    for i in range(3):
        cube[i, 4, 3 + i] = 10
    np.save(tmp_path / "in.npy", cube)
    np.savetxt(tmp_path / "trials.csv", [[0, 0], [1, 0]], delimiter=",")
    args = _parser().parse_args(
        [
            str(tmp_path / "in.npy"),
            "--velocities",
            str(tmp_path / "trials.csv"),
            "-o",
            str(tmp_path / "out.npy"),
            "--sigma",
            "0",
        ]
    )
    run(args)
    assert np.load(args.output)[4, 4] == pytest.approx(10)
    with pytest.raises(ValueError, match="already exists"):
        run(args)


def test_search_across_batch_boundary(backend):
    rng = np.random.default_rng(991)
    cube = rng.normal(size=(8, 35, 39)).astype("f4")
    rates = rng.uniform(-1, 1, size=(133, 2))
    rates[-1] = rates[0]
    auto = search(cube, rates, backend=backend, border=10)
    small = search(cube, rates, backend=backend, border=10, batch=4)
    assert auto.index == small.index
    np.testing.assert_array_equal(auto.peaks, small.peaks)
    np.testing.assert_array_equal(auto.image, small.image)
