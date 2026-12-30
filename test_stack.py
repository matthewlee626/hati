"""Reference, scientific and API checks. GPU cases skip without a Metal device."""

import numpy as np
import pytest
from hati import MetalStack
from scipy.ndimage import gaussian_filter, map_coordinates


@pytest.fixture(params=["cpu", "metal"])
def backend(request):
    if request.param == "metal":
        metal = pytest.importorskip("Metal")
        if metal.MTLCreateSystemDefaultDevice() is None:
            pytest.skip("No Metal GPU")
    return request.param


def reference(image, shifts, weights, valid, sigma):
    """Independent SciPy implementation using zero-extended bilinear sampling."""
    y, x = np.indices(image.shape[1:])
    total, support, coverage = np.zeros((3, *x.shape))
    for frame, (dx, dy), weight, ok in zip(image, shifts, weights, valid, strict=True):
        coords = [y + dy, x + dx]

        def sample(a, coords=coords):
            return map_coordinates(
                a.astype(float), coords, order=1, mode="grid-constant"
            )

        total += weight * sample(np.where(ok, frame, 0.0))
        good = sample(ok)
        support += weight * good
        coverage += good

    def smooth(a):
        return gaussian_filter(a, sigma, mode="constant")

    gain = smooth(support)
    return np.divide(
        smooth(total), gain, out=np.zeros_like(gain), where=gain > 0
    ), coverage / len(image)


@pytest.mark.parametrize("mode", ["bilinear", "nearest"])
@pytest.mark.parametrize("sigma", [0.0, 1.05, 1.65])
def test_independent_reference(backend, mode, sigma):
    rng = np.random.default_rng(43)
    cube = rng.normal(size=(7, 22, 25)).astype("f4")
    valid = rng.random(cube.shape) > 0.07
    offsets = rng.uniform(-4, 4, (3, len(cube), 2)).astype("f4")
    weights = np.linspace(0.5, 1.7, len(cube))
    engine = MetalStack(
        cube,
        batch=2,
        mask=~valid,
        weights=weights,
        backend=backend,
        interpolation=mode,
        min_coverage=0.51,
        sigma=sigma,
    )
    fields = engine.stack(offsets)
    for field, trial in zip(fields, offsets, strict=True):
        mean, cov = reference(
            cube, trial if mode == "bilinear" else trial.round(), weights, valid, sigma
        )
        mean[cov < 0.51] = 0
        np.testing.assert_allclose(
            field, mean * weights.sum() / np.linalg.norm(weights), atol=3e-6
        )


def test_variance_from_impulses(backend):
    # Reconstruct the complete measurement matrix from unit pixel impulses.
    # Squaring its entries captures covariance from overlapping interpolation taps.
    rng = np.random.default_rng(14)
    image = rng.normal(size=(2, 5, 6))
    mask = rng.random(image.shape) < 0.1
    variances = rng.uniform(0.3, 2, image.shape)
    shifts = np.array([[0.25, -0.75], [-1.125, 0.375]])
    weights = np.array([1.0, 0.6])
    mean, coverage = reference(image, shifts, weights, ~mask, 0.9)
    var = np.zeros_like(mean)
    for idx in np.ndindex(image.shape):
        delta = np.zeros_like(image)
        delta[idx] = 1
        impulse, _ = reference(delta, shifts, weights, ~mask, 0.9)
        var += variances[idx] * impulse**2
    engine = MetalStack(
        image,
        weights=weights,
        sigma=0.9,
        mask=mask,
        variance=variances,
        backend=backend,
        min_coverage=0.3,
    )
    result = engine.statistics(shifts[None])
    good = coverage >= 0.3
    np.testing.assert_allclose(result.coverage[0], coverage, atol=2e-6)
    np.testing.assert_allclose(result.mean[0, good], mean[good], atol=1e-6)
    np.testing.assert_allclose(result.variance[0, good], var[good], atol=1e-6)
    assert np.isnan(result.snr[0, ~good]).all()


def test_white_noise(backend):
    cube = np.random.default_rng(31).normal(size=(6, 256, 256))
    engine = MetalStack(cube, backend=backend)
    stats = engine.statistics(
        np.broadcast_to(np.array([0.0, 0.25, 0.5])[:, None, None], (3, 6, 2))
    )
    assert stats.variance[2, 50, 50] < stats.variance[0, 50, 50]
    np.testing.assert_allclose(stats.snr[:, 6:-6, 6:-6].std(axis=(1, 2)), 1, atol=0.04)


def test_masked_hot_pixel_and_invalid_values(backend):
    cube = np.ma.array(np.zeros((8, 13, 15)), mask=False)
    cube.data[0, 6, 7] = 1e4
    cube.mask[0, 6, 7] = True
    cube[1, 6, 7] = np.nan
    cube[2, 6, 7] = np.inf
    cube[3, 6, 7] = 1e5
    variance = np.ones(cube.shape)
    variance[3, 6, 7] = np.nan
    g = MetalStack(cube, backend=backend, variance=variance)
    shifts = np.zeros((1, 8, 2))
    assert np.all(g.stack(shifts) == 0)
    out = g.statistics(shifts)
    assert out.coverage[0, 6, 7] == 0.5
    assert np.isnan(out.mean[0, 6, 7])
    assert np.nanmax(np.abs(out.snr)) == 0


@pytest.mark.parametrize("weight", [1.0, 1e-21, 1e20])
def test_edges_and_weight_scale(backend, weight):
    cube = np.ones((16, 21, 20))
    fields = MetalStack(cube, backend=backend, weights=np.full(16, weight)).stack(
        np.zeros((1, 16, 2))
    )
    np.testing.assert_allclose(fields, 4, atol=2e-6)


def test_owned_batches_tiles_and_prefetch(backend):
    rng = np.random.default_rng(31)
    cube = rng.normal(size=(4, 19, 27)).astype("f4")
    cube[0, 9, 12] = np.nan
    trials = rng.uniform(-2, 2, (5, len(cube), 2))
    engine = MetalStack(cube, backend=backend, batch=2)
    ref = engine.stack(trials)
    saved = engine.stack(trials[:2])
    other = engine.stack(trials[2:4])
    assert not np.shares_memory(saved, other)
    np.testing.assert_array_equal(saved, ref[:2])
    tiled = MetalStack(cube, backend=backend, batch=2, tile_size=12)
    batches = list(tiled.iter_batches(trials, prefetch=True))
    np.testing.assert_allclose(np.concatenate(batches), ref, atol=1e-6)
    for a, b in zip(engine.statistics(trials), tiled.statistics(trials), strict=True):
        np.testing.assert_allclose(a, b, atol=2e-6)


def test_planted_source(backend):
    rng = np.random.default_rng(564)
    y, x = np.mgrid[-24:25, -24:25]
    motion = np.linspace([-12.0, 6.0], [12.0, -6.0], 16)
    cube = rng.normal(size=(16, 49, 49))
    for frame, (dx, dy) in zip(cube, motion, strict=True):
        frame += 2 * np.exp(-((x - dx) ** 2 + (y - dy) ** 2) / 2)
    trials = np.stack([np.zeros_like(motion), motion, -motion])
    g = MetalStack(cube, backend=backend, batch=2)
    scores = g.statistics(trials).snr
    assert np.unravel_index(np.nanargmax(scores), scores.shape) == (1, 24, 24)
    assert scores[1, 24, 24] > 8


def test_validation_and_large_batches():
    cube = np.ones((3, 5, 6))
    for kw in [
        {"min_coverage": 1.2},
        {"interpolation": "unknown"},
        {"batch": 0},
        {"sigma": -1},
        {"weights": [1, 0, 1]},
        {"tile_size": 0},
    ]:
        with pytest.raises(ValueError):
            MetalStack(cube, **kw)
    engine = MetalStack(cube, batch=5, sigma=0)
    with pytest.raises(ValueError):
        engine.stack(np.zeros((2, 2, 2)))
    assert engine.stack(np.zeros((67, 3, 2))).shape == (67, 5, 6)


@pytest.mark.parametrize("sigma,tile", [(1.05, None), (0, None), (1.05, 31)])
def test_peaks_and_no_coverage(backend, sigma, tile):
    cube = np.random.default_rng(22).normal(size=(2, 77, 91)).astype("f4") - 10
    cube[:, 0, 0] = 1e4
    trials = np.array(
        [[[0, 0], [0, 0]], [[0.5, 0.1], [1.2, -0.3]], [[200, 0], [200, 0]]]
    )
    g = MetalStack(cube, backend=backend, batch=2, sigma=sigma, tile_size=tile)
    value, y, x = g.peaks(trials, border=6)
    maps = g.stack(trials)
    for i in (0, 1):
        crop = maps[i, 6:-6, 6:-6]
        assert (y[i] - 6, x[i] - 6) == np.unravel_index(crop.argmax(), crop.shape)
        assert value[i] == crop.max() < 0
    assert np.isnan(value[2]) and y[2] == x[2] == -1
    tied = MetalStack(
        np.full_like(cube, -1.0), backend=backend, sigma=sigma, tile_size=tile
    )
    peak = tied.peaks(trials[:1], border=8)
    assert peak.x[0] == peak.y[0] == 8


def test_interpolation_independent_of_weights(backend):
    cube = np.arange(40).reshape(2, 4, 5)
    shifts = np.array([[[0.5, 0], [0.5, 0]]])
    for weights in (None, [1.0, 1.0]):
        default = MetalStack(cube, backend=backend, weights=weights, sigma=0)
        integer = MetalStack(
            cube, backend=backend, weights=weights, sigma=0, interpolation="nearest"
        )
        assert default.statistics(shifts).mean[0, 0, 0] == 10.5
        assert integer.statistics(shifts).mean[0, 0, 0] == 10.0


def test_frame_limit(backend):
    cube = np.ones((4097, 1, 1))
    assert MetalStack(cube).backend == "cpu"
    if backend == "metal":
        with pytest.raises(ValueError, match="4096"):
            MetalStack(cube, backend=backend)


def test_auto_without_device(monkeypatch):
    import sys

    from hati import metal_available

    monkeypatch.setitem(sys.modules, "Metal", None)
    import hati

    monkeypatch.delattr(hati, "_gpu", raising=False)
    monkeypatch.setitem(sys.modules, "hati._gpu", None)
    assert not metal_available()
    assert MetalStack(np.ones((1, 3, 4))).backend == "cpu"
    with pytest.raises(RuntimeError):
        MetalStack(np.ones((1, 3, 4)), backend="metal")


def test_exact_coverage_cutoff_and_rejected_inputs(backend):
    a = np.ones((20, 4, 5))
    a[:7, 0, 0] = np.nan
    a[:8, 1, 0] = np.nan
    stack = MetalStack(a, backend=backend)
    shifts = np.zeros((1, len(a), 2))
    result = stack.statistics(shifts)
    assert result.mean[0, 0, 0] == pytest.approx(1)
    assert np.isnan(result.mean[0, 1, 0])
    assert stack.stack(shifts)[0, 0, 0] == pytest.approx(np.sqrt(20))
    with pytest.raises(ValueError):
        MetalStack(np.full_like(a, 1e38), backend=backend)
    with pytest.raises(ValueError):
        stack.stack(np.ma.array(shifts, mask=True))
    with pytest.raises(ValueError):
        MetalStack(a, weights=np.ma.array(np.ones(len(a)), mask=True))


@pytest.mark.parametrize("mode", ["nearest", "bilinear"])
@pytest.mark.parametrize("sigma", [0, 1.05, 2.3])
def test_metal_propagation_matches_cpu(monkeypatch, mode, sigma):
    import hati

    if not hati.metal_available():
        pytest.skip("No Metal GPU")
    rng = np.random.default_rng(1401)
    cube = rng.normal(size=(5, 17, 23))
    shifts = rng.uniform(-5, 5, (3, len(cube), 2))
    shifts[0, 0] = [-0.5, 0.125]
    mask = rng.random(cube.shape) < 0.04
    per_frame = np.linspace(1, 2, len(cube))[:, None, None]
    noise = np.ma.array(rng.uniform(0.1, 2, cube.shape).astype("f4"), mask=mask)
    noise[1, 1, 1] = np.nan
    noise[2, 4, 6] = 0
    for v, tile in [(None, None), (per_frame, None), (noise, 11)]:
        kw = {
            "weights": [0.4, 1.0, 2.0, 3.0, 1.1],
            "variance": v,
            "interpolation": mode,
            "min_coverage": 0.31,
            "sigma": sigma,
            "batch": 2,
        }
        ref = MetalStack(cube, backend="cpu", **kw).statistics(shifts)
        engine = MetalStack(cube, backend="metal", tile_size=tile, **kw)
        # The CPU variance implementation must never be called on this path.
        with monkeypatch.context() as ctx:
            ctx.setattr(
                hati, "noise_variance", lambda *a: pytest.fail("CPU variance")
            )
            result = engine.statistics(shifts)
            for x, y in zip(result, ref, strict=True):
                np.testing.assert_allclose(x, y, atol=8e-7, rtol=5e-6)
            np.testing.assert_allclose(result.variance, ref.variance, atol=0, rtol=6e-6)
            assert np.all(result.variance[np.isfinite(result.variance)] > 0)
            # Reusing signal scratch after statistics must not change the result.
            fields = engine.stack(shifts)
            w = np.array(kw["weights"])
            np.testing.assert_allclose(
                fields,
                np.nan_to_num(result.mean) * w.sum() / np.linalg.norm(w),
                atol=1e-6,
            )


@pytest.mark.parametrize("variance", [1e-90, 1, 1e90])
def test_scaled_variance(backend, variance):
    cube = np.ones((4, 1, 5))
    trials = np.zeros((3, len(cube), 2))
    g = MetalStack(cube, backend=backend, sigma=0.0, variance=variance, batch=2)
    blocks = list(g.iter_batches(trials, stats=True, prefetch=True))
    np.testing.assert_allclose(
        np.concatenate([b.variance for b in blocks]), variance / 4, rtol=1e-6, atol=0
    )


@pytest.mark.parametrize("mode", ["nearest", "bilinear"])
@pytest.mark.parametrize("sigma", [0, 1.05, 1.8])
def test_peak_inset_reuses_buffers(backend, mode, sigma):
    # Odd shapes, a fractional track, and a source immediately outside the
    # search area exercise the interpolation and smoothing halos.
    rng = np.random.default_rng(63)
    cube = rng.normal(size=(5, 49, 57)).astype("f4")
    cube[:, 14, 20] += 200
    cube[0, 16, 20] = np.nan
    shifts = rng.uniform(-2, 2, size=(5, 5, 2))
    shifts[0] = 0
    engine = MetalStack(cube, sigma=sigma, interpolation=mode, backend=backend, batch=3)
    maps = engine.stack(shifts)
    for border in [15, 24, 9, 0]:
        peaks = engine.peaks(shifts, border=border)
        inner = maps[:, border : 49 - border, border : 57 - border]
        y, x = np.unravel_index(inner.reshape(5, -1).argmax(axis=1), inner.shape[1:])
        np.testing.assert_array_equal(peaks.x, x + border)
        np.testing.assert_array_equal(peaks.y, y + border)
        np.testing.assert_array_equal(peaks.value, inner.max(axis=(1, 2)))
    np.testing.assert_array_equal(engine.stack(shifts), maps)


@pytest.mark.parametrize("sigma", [0, 1.05, 2.25])
def test_paired_columns_at_vertical_limit(backend, sigma):
    rng = np.random.default_rng(47)
    cube = rng.normal(size=(7, 99, 111)).astype("f4")
    shifts = rng.uniform(-4, 4, (10, len(cube), 2))
    # Cross both horizontal edges. Exercise full and partial blocks as
    # well as a trial requiring the general kernel after the fast one.
    shifts[:, :, 0] *= 14
    shifts[0, :, 0] = -35.75
    shifts[1, :, 0] = 34.5
    shifts[3:6, :, 1] = -24
    shifts[6, :, 1] = 31
    shifts[7, :, 0] = 10000
    engine = MetalStack(
        cube,
        backend=backend,
        weights=np.arange(1, 8),
        min_coverage=0.5,
        batch=3,
        sigma=sigma,
    )
    for border in [36, 37, 45]:
        peaks = engine.peaks(shifts, border=border)
        full = engine.stack(shifts)[:, border:-border, border:-border]
        for i, field in enumerate(full):
            if field.max() > 0:
                y, x = np.unravel_index(field.argmax(), field.shape)
                assert (peaks.y[i], peaks.x[i]) == (y + border, x + border)
                assert peaks.value[i] == field[y, x]
        assert np.isnan(peaks.value[7])
