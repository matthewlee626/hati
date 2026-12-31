"""Offline controls for a prescribed path."""

import json

import numpy as np
import pytest

from hati import verify_track
from hati.cli import _parser, run


def visit():
    t = np.array([4, 0, 6, 5, 1, 3, 2])
    xy = np.column_stack((4 * (t - 3) + 1, np.zeros_like(t)))
    cube = np.random.default_rng(9).normal(size=(7, 39, 41))
    cube[np.arange(len(t)), 19, 20 + xy[:, 0]] += 30
    return cube, xy, t


def test_predicted_track():
    cube, xy, t = visit()
    w = t + 1
    report = verify_track(cube, xy, t, weights=w, backend="cpu", shuffles=5)
    json.dumps(report, allow_nan=False)
    assert report["origin_px"] == [1, 0]
    assert report["split_sizes"] == [4, 3]
    for group in report["center_contrast_mad"].values():
        assert group["predicted"] > max(5, group["fixed"], group["reversed"])
    assert len(report["shuffled_contrast_mad"]) == 5
    assert report == verify_track(
        cube[::-1], xy[::-1], t[::-1], weights=w[::-1], backend="cpu", shuffles=5
    )
    other = verify_track(cube, xy, t, weights=w)
    for k, group in report["center_contrast_mad"].items():
        assert other["center_contrast_mad"][k] == pytest.approx(group, abs=1e-4)


def test_missing_scatter_and_coverage():
    cube, xy, t = visit()
    for blank in [np.zeros_like(cube), np.full_like(cube, np.nan)]:
        report = verify_track(blank, xy, t, backend="cpu")
        assert report["center_contrast_mad"]["all"]["predicted"] is None
        json.dumps(report, allow_nan=False)


def test_invalid_inputs():
    cube, xy, t = visit()
    for args in [
        (cube, xy, t * 0),
        (cube, xy * 3, t),
        (cube[:3], xy[:3], t[:3]),
        (cube[:, :38], xy, t),
        (cube, xy, t * np.nan),
    ]:
        with pytest.raises(ValueError):
            verify_track(*args)
    for kw in [dict(shuffles=-1), dict(origin=[0, np.nan]), dict(weights=[1])]:
        with pytest.raises(ValueError):
            verify_track(cube, xy, t, **kw)


def test_cli(tmp_path, capsys):
    cube, xy, t = visit()
    src, path, dest = [tmp_path / x for x in ("input.npy", "path.csv", "out.npy")]
    np.save(src, cube)
    np.savetxt(path, xy, delimiter=",")
    cmd = [str(src), "-o", str(dest), "--verify"]
    with pytest.raises(ValueError, match="prescribed"):
        run(_parser().parse_args(cmd + ["--velocities", str(path)]))
    run(_parser().parse_args(cmd + ["--offsets", str(path), "--shuffles", "3"]))
    result = json.loads(capsys.readouterr().out)
    assert result["schema"] == "hati.track.v1"
    assert result["output_sigma_px"] == 0
    assert np.load(dest)[19, 20] > 25
