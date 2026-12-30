"""Offline archive test with dithered, rotated detectors and an RA wrap."""

import numpy as np
import pytest

pytest.importorskip("astropy")
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.wcs import WCS

from hati import shift_and_stack
from hati.archive import _midpoint, load_fits
from hati.cli import _parser, run


@pytest.fixture()
def frames(tmp_path):
    paths = []
    for i, hours in enumerate([0.0, 1.0, 3.0]):
        header = fits.Header()
        header["MJD-OBS"] = 60000 + (hours - 1 / 120) / 24
        header["EXPTIME"] = 60.0
        w = WCS(naxis=2)
        w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
        w.wcs.crval = [359.9999, 25]
        w.wcs.crpix = [34 + i, 31 - i]
        w.wcs.cdelt = [-1 / 3600, 1 / 3600]
        if i == 1:
            w.wcs.pc = [[0, -1], [1, 0]]
        # Eastward motion 4 arcsec/hour. Rotate both the star and moving source.
        x, y = w.wcs.crpix.astype(int) - 1
        vec = np.array([int(-4 * (hours - 1.5)), 0])
        dx, dy = np.rint(w.wcs.get_pc().T @ vec).astype(int)
        data = np.full((64, 64), 100.0 + i, dtype="f4")
        data[y + dy, x + dx] += 12
        sx, sy = np.rint(w.wcs.get_pc().T @ [0, 8]).astype(int)
        data[y + sy, x + sx] += 25
        path = tmp_path / f"frame{i}.fits"
        fits.HDUList(
            [
                fits.PrimaryHDU(header=header),
                fits.ImageHDU(data, header=w.to_header(), name="SCI"),
                fits.ImageHDU(data * 0, name="DQ"),
            ]
        ).writeto(path)
        paths.append(path)
    return paths


def test_registration(frames, tmp_path):
    center = (359.9999, 25.0)
    with pytest.raises(ValueError, match="science image"):
        load_fits(frames, center)
    seq = load_fits(
        frames, center, size=33, hdu="SCI", pixel_scale=1, subtract_static=True
    )
    np.testing.assert_allclose(seq.hours, [-1.5, -0.5, 1.5], atol=1e-7)
    np.testing.assert_allclose(seq.cube[:, 24, 16], 0, atol=1e-4)
    path = seq.offsets(4, 90)
    np.testing.assert_allclose(path, [[6, 0], [2, 0], [-6, 0]], atol=1e-6)
    np.testing.assert_allclose(seq.offsets(2, 0)[:, 1], [-3, -1, 3], atol=1e-6)
    pos = seq.wcs.pixel_to_world([22, 18, 10], [16, 16, 16])
    np.testing.assert_allclose(seq.ephemeris_offsets(pos), path, atol=1e-6)
    im = shift_and_stack(seq.cube, path)
    assert im[16, 16] == pytest.approx(12, abs=1e-4)
    seq.write(tmp_path / "stack.fits", im, path)
    with fits.open(tmp_path / "stack.fits") as hdus:
        assert hdus[0].header["NCOMBINE"] == 3
        assert "hati weighted mean" in str(hdus[0].header["HISTORY"])
        np.testing.assert_allclose(hdus["TRACK"].data["DX"], path[:, 0])
        assert (
            WCS(hdus[0].header)
            .pixel_to_world(16, 16)
            .separation(SkyCoord(*center, unit="deg"))
            .arcsec
            < 1e-5
        )
    with pytest.raises(ValueError, match="misses"):
        load_fits(frames, (1, 25), hdu=1)


def test_midpoint():
    assert _midpoint(
        {"DATE-OBS": "2026-12-31", "UTC-OBS": "23:59:45", "EXPTIME": 60}
    ).isot.startswith("2027-01-01T00:00:15")
    assert _midpoint({"MJD-AVG": 60000.0, "EXPTIME": 200}).mjd == 60000
    with pytest.raises(ValueError, match="time of day"):
        _midpoint({"DATE-OBS": "2021-01-01", "EXPTIME": 30})


def test_fits_cli(frames, tmp_path):
    target = tmp_path / "out.fits"
    args = _parser().parse_args(
        [
            *map(str, frames),
            "--motion",
            "4",
            "90",
            "--center",
            "359.9999",
            "25",
            "--size",
            "33",
            "--hdu",
            "1",
            "--subtract-static",
            "-o",
            str(target),
        ]
    )
    run(args)
    assert fits.getdata(target)[16, 16] == pytest.approx(12, abs=1e-4)


def test_compressed_ephemeris_cli(frames, tmp_path):
    files = []
    for i, path in enumerate(frames):
        new = tmp_path / f"{i}.fits.fz"
        with fits.open(path) as src:
            fits.HDUList(
                [
                    src[0].copy(),
                    fits.CompImageHDU(
                        data=src[1].data.astype("i2"), header=src[1].header
                    ),
                ]
            ).writeto(new)
        files.append(new)
    seq = load_fits(files, (359.9999, 25), size=33)
    pos = seq.wcs.pixel_to_world([22, 18, 10], [16, 16, 16])
    table = tmp_path / "track.csv"
    np.savetxt(table, np.column_stack([pos.ra.deg, pos.dec.deg]), delimiter=",")
    output = tmp_path / "aligned.fits"
    args = _parser().parse_args(
        [
            *map(str, files),
            "--ephemeris",
            str(table),
            "--center",
            "359.9999",
            "25",
            "--size",
            "33",
            "--subtract-static",
            "-o",
            str(output),
        ]
    )
    run(args)
    assert fits.getdata(output)[16, 16] == pytest.approx(12, abs=1e-4)
    with pytest.raises(ValueError, match="already exists"):
        run(args)
