"""Optional FITS input and WCS registration for small astronomical fields."""

import csv
import warnings
from dataclasses import dataclass
from pathlib import Path

import astropy.units as u
import numpy as np
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.time import Time
from astropy.wcs import WCS
from astropy.wcs.utils import proj_plane_pixel_scales
from scipy.ndimage import map_coordinates


def _midpoint(header):
    scale = str(header.get("TIMESYS", "UTC")).strip().lower()
    for key in ("MJD-AVG", "DATE-AVG", "MJD-OBS", "DATE-OBS"):
        if key not in header:
            continue
        if key.startswith("MJD"):
            time = Time(float(header[key]), format="mjd", scale=scale)
        else:
            stamp = str(header[key]).strip()
            if len(stamp) == 10:
                clock = header.get("TIME-OBS") or header.get("UTC-OBS")
                if not clock or key == "DATE-AVG":
                    raise ValueError(f"{key} lacks a time of day")
                clock = str(clock).strip()
                stamp += "T" + ("0" if clock[1:2] == ":" else "") + clock
            time = Time(stamp, scale=scale)
        if key.endswith("AVG"):
            return time.utc
        seconds = float(header.get("EXPTIME", np.nan))
        if not np.isfinite(seconds) or seconds < 0:
            raise ValueError("Need EXPTIME in seconds for an exposure start time")
        return (time + seconds / 2 * u.s).utc
    raise ValueError("Missing exposure start or midpoint in FITS header")


def _image(hdus, hdu):
    if hdu is None:
        images = [h for h in hdus if h.is_image and len(h.shape) == 2]
        if len(images) != 1:
            raise ValueError("Select the science image extension with hdu= or --hdu")
        return images[0]
    image = hdus[hdu]
    if not image.is_image or len(image.shape) != 2:
        raise ValueError(f"HDU {hdu} must be a 2D science image")
    return image


def _grid(center, size, scale):
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Pixel scale must be positive in arcseconds per pixel")
    grid = WCS(naxis=2)
    grid.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    grid.wcs.crval = [center.ra.deg, center.dec.deg]
    grid.wcs.crpix = [(size + 1) / 2] * 2
    grid.wcs.cdelt = np.array([-scale, scale]) / 3600
    grid.array_shape = (size, size)
    return grid


def _sample(image, source, sky):
    # Read just the input rectangle needed by this tangent-plane cutout.
    x, y = source.world_to_pixel(sky)
    height, width = image.shape
    valid = (x >= 0) & (x <= width - 1) & (y >= 0) & (y <= height - 1)
    if not valid.any():
        raise ValueError("Requested field misses this detector")
    x, y = x[valid], y[valid]
    x0, y0 = int(x.min()), int(y.min())
    raw = image.section[
        y0 : min(height, int(y.max()) + 2), x0 : min(width, int(x.max()) + 2)
    ]
    data = np.asarray(raw, dtype=np.float32)
    coords = (y - y0, x - x0)
    finite = np.isfinite(data)
    support = map_coordinates(finite.astype("f4"), coords, order=1)
    samples = map_coordinates(np.where(finite, data, 0), coords, order=1)
    # A missing input pixel invalidates only samples that actually depend on it.
    samples[support < 1 - 1e-6] = np.nan
    if not np.isfinite(samples).any():
        raise ValueError("No finite pixels in the requested field")
    out = np.full(valid.shape, np.nan, dtype="f4")
    out[valid] = samples
    return out


@dataclass
class FITSSequence:
    """Registered frames and midpoint times, preserving the supplied file order."""

    cube: np.ndarray
    times: Time
    wcs: WCS
    files: tuple[Path, ...]

    @property
    def reference_time(self):
        """Midpoint of the span of frame midpoints, in UTC."""
        return self.times.min() + (self.times.max() - self.times.min()) / 2

    @property
    def hours(self):
        return (self.times - self.reference_time).to_value(u.hour)

    def offsets(self, speed, pa):
        """Offsets from field center at reference_time. Speed in arcsec/h, PA east of north."""
        if not np.isfinite([speed, pa]).all() or speed < 0:
            raise ValueError("Use a finite nonnegative speed and finite PA")
        center = SkyCoord(*self.wcs.wcs.crval, unit="deg")
        track = center.directional_offset_by(pa * u.deg, speed * self.hours * u.arcsec)
        return self.ephemeris_offsets(track)

    def ephemeris_offsets(self, positions):
        """Align one SkyCoord per input file at the output center."""
        if positions.shape != (len(self.cube),):
            raise ValueError("Provide one sky position per frame")
        xy = np.column_stack(self.wcs.world_to_pixel(positions))
        if not np.isfinite(xy).all():
            raise ValueError("Target position outside the tangent projection")
        return xy - (self.wcs.wcs.crpix - 1)

    def write(self, path, image, offsets, *, overwrite=False):
        """Write a coadd plus output WCS, UTC midpoints and the applied pixel paths."""
        if np.shape(image) != self.cube.shape[1:] or np.shape(offsets) != (
            len(self.cube),
            2,
        ):
            raise ValueError("Image or offset shape does not match sequence")
        header = self.wcs.to_header()
        header["NCOMBINE"] = len(self.cube)
        header["MJD-AVG"] = (self.reference_time.utc.mjd, "Motion reference time (UTC)")
        header["TIMESYS"] = "UTC"
        header.add_history("hati weighted mean on a moving reference grid")
        columns = [
            fits.Column(name="MJD_UTC", format="D", unit="d", array=self.times.utc.mjd),
            fits.Column(
                name="DX", format="D", unit="pix", array=np.asarray(offsets)[:, 0]
            ),
            fits.Column(
                name="DY", format="D", unit="pix", array=np.asarray(offsets)[:, 1]
            ),
        ]
        table = fits.BinTableHDU.from_columns(columns, name="TRACK")
        fits.HDUList([fits.PrimaryHDU(image, header), table]).writeto(
            path, overwrite=overwrite
        )


def load_fits(
    files,
    center,
    *,
    size=129,
    pixel_scale=None,
    hdu=None,
    subtract_background=True,
    subtract_static=False,
):
    """Register calibrated FITS images to an ICRS TAN grid.

    center is (RA, Dec) in degrees or a scalar SkyCoord. size is the width
    in pixels. pixel_scale defaults to the first detector's geometric mean
    projection scale in arcsec/pixel. No photometric scaling is applied.
    """
    if not isinstance(size, int) or size < 1:
        raise ValueError("size must be a positive integer")
    center = (
        center.icrs if isinstance(center, SkyCoord) else SkyCoord(*center, unit="deg")
    )
    if not center.isscalar or not np.isfinite([center.ra.deg, center.dec.deg]).all():
        raise ValueError("Expected one finite field center")
    paths = tuple(Path(f) for f in files)
    if not paths:
        raise ValueError("Supply at least one FITS image")
    cube = np.empty((len(paths), size, size), dtype="f4")
    times = []
    for i, path in enumerate(paths):
        try:
            with fits.open(path, memmap=False) as hdus:
                image = _image(hdus, hdu)
                header = hdus[0].header.copy()
                header.update(image.header)
                times.append(_midpoint(header))
                source = WCS(image.header, fobj=hdus).celestial
                if source.pixel_n_dim != 2:
                    raise ValueError("Missing celestial WCS")
                if i == 0:
                    if pixel_scale is None:
                        pixel_scale = 3600 * np.sqrt(
                            np.prod(proj_plane_pixel_scales(source))
                        )
                    grid = _grid(center, size, pixel_scale)
                    yy, xx = np.indices(grid.array_shape)
                    sky = grid.pixel_to_world(xx, yy)
                cube[i] = _sample(image, source, sky)
        except (ValueError, KeyError, IndexError, OSError) as exc:
            raise ValueError(f"{path}: {exc}") from exc
        if subtract_background:
            cube[i] -= np.nanmedian(cube[i])
    if subtract_static:
        if len(paths) < 3:
            raise ValueError("Static subtraction needs at least three frames")
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore", "All-NaN slice encountered", RuntimeWarning
            )
            cube -= np.nanmedian(cube, axis=0)
    return FITSSequence(cube, Time(times), grid, paths)


def ephemeris_positions(path, times, *, max_gap_minutes=30):
    """Interpolate unit vectors on short arcs, including across RA zero."""
    if not np.isfinite(max_gap_minutes) or max_gap_minutes <= 0:
        raise ValueError("Expected a positive maximum ephemeris gap")
    with Path(path).open(newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        if not {"UTC", "RA_ICRS_deg", "Dec_ICRS_deg"} <= set(reader.fieldnames or []):
            raise ValueError("Expected UTC, RA_ICRS_deg, Dec_ICRS_deg columns")
        rows = list(reader)
    if len(rows) < 2:
        raise ValueError("Need at least two ephemeris rows")
    if any(
        not (row[k] or "").strip()
        for row in rows
        for k in ("UTC", "RA_ICRS_deg", "Dec_ICRS_deg")
    ):
        raise ValueError("Missing time or position in ephemeris")
    for field in ("target", "site"):
        if len({r.get(field) for r in rows}) != 1:
            raise ValueError(f"Mixed {field} values in ephemeris")
    stamps = Time([r["UTC"].strip() for r in rows], format="isot", scale="utc")
    ra, dec = np.array([[r["RA_ICRS_deg"], r["Dec_ICRS_deg"]] for r in rows], float).T
    if not np.isfinite([ra, dec]).all() or np.any((ra < 0) | (ra >= 360)):
        raise ValueError("Invalid ephemeris coordinates")
    xyz = SkyCoord(ra, dec, unit="deg").cartesian.xyz.value
    order = stamps.argsort()
    seconds = (stamps[order] - stamps[order[0]]).sec
    query = (times - stamps[order[0]]).sec
    if np.ma.is_masked(query) or not np.size(query) or not np.all(np.isfinite(query)):
        raise ValueError("Expected finite exposure times")
    if (np.diff(seconds) <= 0).any():
        raise ValueError("Duplicate UTC in ephemeris")
    if query.min() < -1e-6 or query.max() > seconds[-1] + 1e-6:
        raise ValueError("Ephemeris does not bracket every exposure midpoint")
    # Do not silently bridge missing nights in a multi-night pointing table.
    right = np.searchsorted(seconds, query).clip(1, len(seconds) - 1)
    between = (query > seconds[right - 1] + 1e-6) & (query < seconds[right] - 1e-6)
    if np.any(
        between & (seconds[right] - seconds[right - 1] > max_gap_minutes * 60 + 1e-6)
    ):
        raise ValueError("Interpolation crosses an excessive ephemeris gap")
    x, y, z = [np.interp(query, seconds, c[order]) for c in xyz]
    if np.any(np.hypot(np.hypot(x, y), z) < 1e-8):
        raise ValueError("Cannot interpolate antipodal positions")
    return SkyCoord(np.arctan2(y, x), np.arctan2(z, np.hypot(x, y)), unit="rad")
