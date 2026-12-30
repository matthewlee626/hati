"""Local image stacking. Run hati --help for units and formats."""

import argparse
import json
from pathlib import Path

import numpy as np

from . import MetalStack, linear_offsets, search, verify_track


def _parser():
    parser = argparse.ArgumentParser(
        description="Shift and stack an aligned .npy cube or WCS-calibrated FITS images.",
        epilog="Except for --timed-ephemeris, CSV files have two numeric columns, no header, in input order. Outputs never overwrite existing files.",
    )
    parser.add_argument("files", nargs="+", type=Path)
    parser.add_argument(
        "-o",
        "--output",
        required=True,
        type=Path,
        help=".npy for arrays or .fits for archives",
    )
    parser.add_argument("--backend", choices=("auto", "metal", "cpu"), default="auto")
    parser.add_argument(
        "--sigma",
        type=float,
        help="Gaussian width in pixels (default 0, or 1.05 for search)",
    )
    parser.add_argument("--min-coverage", type=float, default=0.65)
    parser.add_argument(
        "--tile-size", type=int, help="Tile width for device memory limits"
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Measure a prescribed track and controls at the center. Print JSON.",
    )
    parser.add_argument(
        "--shuffles",
        type=int,
        default=0,
        help="Extra full-visit time shuffles with --verify (seed 0)",
    )
    motion = parser.add_mutually_exclusive_group(required=True)
    motion.add_argument(
        "--motion",
        nargs=2,
        type=float,
        metavar=("SPEED", "PA"),
        help="FITS only, arcsec/hour and degrees east of north",
    )
    motion.add_argument(
        "--timed-ephemeris",
        type=Path,
        help="FITS only, CSV with UTC, RA_ICRS_deg, Dec_ICRS_deg columns",
    )
    motion.add_argument(
        "--ephemeris",
        type=Path,
        help="FITS only, RA and Dec in ICRS degrees per frame (CSV)",
    )
    motion.add_argument(
        "--offsets", type=Path, help="dx and dy per frame in pixels (CSV)"
    )
    motion.add_argument(
        "--velocity",
        nargs=2,
        type=float,
        metavar=("VX", "VY"),
        help="Pixels per frame for NumPy, per hour on the registered FITS grid",
    )
    motion.add_argument(
        "--velocities",
        type=Path,
        help="Search vx, vy pairs in the same units as --velocity (CSV)",
    )
    parser.add_argument(
        "--border", type=int, default=0, help="Pixels excluded from peak search"
    )
    archive = parser.add_argument_group("FITS cutouts")
    archive.add_argument(
        "--center",
        nargs=2,
        type=float,
        metavar=("RA", "DEC"),
        help="ICRS degrees at the middle of the observing span",
    )
    archive.add_argument(
        "--size", type=int, help="Square width in pixels (default 129)"
    )
    archive.add_argument(
        "--pixel-scale", type=float, help="Output arcseconds per pixel"
    )
    archive.add_argument("--hdu", help="Image extension index or name")
    archive.add_argument(
        "--subtract-static",
        action="store_true",
        help="Subtract a temporal median image",
    )
    return parser


def _pairs(path):
    return np.loadtxt(path, delimiter=",", ndmin=2)


def run(args):
    if args.output.exists():
        raise ValueError(f"Output already exists: {args.output}")
    if args.border and not args.velocities:
        raise ValueError("--border applies only to --velocities")
    if args.verify and args.velocities:
        raise ValueError("--verify requires a prescribed path, not a velocity search")
    if args.shuffles and not args.verify:
        raise ValueError("--shuffles requires --verify")
    if args.verify and len({p.resolve() for p in args.files}) != len(args.files):
        raise ValueError("Duplicate input path")
    seq = None
    origin = None
    if any(p.suffix.lower() == ".npy" for p in args.files):
        if len(args.files) != 1 or args.output.suffix.lower() != ".npy":
            raise ValueError("Supply one .npy cube and an .npy output")
        if args.subtract_static or any(
            x is not None
            for x in (
                args.center,
                args.motion,
                args.ephemeris,
                args.timed_ephemeris,
                args.hdu,
                args.size,
                args.pixel_scale,
            )
        ):
            raise ValueError("Sky coordinates and FITS options require FITS input")
        cube = np.load(args.files[0], mmap_mode="r", allow_pickle=False)
        if cube.ndim != 3:
            raise ValueError("Expected an array of shape (frames, rows, columns)")
        times = np.arange(len(cube))
    else:
        if args.center is None or args.output.suffix.lower() not in (
            ".fits",
            ".fit",
            ".fts",
        ):
            raise ValueError("FITS input requires --center RA DEC and a .fits output")
        try:
            from astropy.coordinates import SkyCoord

            from .archive import ephemeris_positions, load_fits
        except ImportError as exc:
            raise ValueError(
                "Install FITS support with python -m pip install '.[fits]' from the checkout"
            ) from exc
        hdu = int(args.hdu) if args.hdu and args.hdu.isdigit() else args.hdu
        seq = load_fits(
            args.files,
            args.center,
            size=129 if args.size is None else args.size,
            pixel_scale=args.pixel_scale,
            hdu=hdu,
            subtract_static=args.subtract_static,
        )
        cube, times = seq.cube, seq.hours

    options = {
        "backend": args.backend,
        "min_coverage": args.min_coverage,
        "tile_size": args.tile_size,
    }
    if args.sigma is not None:
        options["sigma"] = args.sigma
    if args.velocities:
        result = search(
            cube, _pairs(args.velocities), times=times, border=args.border, **options
        )
        image, backend = result.image, result.backend
        offsets = linear_offsets(times, result.velocity)
        print(
            f"Trial {result.index} | velocity {tuple(result.velocity.tolist())} | peak {result.xy}"
        )
    else:
        if args.timed_ephemeris:
            epochs = (
                seq.times.insert(len(seq.times), seq.reference_time)
                if args.verify
                else seq.times
            )
            sky = ephemeris_positions(args.timed_ephemeris, epochs)
            offsets = seq.ephemeris_offsets(sky[: len(cube)])
            if args.verify:
                origin = np.asarray(seq.wcs.world_to_pixel(sky[-1])) - (
                    seq.wcs.wcs.crpix - 1
                )
        elif args.ephemeris:
            positions = _pairs(args.ephemeris)
            if positions.shape != (len(cube), 2):
                raise ValueError("Expected one RA, Dec pair per frame")
            offsets = seq.ephemeris_offsets(SkyCoord(*positions.T, unit="deg"))
        elif args.motion:
            offsets = seq.offsets(*args.motion)
        elif args.offsets:
            offsets = _pairs(args.offsets)
        else:
            offsets = linear_offsets(times, args.velocity)
        options.setdefault("sigma", 0)
        engine = MetalStack(cube, batch=1, **options)
        image, backend = engine.coadd(offsets), engine.backend
        del engine
    if not np.isfinite(image).any():
        raise ValueError(
            "No supported output pixels. Check motion units and field size."
        )
    if args.verify:
        report = verify_track(
            cube,
            offsets,
            times,
            origin=origin,
            backend=backend,
            min_coverage=args.min_coverage,
            tile_size=args.tile_size,
            sigma=1.05 if args.sigma is None else args.sigma,
            shuffles=args.shuffles,
        )
        report["output"] = args.output.name
        report["output_sigma_px"] = options["sigma"]
        report["subtract_static"] = args.subtract_static
        report["track"] = [
            dict(index=int(i), dx_px=float(offsets[i, 0]), dy_px=float(offsets[i, 1]))
            for i in np.argsort(times)
        ]
        if seq is not None:
            report["center_icrs_deg"] = args.center
            report["pixel_scale_arcsec"] = float(abs(seq.wcs.wcs.cdelt[0]) * 3600)
            for row in report["track"]:
                i = row["index"]
                row.update(file=seq.files[i].name, utc=seq.times[i].utc.isot)
        message = json.dumps(report, allow_nan=False)
    if seq is None:
        with args.output.open("xb") as stream:
            np.save(stream, image)
    else:
        seq.write(args.output, image, offsets)
    print(message if args.verify else f"{backend} | {len(cube)} frames | {args.output}")


def main():
    parser = _parser()
    try:
        run(parser.parse_args())
    except (ValueError, RuntimeError, OSError) as exc:
        parser.exit(2, f"{parser.prog}: {exc}\n")


if __name__ == "__main__":
    main()
