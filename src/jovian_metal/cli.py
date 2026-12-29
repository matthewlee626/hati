"""Local image stacking. Run jovian-metal --help for units and formats."""

import argparse
from pathlib import Path

import numpy as np

from . import MetalStack, linear_offsets, search


def _parser():
    parser = argparse.ArgumentParser(
        description="Shift and stack an aligned .npy cube or WCS-calibrated FITS images.",
        epilog="CSV files have two numeric columns, no header, in input order. Outputs never overwrite existing files.",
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
    motion = parser.add_mutually_exclusive_group(required=True)
    motion.add_argument(
        "--motion",
        nargs=2,
        type=float,
        metavar=("SPEED", "PA"),
        help="FITS only, arcsec/hour and degrees east of north",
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
    seq = None
    if any(p.suffix.lower() == ".npy" for p in args.files):
        if len(args.files) != 1 or args.output.suffix.lower() != ".npy":
            raise ValueError("Supply one .npy cube and an .npy output")
        if args.subtract_static or any(
            x is not None
            for x in (
                args.center,
                args.motion,
                args.ephemeris,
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

            from .archive import load_fits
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
        if args.ephemeris:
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
    if not np.isfinite(image).any():
        raise ValueError(
            "No supported output pixels. Check motion units and field size."
        )
    if seq is None:
        with args.output.open("xb") as stream:
            np.save(stream, image)
    else:
        seq.write(args.output, image, offsets)
    print(f"{backend} | {len(cube)} frames | {args.output}")


def main():
    parser = _parser()
    try:
        run(parser.parse_args())
    except (ValueError, RuntimeError, OSError) as exc:
        parser.exit(2, f"jovian-metal: {exc}\n")


if __name__ == "__main__":
    main()
