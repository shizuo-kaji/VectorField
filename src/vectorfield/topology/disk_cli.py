"""Command-line access to compact Morse disk carriers and their marked distance."""

import argparse
import json
from fractions import Fraction
from pathlib import Path

from .band_connectivity import OpenInterval
from .disk_bars import connected_bars_svg
from .disk_pcot import DiskPCOT
from .disk_ribbon import MorseDiskRibbon
from .disk_sections import disk_section
from .examples.mixed_disk import mixed_disk_example
from .examples.ribbon import doublewell_example
from .ribbon_orbit import RibbonOrbitTree


def _read_disk(path: Path) -> DiskPCOT:
    with path.open("rb") as stream:
        return disk_from_data(json.load(stream))


def disk_from_data(data: dict) -> DiskPCOT:
    """Read any of the disk carrier formats accepted by the two COT CLIs."""
    if not isinstance(data, dict):
        raise ValueError("expected a disk JSON object")  # noqa: TRY004
    schema = data.get("schema")
    if schema == "disk-pcot-v1":
        return DiskPCOT.from_dict(data)
    if schema == "morse-disk-ribbon-v1":
        return DiskPCOT.from_ribbon(MorseDiskRibbon.from_dict(data))
    if schema == "ribbon-orbit-tree-v1":
        return DiskPCOT.from_ribbon(RibbonOrbitTree.from_dict(data))
    raise ValueError(f"unsupported disk schema {schema!r}")


def _rational(text: str) -> Fraction:
    try:
        return Fraction(text)
    except (ValueError, ZeroDivisionError) as exc:
        raise ValueError(f"expected a finite rational, got {text!r}") from exc


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    example = commands.add_parser("example", help="print a compact analytic example")
    example.add_argument("family", choices=("duffing", "mixed"))
    example.add_argument("--reverse", action="store_true", help="reverse the time orientation")
    encode = commands.add_parser("encode", help="convert a supported disk JSON file to compact form")
    encode.add_argument("file", type=Path)
    bars = commands.add_parser("bars", help="print standalone SVG of the connected energy bands")
    bars.add_argument("file", type=Path)
    word = commands.add_parser("word", help="decode a cut word (default: the physical boundary band)")
    word.add_argument("file", type=Path)
    word.add_argument("--band", type=int, help="zero-based band index")
    section = commands.add_parser("section", help="query an open interval of exact heights",
                                  usage="%(prog)s FILE LOW HIGH")
    section.add_argument("file", type=Path)
    # REMAINDER accepts negative fractions such as -1/4 as positional endpoints.
    section.add_argument("bounds", nargs=argparse.REMAINDER, metavar="LOW HIGH")
    features = commands.add_parser("features", help="compute a vector of distances to reference disks")
    features.add_argument("file", type=Path)
    features.add_argument("references", type=Path, metavar="REF", nargs="+")
    distance = commands.add_parser("distance", help="compute the intrinsic marked interleaving distance")
    distance.add_argument("left", type=Path)
    distance.add_argument("right", type=Path)
    distance.add_argument("--epsilon", help="test feasibility at this nonnegative exact radius")
    args = parser.parse_args(argv)

    try:
        if args.command == "example":
            factory = doublewell_example if args.family == "duffing" else mixed_disk_example
            orbit = factory(orientation=-1 if args.reverse else 1).orbit
            result = DiskPCOT.from_ribbon(orbit).to_dict()
        elif args.command == "distance":
            from .disk_distance import decide_interleaving, marked_distance

            left, right = _read_disk(args.left), _read_disk(args.right)
            if args.epsilon is None:
                result = {"distance": str(marked_distance(left, right))}
            else:
                radius = _rational(args.epsilon)
                if radius < 0:
                    raise ValueError("epsilon must be nonnegative")
                result = {"epsilon": str(radius),
                          "feasible": decide_interleaving(left, right, radius) is not None}
        else:
            disk = _read_disk(args.file)
            if args.command == "bars":
                print(connected_bars_svg(disk))
                return
            if args.command == "word":
                print(disk.decode_boundary_cut_word() if args.band is None else disk.decode_cut_word(args.band))
                return
            if args.command == "section":
                if len(args.bounds) != 2:
                    raise ValueError("section requires exactly two endpoints LOW HIGH")
                interval = OpenInterval(*(_rational(bound) for bound in args.bounds))
                value = disk_section(disk, interval)
                result = {"interval": [str(interval.lower), str(interval.upper)],
                          "components": value.components, "boundary_component": value.boundary_component}
            elif args.command == "features":
                from .disk_distance import reference_distances

                references = tuple(_read_disk(ref) for ref in args.references)
                result = {"distances": [str(d) for d in reference_distances(disk, references)]}
            else:
                result = disk.to_dict()
        print(json.dumps(result, separators=(",", ":")))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
