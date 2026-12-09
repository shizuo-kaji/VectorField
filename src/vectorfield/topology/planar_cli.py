"""Read a planar saddle diagram, normalize its COT word, or apply a guide transition."""

import argparse
import json
import sys
from pathlib import Path

from .planar_cot import PlanarNode, parse_planar_word
from .planar_diagram import decode_planar_diagram, figure10_diagram
from .planar_roots import disk_word
from .planar_transition import transitions, transitions_at_all_cuts


def _json_file(path):
    if path == "-":
        return json.load(sys.stdin.buffer)
    with Path(path).open("rb") as stream:
        return json.load(stream)


def _extract(data, options):
    from .separatrix import extract_saddle_connections
    from .velocity_data import velocity_grid_from_dict

    grid = velocity_grid_from_dict(data)
    return grid, extract_saddle_connections(grid, **options)


def _connection_report(args):
    from .separatrix_diagram import disk_diagram_and_band

    options = {k: getattr(args, k) for k in
               ("max_steps", "max_length", "step", "capture_radius", "match_tolerance")
               if getattr(args, k) is not None}
    grid, extraction = _extract(_json_file(args.file), options)
    result = extraction.to_dict()
    if args.domain:
        result["diagram_domain"] = args.domain
        try:
            result["diagram"], band = disk_diagram_and_band(grid, extraction, domain=args.domain)
            if band is not None:
                result["enclosing_band"] = band.to_dict()
        except ValueError as exc:
            result["diagram"] = None
            result["diagram_error"] = str(exc)
    return result


def _read(args):
    if args.file is None:
        if args.band is not None:
            raise ValueError("--band requires a disk file")
        if args.domain:
            raise ValueError("--domain requires a velocity grid file")
        return parse_planar_word(args.expression)
    data = _json_file(args.file)
    if not isinstance(data, dict):
        raise ValueError("expected a JSON object")  # noqa: TRY004
    schema = data.get("schema")
    if schema == "velocity-grid-v1":
        from .separatrix_diagram import planar_diagram_from_connections

        if args.band is not None:
            raise ValueError("--band requires a disk file")
        grid, traces = _extract(data, {})
        return decode_planar_diagram(planar_diagram_from_connections(grid, traces, domain=args.domain or "auto"))
    if args.domain:
        raise ValueError("--domain applies to a velocity grid")
    if schema in ("disk-pcot-v1", "morse-disk-ribbon-v1", "ribbon-orbit-tree-v1"):
        from .disk_cli import disk_from_data
        return disk_word(disk_from_data(data), args.band)
    if args.band is not None:
        raise ValueError("--band requires a disk file")
    if schema == "planar-cot-v1":
        return PlanarNode.from_dict(data)
    if schema == "planar-saddle-diagram-v1":
        return decode_planar_diagram(data)
    if schema == "saddle-connections-v1":
        if data.get("diagram") is None:
            raise ValueError(data.get("diagram_error") or
                             "no diagram in this report; run connections --domain auto on the velocity grid")
        return decode_planar_diagram(data["diagram"])
    raise ValueError(f"unsupported planar input schema {schema!r}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("example", help="print the oriented saddle diagram in Figure 10 as JSON")
    sample = sub.add_parser("velocity-example", help="print a sampled analytic velocity field")
    sample.add_argument("name", choices=("duffing", "triplewell"))
    sample.add_argument("--reverse", action="store_true", help="reverse time")
    trace = sub.add_parser("connections", help="extract saddles and their separatrices from velocity samples")
    trace.add_argument("--file", required=True, metavar="FILE", help="velocity-grid-v1 JSON (- for stdin)")
    trace.add_argument("--domain", choices=("auto", "open_disk"),
                       help="also compute a disk diagram using an energy gap or a declared regular rim")
    trace.add_argument("--max-steps", type=int, help="integration step budget per branch")
    trace.add_argument("--max-length", type=float, help="maximum arclength per branch")
    trace.add_argument("--step", type=float, help="integration step length")
    trace.add_argument("--capture-radius", type=float, help="radius used to detect approach to a saddle")
    trace.add_argument("--match-tolerance", type=float, help="spatial tolerance for reciprocal traces")
    word = sub.add_parser("word", help="read and print a rooted COT word")
    rules = sub.add_parser("transitions", help="enumerate one-step outcomes in Theorem 4.1")
    for command in (word, rules):
        inputs = command.add_mutually_exclusive_group(required=True)
        inputs.add_argument("expression", nargs="?", help="quoted guide word, e.g. 'a2(c-)·a+'")
        inputs.add_argument("--file", metavar="FILE",
                            help="velocity grid, connection report, diagram, word or disk JSON (- for stdin)")
        command.add_argument("--band", type=int, help="cut this band of the input disk")
        command.add_argument("--domain", choices=("auto", "open_disk"),
                             help="velocity input: detect an enclosed family (default) or declare a regular rim")
        command.add_argument("--abbreviated", action="store_true", help="use the guide's short notation")
    word.add_argument("--json", action="store_true", help="output a planar-cot-v1 document")
    rules.add_argument("--family", help="limit the search to a family, e.g. H01 or P04")
    rules.add_argument("--reverse", action="store_true", help="read the substitutions from right to left")
    rules.add_argument("--all-cuts", action="store_true",
                       help="use all equivalent regular cuts of a two-sided b_empty word")
    args = parser.parse_args(argv)
    try:
        if args.command == "example":
            result = figure10_diagram()
        elif args.command == "velocity-example":
            from .velocity_data import velocity_example
            result = velocity_example(args.name, args.reverse)
        elif args.command == "connections":
            result = _connection_report(args)
        else:
            root = _read(args)
            if args.command == "word":
                if not args.json:
                    print(root.word(abbreviated=args.abbreviated))
                    return
                result = root.to_dict()
            else:
                enumerate_steps = transitions_at_all_cuts if args.all_cuts else transitions
                result = [
                    {"family": step.family, "word": step.word.word(abbreviated=args.abbreviated),
                     **({"n": step.n} if step.n is not None else {})}
                    for step in enumerate_steps(root, args.family, reverse=args.reverse)
                ]
        print(json.dumps(result, separators=(",", ":"), ensure_ascii=False, allow_nan=False))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


def cli():
    # A redirected Japanese Windows console defaults to CP932, which cannot
    # encode the multiplication dot used between consecutive guide atoms.
    sys.stdout.reconfigure(encoding="utf-8")
    main()


if __name__ == "__main__":
    cli()
