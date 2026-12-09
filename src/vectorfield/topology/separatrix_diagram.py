"""Read the bounded faces of traced planar homoclinic saddle connections.

The outer band is either separated from the crop edges by an exact regular
level or specified by the caller. The observation rectangle is only a crop.
"""

from __future__ import annotations

import itertools
from math import fsum
from sys import float_info
from typing import TYPE_CHECKING

from .enclosing_band import EnclosingBand, enclosing_band
from .planar_diagram import decode_planar_diagram

if TYPE_CHECKING:
    from .separatrix import Extraction
    from .velocity_grid import VelocityGrid


def _turn(a, b, c):
    """Orientation of three sampled points, treating roundoff ties as collinear."""
    p = (b[0] - a[0]) * (c[1] - a[1])
    q = (b[1] - a[1]) * (c[0] - a[0])
    error = 8 * float_info.epsilon * (abs(p) + abs(q))
    return int(p - q > error) - int(q - p > error)


def _in_box(p, a, b):
    return (min(a[0], b[0]) <= p[0] <= max(a[0], b[0]) and
            min(a[1], b[1]) <= p[1] <= max(a[1], b[1]))


def _inside(ring, point):
    winding = 0
    for a, b in itertools.pairwise(ring):
        turn = _turn(a, b, point)
        if turn == 0 and _in_box(point, a, b):
            raise ValueError("a region touches a separatrix at an ambiguous point")
        if a[1] <= point[1] < b[1] and turn > 0:
            winding += 1
        elif b[1] <= point[1] < a[1] and turn < 0:
            winding -= 1
    return winding != 0


def _intersect(a, b, c, d):
    if max(a[1], b[1]) < min(c[1], d[1]) or max(c[1], d[1]) < min(a[1], b[1]):
        return False
    abc, abd = _turn(a, b, c), _turn(a, b, d)
    cda, cdb = _turn(c, d, a), _turn(c, d, b)
    if abc * abd < 0 and cda * cdb < 0:
        return True
    return ((abc == 0 and _in_box(c, a, b)) or (abd == 0 and _in_box(d, a, b)) or
            (cda == 0 and _in_box(a, c, d)) or (cdb == 0 and _in_box(b, c, d)))


def _check_embedding(loops):
    """Each polygon is simple. Its only possible contact is its sibling's base."""
    edges = []
    for key, ring in loops.items():
        for edge, (a, b) in enumerate(itertools.pairwise(ring)):
            edges.append((min(a[0], b[0]), max(a[0], b[0]), key, edge, a, b))
    active = []
    for item in sorted(edges):
        left, _, key, i, a, b = item
        active = [edge for edge in active if edge[1] >= left]
        for _, _, other, j, c, d in active:
            if not _intersect(a, b, c, d):
                continue
            common = {a, b} & {c, d}
            same_ring = key == other
            adjacent = same_ring and abs(i - j) in (1, len(loops[key]) - 2)
            at_saddle = (not same_ring and key[0] == other[0] and common == {loops[key][0]})
            if len(common) == 1 and (adjacent or at_saddle):
                p, = common
                u, v = (b if a == p else a), (d if c == p else c)
                # Two segments sharing an endpoint may also overlap.
                if _turn(p, u, v) or not (_in_box(u, p, v) or _in_box(v, p, u)):
                    continue
            raise ValueError("separatrix polygons cross, overlap, or have an extra contact")
        active.append(item)


def _rotation(ring):
    # Translate to the saddle to avoid cancellation from a large chart origin.
    x, y = ring[0]
    twice_area = [((a[0] - x) * (b[1] - y) - (a[1] - y) * (b[0] - x))
                  for a, b in itertools.pairwise(ring)]
    area = fsum(twice_area)
    if abs(area) <= 32 * float_info.epsilon * fsum(map(abs, twice_area)):
        raise ValueError("a separatrix loop has unresolved orientation")
    return "+" if area > 0 else "-"


def _collect_loops(mesh, extraction, saddles):
    expected = {(i, manifold, ray) for i in saddles
                for manifold in ("unstable", "stable") for ray in (0, 1)}
    traced = {(b.saddle, b.manifold, b.ray) for b in extraction.branches if b.status == "connected"}
    if len(extraction.branches) != len(expected) or traced != expected:
        raise ValueError("the disk has a saddle branch without a resolved connection")
    loops = {}
    used = set()
    for connection in extraction.connections:
        i = connection.source
        if connection.kind != "homoclinic" or i != connection.target:
            raise ValueError("an interior heteroclinic connection needs a composite saddle diagram")
        if i not in saddles:
            raise ValueError("connection has an unknown saddle")
        used.add((i, "unstable", connection.unstable_ray))
        used.add((i, "stable", connection.stable_ray))
        base = extraction.equilibria[i].position
        ring = []
        for point in connection.points:
            if not (mesh.x[0] < point[0] < mesh.x[-1] and mesh.y[0] < point[1] < mesh.y[-1]):
                raise ValueError("a separatrix reaches the edge of the observed rectangle")
            if not ring or ring[-1] != point:
                ring.append(point)
        if len(ring) < 4 or ring[0] != base or ring[-1] != base:
            raise ValueError("a traced homoclinic loop must start and end at its saddle")
        loops[i, connection.unstable_ray] = ring
    if used != expected or len(extraction.connections) != 2 * len(saddles):
        raise ValueError("the four saddle rays must form two distinct homoclinic loops")
    _check_embedding(loops)
    return loops


def planar_diagram_from_connections(
    field: VelocityGrid, extraction: Extraction, *, domain: str = "auto",
) -> dict:
    """Recover a planar-saddle-diagram-v1 from the enclosed vortex family."""
    diagram, _ = disk_diagram_and_band(field, extraction, domain=domain)
    return diagram


def disk_diagram_and_band(
    field: VelocityGrid, extraction: Extraction, *, domain: str = "auto",
) -> tuple[dict, EnclosingBand | None]:
    """Recover an open-disk saddle diagram, conditional on its enclosing orbit.

    In 'auto', integral bounds certify a compact regular enclosure; the single
    region hierarchy below ensures that it is one disk. For 'open_disk' the
    caller specifies a single regular outer band around the observed structure.
    """
    if domain not in ("open_disk", "auto") or any(field.mesh.periodic):
        raise ValueError("diagram conversion requires an open disk in a nonperiodic planar chart")
    if not field.incompressible:
        raise ValueError("diagram conversion requires a cellwise divergence-free velocity model")
    points = extraction.equilibria
    if not points or any(p.kind not in ("center", "saddle") for p in points):
        raise ValueError("the selected disk must have only interior saddles and elliptic centers")
    saddles = [i for i, point in enumerate(points) if point.kind == "saddle"]
    loops = _collect_loops(field.mesh, extraction, saddles)
    containers = [{} for _ in points]
    sign = {i: p.sign for i, p in enumerate(points) if p.kind == "center"}
    face_signs = {}
    for i in saddles:
        rings = [loops[i, ray] for ray in (0, 1)]
        signs = [_rotation(ring) for ring in rings]
        # A mixed-sign saddle has an inner loop touching its outer loop.
        # Its two children occupy the inner disk and the gap between loops.
        nested = [_inside(rings[1], rings[0][1]), _inside(rings[0], rings[1][1])]
        if all(nested) or (any(nested) != (signs[0] != signs[1])):
            raise ValueError("saddle loop rotations are incompatible with their embedding")
        inner = nested.index(True) if any(nested) else None
        sign[i] = signs[1 - inner] if inner is not None else signs[0]
        face_signs[i] = signs
        for j, point in enumerate(points):
            if i == j:
                continue
            inside = [ray for ray, ring in enumerate(rings) if _inside(ring, point.position)]
            if inside:
                if len(inside) == 2 and inner is None:
                    raise ValueError("two sibling lobes overlap")
                containers[j][i] = inner if len(inside) == 2 else inside[0]

    region_id = [f"{p.kind}-{i}" for i, p in enumerate(points)]
    children = {i: [None, None] for i in saddles}
    roots = []
    for j, enclosing in enumerate(containers):
        if not enclosing:
            roots.append(j)
            continue
        parent = max(enclosing, key=lambda i: len(containers[i]))
        if set(containers[parent]) != set(enclosing) - {parent}:
            raise ValueError("saddle faces do not form a containment hierarchy")
        face = enclosing[parent]
        if children[parent][face] is not None or sign[j] != face_signs[parent][face]:
            raise ValueError("a saddle face has ambiguous content or incompatible circulation")
        children[parent][face] = region_id[j]
    if len(roots) != 1 or any(child is None for pair in children.values() for child in pair):
        raise ValueError("expected one outermost region and one region in each saddle face")
    enclosure = None
    if domain == "auto":
        enclosure = enclosing_band(field, points)
        expected_rotation = "-" if enclosure.kind == "sublevel" else "+"
        if sign[roots[0]] != expected_rotation:
            raise ValueError("outer circulation disagrees with the certified regular level")
    regions = {region_id[i]: {"kind": p.kind, "sign": sign[i]} for i, p in enumerate(points)}
    for i, pair in children.items():
        regions[region_id[i]]["children"] = pair
    diagram = {"schema": "planar-saddle-diagram-v1",
               "root": {"kind": "open_disk", "region": region_id[roots[0]]}, "regions": regions}
    decode_planar_diagram(diagram)
    return diagram, enclosure
