"""Trace and cross-check numerical separatrices of a sampled velocity field."""

from __future__ import annotations

import itertools
from bisect import bisect_left, bisect_right
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field, replace
from math import dist, hypot, isfinite, ulp
from types import MappingProxyType

from .connection_checks import ConnectionChecks
from .velocity_grid import Equilibrium, VelocityGrid

Point = tuple[float, float]
_SADDLES = {"saddle", "boundary_saddle"}


@dataclass(frozen=True)
class Branch:
    saddle: int
    manifold: str
    ray: int
    status: str
    reason: str
    target: int | None
    target_ray: int | None
    points: tuple[Point, ...]


@dataclass(frozen=True)
class SaddleConnection:
    source: int
    target: int
    unstable_ray: int
    stable_ray: int
    kind: str
    winding: tuple[int, int]
    path_error: float
    points: tuple[Point, ...]


@dataclass(frozen=True)
class Extraction:
    equilibria: tuple[Equilibrium, ...]
    branches: tuple[Branch, ...]
    connections: tuple[SaddleConnection, ...]
    parameters: Mapping[str, int | float]
    domain: Mapping[str, object] = field(default_factory=dict)

    def __post_init__(self):
        # Trace metadata consists of scalars and coordinate tuples. Copy the
        # two dictionaries so a retained constructor argument cannot edit it.
        object.__setattr__(self, "parameters", MappingProxyType(dict(self.parameters)))
        object.__setattr__(self, "domain", MappingProxyType(dict(self.domain)))

    def to_dict(self) -> dict:
        return {
            "schema": "saddle-connections-v1",
            "model": "piecewise-bilinear-velocity",
            "method": "reciprocal-numerical-tracing",
            "domain": dict(self.domain),
            "equilibria": [dict(id=i, **asdict(eq)) for i, eq in enumerate(self.equilibria)],
            "branches": [asdict(branch) for branch in self.branches],
            "connections": [asdict(edge) for edge in self.connections],
            "parameters": dict(self.parameters),
        }


def _advance(p, direction, step):
    return p[0] + step * direction[0], p[1] + step * direction[1]


def _rk4(unit_velocity, p, step):
    k1 = unit_velocity(p)
    k2 = unit_velocity(_advance(p, k1, step / 2))
    k3 = unit_velocity(_advance(p, k2, step / 2))
    k4 = unit_velocity(_advance(p, k3, step))
    direction = tuple((k1[d] + 2 * k2[d] + 2 * k3[d] + k4[d]) / 6 for d in (0, 1))
    return _advance(p, direction, step)


def _exit_point(p, q, bounds):
    """First nonperiodic wall crossed by the accepted segment."""
    crossings = []
    for i, limits in enumerate(bounds):
        if limits is None:
            continue
        if q[i] < limits[0]:
            crossings.append(((limits[0] - p[i]) / (q[i] - p[i]), i, limits[0]))
        elif q[i] > limits[1]:
            crossings.append(((limits[1] - p[i]) / (q[i] - p[i]), i, limits[1]))
    if crossings:
        fraction, normal, wall = min(crossings)
        hit = [p[d] + fraction * (q[d] - p[d]) for d in (0, 1)]
        hit[normal] = wall
        return tuple(hit)
    return None


def _outward_ray(offset, rays):
    """Which ray of the opposite manifold does the incoming trace approach?"""
    norm = hypot(*offset)
    if norm == 0 or not rays:
        return None
    cosines = [(offset[0]*x + offset[1]*y) / norm for x, y in rays]
    nearest = max(range(len(rays)), key=cosines.__getitem__)
    return nearest if cosines[nearest] >= 0.85 else None


class _EquilibriumIndex:
    """Search a horizontal coordinate window, splitting it at periodic seams."""

    def __init__(self, grid, eqs):
        self.order = sorted(range(len(eqs)), key=lambda i: eqs[i].position[0])
        self.x = [eqs[i].position[0] for i in self.order]
        self.period = grid.mesh.periods[0]
        self.origin = grid.mesh.x[0]

    def near(self, p, radius):
        x = p[0]
        if self.period:
            if 2 * radius >= self.period:
                yield from self.order
                return
            x = self.origin + (x - self.origin) % self.period
        lo, hi = x - radius, x + radius
        intervals = [(lo, hi)]
        if self.period:
            if lo <= self.origin:
                intervals.append((lo + self.period, self.origin + self.period))
            elif hi >= self.origin + self.period:
                intervals.append((self.origin, hi - self.period))
        for lo, hi in intervals:
            begin, end = bisect_left(self.x, lo), bisect_right(self.x, hi)
            yield from self.order[begin:end]


class _Tracer:
    def __init__(self, grid, eqs, index, radii, params):
        self.grid = grid
        self.eqs = eqs
        self.index = index
        self.radii = radii
        self.params = params
        mesh = grid.mesh
        self.bounds = tuple(None if periodic else (axis[0], axis[-1]) for axis, periodic
                            in zip((mesh.x, mesh.y), mesh.periodic))

    def trace(self, source, manifold, ray):
        cfg = self.params
        eq = self.eqs[source]
        direction = getattr(eq, manifold)[ray]
        time_sign = 1 if manifold == "unstable" else -1
        radius = self.radii[source]
        seed = min(radius / 16, self.grid.min_spacing * 1e-4, cfg["max_length"] / 16)
        points = [eq.position]

        def result(status, reason, target=None, target_ray=None):
            return Branch(source, manifold, ray, status, reason, target, target_ray, tuple(points))

        p = _advance(eq.position, direction, seed)
        if p == eq.position or _exit_point(eq.position, p, self.bounds) is not None:
            return result("unresolved", "launch_unresolved")
        points.append(p)
        length = seed
        left_source = False
        next_step = cfg["step"]
        outside_stage = False

        def unit_velocity(point):
            nonlocal outside_stage
            # A trial RK stage can cross a cropped edge before we locate the
            # exit. Clamp only for evaluating that stage; clip the final trace.
            x, y = point
            if self.bounds[0] is not None:
                x = min(max(x, self.bounds[0][0]), self.bounds[0][1])
            if self.bounds[1] is not None:
                y = min(max(y, self.bounds[1][0]), self.bounds[1][1])
            if (x, y) != point:
                outside_stage = True
            vx, vy = self.grid.velocity(x, y)
            norm = hypot(vx, vy)
            if norm == 0:
                raise ArithmeticError
            return time_sign * vx / norm, time_sign * vy / norm

        for _ in range(cfg["max_steps"]):
            nearest = float("inf")
            if not left_source:
                left_source = hypot(*self.grid.delta(eq.position, p)) > 2 * radius
            # Farther equilibria cannot constrain either the capture radius
            # or this step's bound h <= 0.4 * distance.
            reach = max(cfg["capture_radius"], 2.5 * next_step)
            for target in self.index.near(p, reach):
                other = self.eqs[target]
                offset = self.grid.delta(other.position, p)
                distance = hypot(*offset)
                nearest = min(nearest, distance)
                if target == source and not left_source:
                    continue
                if distance > self.radii[target]:
                    continue
                if other.kind not in _SADDLES:
                    if other.kind == "boundary" and self.grid.mesh.boundary_semantics == "cropped":
                        return result("boundary", "cropped_equilibrium", target)
                    return result("unresolved", "non_saddle_equilibrium", target)
                opposite = other.stable if time_sign == 1 else other.unstable
                receiving = _outward_ray(offset, opposite)
                if receiving is None:
                    return result("unresolved", "target_ray_mismatch", target)
                if length + distance > cfg["max_length"] + 8 * ulp(cfg["max_length"]):
                    return result("unresolved", "length_limit", target)
                return result("unresolved", "unconfirmed_endpoint", target, receiving)

            remaining = cfg["max_length"] - length
            if remaining <= 0:
                return result("unresolved", "length_limit")
            h = min(next_step, 0.4 * nearest, remaining)
            # Double a half-step to estimate the spatial integration error.
            for _attempt in range(32):
                if h <= 0:
                    return result("unresolved", "spatial_resolution")
                try:
                    full = _rk4(unit_velocity, p, h)
                    outside_stage = False
                    half = _rk4(unit_velocity, p, h / 2)
                    q = _rk4(unit_velocity, half, h / 2)
                    error = dist(full, q)
                except ArithmeticError:
                    error = float("inf")
                if error <= cfg["integration_tolerance"]:
                    exit_at = None
                    if outside_stage:
                        exit_at = _exit_point(p, half, self.bounds) or _exit_point(half, q, self.bounds)
                    else:
                        # q is the RK update, not necessarily an evaluated stage.
                        exit_at = _exit_point(half, q, self.bounds)
                    # An intermediate stage outside the crop with both ends
                    # inside could hide a short excursion. Resolve it locally.
                    if not outside_stage or exit_at is not None:
                        break
                h *= 0.5
            else:
                return result("unresolved", "integration_error")

            if exit_at is not None:
                if exit_at != p:
                    points.append(exit_at)
                if self.grid.mesh.boundary_semantics == "cropped":
                    return result("boundary", "left_crop")
                return result("unresolved", "crossed_no_flux_wall")
            if q == p:
                return result("unresolved", "spatial_resolution")
            points.append(q)
            p = q
            length += h
            next_step = min(cfg["step"], 2 * h)
        return result("unresolved", "step_limit")


def _closed_endpoint(branch, eqs, mesh):
    end = eqs[branch.target].position
    winding = tuple(round((branch.points[-1][i] - end[i]) / period) if period else 0
                    for i, period in enumerate(mesh.periods))
    lifted = tuple(coord + turns * (period or 0.0)
                   for coord, turns, period in zip(end, winding, mesh.periods))
    return (*branch.points, lifted), winding


def _arclength(points):
    lengths = [0.0]
    for a, b in itertools.pairwise(points):
        lengths.append(lengths[-1] + dist(a, b))
    return lengths


def _along(points, lengths, fraction):
    length = fraction * lengths[-1]
    index = min(max(bisect_left(lengths, length), 1), len(points) - 1)
    segment = lengths[index] - lengths[index - 1]
    t = (length - lengths[index - 1]) / segment if segment else 0.0
    p, q = points[index - 1], points[index]
    return p[0] + t * (q[0] - p[0]), p[1] + t * (q[1] - p[1])


def _path_error(forward, backward):
    """Max distance under normalized arclength pairing, at all polyline knots."""
    left, right = _arclength(forward), _arclength(backward)
    maximum = 0.0
    for path, lengths, other, other_lengths in ((forward, left, backward, right),
                                                (backward, right, forward, left)):
        for p, s in zip(path, lengths):
            maximum = max(maximum, dist(p, _along(other, other_lengths, s / lengths[-1])))
    return maximum, left[-1]


def _positive(name, value):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a positive finite number")
    return float(value)


def extract_saddle_connections(
    grid: VelocityGrid, *, max_steps: int = 12000, max_length: float | None = None,
    step: float | None = None, capture_radius: float | None = None,
    match_tolerance: float | None = None,
) -> Extraction:
    """Find numerical saddle connections in the explicit bilinear velocity model.

    Distances and step lengths are in mesh coordinate units. Capture disks
    are reduced when equilibria are close. Return one directed edge per
    reciprocal stable/unstable pair. All tested branches retain their paths
    and stopping reasons, including unresolved near misses.
    """
    if type(max_steps) is not int or max_steps <= 0:
        raise ValueError("max_steps must be a positive integer")
    spacing = grid.min_spacing
    mesh = grid.mesh
    spans = [period or axis[-1] - axis[0] for period, axis in zip(mesh.periods, (mesh.x, mesh.y))]
    step = _positive("step", 0.15 * spacing if step is None else step)
    capture = _positive("capture_radius", 0.08 * spacing if capture_radius is None else capture_radius)
    tolerance = _positive("match_tolerance", 0.008 * spacing if match_tolerance is None else match_tolerance)
    cfg = {"step": step, "capture_radius": capture, "match_tolerance": tolerance,
           "integration_tolerance": min(2e-7 * spacing, tolerance / 500),
           "max_steps": max_steps, "max_length": _positive("max_length", 8 * hypot(*spans)
                                                           if max_length is None else max_length)}
    eqs = grid.equilibria()
    domain = {"shape": mesh.shape, "periodic": mesh.periodic, "periods": mesh.periods,
              "boundary_semantics": mesh.boundary_semantics,
              "bounds": tuple((axis[0], axis[0] + period if period else axis[-1])
                              for axis, period in zip((mesh.x, mesh.y), mesh.periods))}
    if not any(eq.kind in _SADDLES for eq in eqs):
        return Extraction(eqs, (), (), cfg, domain)
    index = _EquilibriumIndex(grid, eqs)
    radii = [min(capture, min((0.2 * hypot(*grid.delta(eq.position, eqs[j].position))
                               for j in index.near(eq.position, 5 * capture) if j != i), default=capture))
             for i, eq in enumerate(eqs)]
    tracer = _Tracer(grid, eqs, index, radii, cfg)
    branches = {}
    for i, eq in enumerate(eqs):
        if eq.kind in _SADDLES:
            for manifold in ("unstable", "stable"):
                for ray in range(len(getattr(eq, manifold))):
                    branches[i, manifold, ray] = tracer.trace(i, manifold, ray)

    checks = ConnectionChecks(grid)
    edges = []
    for key, branch in tuple(branches.items()):
        if branch.manifold != "unstable" or branch.target_ray is None:
            continue
        back_key = branch.target, "stable", branch.target_ray
        back = branches[back_key]
        if (back.target, back.target_ray) != (branch.saddle, branch.ray):
            continue
        forward, winding = _closed_endpoint(branch, eqs, mesh)
        backward, back_winding = _closed_endpoint(back, eqs, mesh)
        reason = None
        if winding != tuple(-n for n in back_winding):
            reason = "winding_mismatch"
        else:
            shift = tuple(n * (period or 0.0) for n, period in zip(winding, mesh.periods))
            aligned = [(p[0] + shift[0], p[1] + shift[1]) for p in reversed(backward)]
            error, length = _path_error(forward, aligned)
            if error > tolerance:
                reason = "path_mismatch"
            else:
                reason = checks.rejection(forward[0], forward[-1], length,
                                          homoclinic=branch.saddle == branch.target,
                                          contractible=winding == (0, 0))
        if reason:
            branches[key] = replace(branch, reason=reason)
            branches[back_key] = replace(back, reason=reason)
            continue
        kind = "homoclinic" if branch.saddle == branch.target else "heteroclinic"
        edges.append(SaddleConnection(branch.saddle, branch.target, branch.ray, branch.target_ray,
                                      kind, winding, error, forward))
        branches[key] = replace(branch, status="connected", reason="reciprocal", points=forward)
        branches[back_key] = replace(back, status="connected", reason="reciprocal", points=backward)
    return Extraction(eqs, tuple(branches.values()), tuple(edges), cfg, domain)
