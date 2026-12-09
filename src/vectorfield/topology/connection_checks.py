"""Flux and stream-function consistency checks on candidate separatrices."""

import itertools
from bisect import bisect_left, bisect_right
from math import floor, fsum, ulp


def _breakpoints(start, end, axis, period):
    """Split an oriented segment at every crossed grid line in the lifted chart."""
    lo, hi = sorted((start, end))
    interior = []
    if period is None:
        interior.extend(axis[bisect_right(axis, lo):bisect_left(axis, hi)])
    else:
        first = floor((lo - axis[0]) / period)
        last = floor((hi - axis[0]) / period)
        for copy in range(first, last + 1):
            shift = copy * period
            interior.extend(x + shift for x in axis if lo < x + shift < hi)
    if end < start:
        interior.reverse()
    return [start, *interior, end]


def _trapezoids(knots, velocity_component):
    previous = velocity_component(knots[0])
    for a, b in itertools.pairwise(knots):
        following = velocity_component(b)
        yield (0.5 * previous + 0.5 * following) * (b - a)
        previous = following


class ConnectionChecks:
    """Use the sampled velocity model, independently of endpoint proximity."""

    def __init__(self, grid):
        self.grid = grid
        self.lo, self.hi = grid.divergence_bounds
        self.max_u = float(max(abs(grid.u.min()), abs(grid.u.max())))
        self.max_v = float(max(abs(grid.v.min()), abs(grid.v.max())))

    def rejection(self, source_xy, lifted_target_xy, length, *, homoclinic, contractible):
        # No flux crosses a contractible homoclinic loop. Its enclosed
        # integral of divergence must therefore vanish (also on the lift).
        if homoclinic and contractible and (self.lo > 0 or self.hi < 0):
            return "one_signed_divergence"
        if source_xy == lifted_target_xy:
            return None

        x0, y0 = source_xy
        x1, y1 = lifted_target_xy
        mesh = self.grid.mesh
        limits_x = _breakpoints(x0, x1, mesh.x, mesh.periods[0])
        limits_y = _breakpoints(y0, y1, mesh.y, mesh.periods[1])
        # Integrate -v dx + u dy along an L-shaped path. Each segment on
        # a coordinate line is affine, so its trapezoid integral is exact
        # for the bilinear field, up to floating point evaluation.
        horizontal = _trapezoids(limits_x, lambda x: -self.grid.velocity(x, y0)[1])
        vertical = _trapezoids(limits_y, lambda y: self.grid.velocity(x1, y)[0])
        residual = fsum((*horizontal, *vertical))
        # With the horizontal baseline y0 this primitive has H_y = u and
        # H_x = -v + integral(y0,y) div V dy. The latter error accumulates
        # over at most the travelled length. Include slack for polyline
        # length approximation and floating-point cancellation.
        travel = 2 * length
        height = travel if mesh.periodic[1] else min(travel, mesh.y[-1] - mesh.y[0])
        bound = max(abs(self.lo), abs(self.hi)) * travel * height
        # Interpolating opposite-signed samples can lose absolute precision
        # even when the resulting trapezoid or its entire sum is near zero.
        scale = abs(x1-x0) * self.max_v + abs(y1-y0) * self.max_u
        endpoint_error = (max(ulp(x0), ulp(x1)) * self.max_v +
                          max(ulp(y0), ulp(y1)) * self.max_u)
        if abs(residual) > bound + 32 * (ulp(scale) + endpoint_error):
            return "different_stream_levels"
        return None
