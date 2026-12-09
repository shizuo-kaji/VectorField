"""An exact regular-level gap for a Hamiltonian bilinear velocity crop."""

from dataclasses import dataclass
from fractions import Fraction

from .velocity_grid import VelocityGrid


@dataclass(frozen=True)
class EnclosingBand:
    """Boundary and critical extrema bounding an interior regular level."""

    kind: str
    level: Fraction
    critical_extreme: Fraction
    boundary_extreme: Fraction

    def to_dict(self):
        return {"kind": self.kind, "level": str(self.level),
                "critical_extreme": str(self.critical_extreme),
                "boundary_extreme": str(self.boundary_extreme)}


def _primitives(axis, values):
    result = [Fraction(0)]
    for a, b, va, vb in zip(axis, axis[1:], values, values[1:]):
        result.append(result[-1] + (b - a) * (va + vb) / 2)
    return result


def _edge_values(start, width, derivative_a, derivative_b):
    """Values at both ends and the interior stationary point of a quadratic."""
    yield start
    yield start + width * (derivative_a + derivative_b) / 2
    if derivative_a * derivative_b < 0:
        fraction = derivative_a / (derivative_a - derivative_b)
        yield start + width * fraction * derivative_a / 2


def enclosing_band(grid: VelocityGrid, equilibria) -> EnclosingBand:
    """Find a level strictly between *all* critical values and the crop rim.

    Exact cellwise zero divergence for bilinear velocity implies a single k
    with u = k X + U(Y), v = V(X) - k Y, where X,Y start at the lower-left
    corner. The corresponding stream function (zero at that corner) is
    integral(U) - integral(V) + k X Y. All quantities in this calculation
    are fractions of the binary floating-point inputs. Face nesting and
    single-disk eligibility are checked by planar_diagram_from_connections.
    """
    mesh = grid.mesh
    if any(mesh.periodic) or mesh.boundary_semantics != "cropped":
        raise ValueError("automatic enclosure requires a nonperiodic velocity crop")
    if not equilibria or any(eq.kind not in ("center", "saddle") for eq in equilibria):
        raise ValueError("automatic enclosure requires isolated interior centers and saddles")
    # Along any regular orbit the vector field has index one. This prevents
    # treating a collection of disjoint disks as one enclosing orbit.
    if sum(1 if eq.kind == "center" else -1 for eq in equilibria) != 1:
        raise ValueError("the equilibria do not have the total index of one disk")
    x0, y0 = Fraction(mesh.x[0]), Fraction(mesh.y[0])
    x = [Fraction(value) - x0 for value in mesh.x]
    y = [Fraction(value) - y0 for value in mesh.y]
    nx, ny = len(x), len(y)
    u_samples, v_samples = grid._components
    u = [Fraction(u_samples[j * nx]) for j in range(ny)]
    v = [Fraction(value) for value in v_samples[:nx]]
    k = (Fraction(u_samples[nx - 1]) - u[0]) / x[-1]
    if not k:
        U, V = grid.u.reshape(ny, nx), grid.v.reshape(ny, nx)
        compatible = (U == U[:, :1]).all() and (V == V[:1]).all()
    else:
        kx, ky = [k * value for value in x], [k * value for value in y]
        compatible = all(u_samples[j*nx + i] == u[j] + kx[i] and v_samples[j*nx + i] == v[i] - ky[j]
                         for j in range(ny) for i in range(nx))
    if not compatible:
        raise ValueError("the bilinear velocity samples do not have an exact Hamiltonian enclosure")

    f, g = _primitives(y, u), _primitives(x, v)

    def value(i, j):
        return f[j] - g[i] + k * x[i] * y[j]

    boundary = []
    for j in (0, ny - 1):
        for i in range(nx - 1):
            boundary.extend(_edge_values(value(i, j), x[i+1] - x[i],
                                         k * y[j] - v[i], k * y[j] - v[i+1]))
    for i in (0, nx - 1):
        for j in range(ny - 1):
            boundary.extend(_edge_values(value(i, j), y[j+1] - y[j],
                                         k * x[i] + u[j], k * x[i] + u[j+1]))

    # Solve for exact stationary points, including ones that were rounded
    # for reporting by the velocity detector. Shared edge roots occur once.
    critical = {}
    for i, j in grid._candidate_cells():
        dy = y[j+1] - y[j]
        uy = (u[j+1] - u[j]) / dy
        dx = x[i+1] - x[i]
        vx = (v[i+1] - v[i]) / dx
        det = -k*k - uy*vx
        u0, v0 = k*x[i] + u[j], v[i] - k*y[j]
        if not det:
            if k*v0 != vx*u0 or uy*v0 != -k*u0:
                continue  # parallel zero lines with distinct offsets
            raise ValueError("cannot enclose a degenerate zero of the affine cell field")
        s = (k*u0 + uy*v0) / det
        t = (vx*u0 - k*v0) / det
        if 0 <= s <= dx and 0 <= t <= dy:
            critical[x[i] + s, y[j] + t] = (value(i, j) + u0*t - v0*s +
                                            (uy*t*t - vx*s*s) / 2 + k*s*t)
    if len(critical) != len(equilibria):
        raise ValueError("exact and traced critical point counts differ")
    high, rim_low = max(critical.values()), min(boundary)
    if high < rim_low:
        return EnclosingBand("sublevel", (high + rim_low) / 2, high, rim_low)
    low, rim_high = min(critical.values()), max(boundary)
    if rim_high < low:
        return EnclosingBand("superlevel", (low + rim_high) / 2, low, rim_high)
    raise ValueError("no regular-level gap separates all critical values from the observed rim")
