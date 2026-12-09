"""Reproducible local patches and combinatorial counterexamples."""

from math import isfinite, pi, sin

from ..domain import RectilinearMesh, ScalarField, linspace


def saddle_center_patch(t: float, nx: int = 65, ny: int = 33) -> ScalarField:
    """Cropped local normal form, NOT a closed/no-flux flow.

    For 0<t<1 the smooth critical points (+/-sqrt(t),0) are inside the crop,
    with critical-value gap 4*t**1.5/3. The PL sample need not attain this gap
    exactly. Boundary-born H0 components must be distinguished from this pair.
    """
    mesh = RectilinearMesh(linspace(-1, 1, nx), linspace(-1, 1, ny))
    return ScalarField.sample(mesh, lambda x, y: x**3 / 3 - t*x + y*y / 2,
                              f"saddle_center_t={t:g}")


def well_strip(levels: tuple[float, ...], ny: int = 9) -> ScalarField:
    """2D PL strip with a center row realizing the specified 1D path filtration.

    Values at (i,y) are levels[i]+y**2. Triangulated PL interpolation (not a
    smooth interpolation) defines the actual field. Vertical contraction to
    y=0 preserves sublevels, so its H0 agrees with the center-row path.
    """
    if ny < 3 or ny % 2 != 1:
        raise ValueError("ny must be odd and >=3, to include y=0")
    mesh = RectilinearMesh(tuple(range(len(levels))), linspace(-3, 3, ny))
    return ScalarField.sample(mesh, lambda x, y: levels[int(x)] + y*y,
                              "multiwell_cropped_strip")


def saddle_swap(delta: float, ny: int = 9) -> tuple[ScalarField, ScalarField]:
    if not 0 < delta < 1:
        raise ValueError("delta must be in (0,1)")
    return (well_strip((8, 0, 4-delta, 1, 4+delta, 2, 8), ny),
            well_strip((8, 0, 4+delta, 1, 4-delta, 2, 8), ny))


def equal_diagram_different_hierarchy(ny: int = 9) -> tuple[ScalarField, ScalarField]:
    """Both finite diagrams are {(1,4),(3,5),(2,6)}; trees differ.

    Chain: ((A0,B1),D3), then C2. Balanced: (A0,B1) and (C2,D3).
    """
    return (well_strip((8, 0, 4, 1, 5, 3, 6, 2, 8), ny),
            well_strip((8, 0, 4, 1, 6, 2, 5, 3, 8), ny))


def noisy_field(field: ScalarField, amplitude: float, frequency: int) -> ScalarField:
    if not isfinite(amplitude) or amplitude < 0 or type(frequency) is not int or frequency < 1:
        raise ValueError("nonnegative amplitude and positive frequency required")
    x0, x1 = field.mesh.x[0], field.mesh.x[-1]
    y0, y1 = field.mesh.y[0], field.mesh.y[-1]
    if any(field.mesh.periodic) or field.mesh.boundary_semantics != "cropped":
        raise ValueError("this example noise is defined only on cropped nonperiodic grids")
    values = tuple(h + amplitude*sin(2*pi*frequency*(x-x0)/(x1-x0))
                   *sin(2*pi*frequency*(y-y0)/(y1-y0))
                   for h, (x, y) in zip(field.values, field.mesh.vertices))
    return ScalarField(field.mesh, values, f"{field.name}_noise={amplitude:g}")
