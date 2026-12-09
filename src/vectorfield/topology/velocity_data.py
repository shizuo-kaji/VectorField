"""Read rectilinear velocity snapshots and sample the analytic benchmark flows."""

from math import isfinite

from .domain import RectilinearMesh, linspace
from .velocity_grid import VelocityGrid


def _numbers(values, name):
    if not isinstance(values, list) or any(type(v) not in (int, float) for v in values):
        raise ValueError(f"{name} must be a JSON array of numbers")
    try:
        result = tuple(map(float, values))
    except OverflowError as exc:
        raise ValueError(f"{name} contains a number outside floating-point range") from exc
    if not all(map(isfinite, result)):
        raise ValueError(f"{name} contains a nonfinite number")
    return result


def velocity_grid_from_dict(data: dict) -> VelocityGrid:
    """Rows are in ascending y, columns in ascending x; u=dx/dt and v=dy/dt."""
    required = {"schema", "x", "y", "u", "v"}
    optional = {"periodic", "periods", "boundary_semantics"}
    if (not isinstance(data, dict) or not required <= data.keys()
            or data.keys() - required - optional or data["schema"] != "velocity-grid-v1"):
        raise ValueError("expected velocity-grid-v1 with x, y, u and v")
    periodic = data.get("periodic", [False, False])
    periods = data.get("periods", [None, None])
    if (not isinstance(periodic, list) or len(periodic) != 2 or any(type(p) is not bool for p in periodic)
            or not isinstance(periods, list) or len(periods) != 2):
        raise ValueError("periodic and periods must each be two-element arrays")
    periods = tuple(None if p is None else _numbers([p], "periods")[0] for p in periods)
    semantics = data.get("boundary_semantics", "none" if all(periodic) else "cropped")
    if not isinstance(semantics, str):
        raise ValueError("boundary_semantics must be a string")  # noqa: TRY004
    mesh = RectilinearMesh(_numbers(data["x"], "x"), _numbers(data["y"], "y"),
                           tuple(periodic), periods, semantics)
    ny, nx = mesh.shape

    def component(name):
        rows = data[name]
        if (not isinstance(rows, list) or len(rows) != ny
                or any(not isinstance(row, list) or len(row) != nx for row in rows)):
            raise ValueError(f"{name} must have {ny} rows of {nx} samples")
        return tuple(value for row in rows for value in _numbers(row, name))

    return VelocityGrid(mesh, component("u"), component("v"))


def velocity_example(name: str, reverse: bool = False) -> dict:
    """Sample velocities alone; the JSON contains no critical points or connections."""
    from .examples.ribbon import doublewell_example, triplewell_example

    orientation = -1 if reverse else 1
    if name == "duffing":
        velocity = doublewell_example(orientation=orientation).vector_field
        x = linspace(-2, 2, 33)
    elif name == "triplewell":
        velocity = triplewell_example(orientation=orientation).vector_field
        x = linspace(-2.25, 2.25, 73)
    else:
        raise ValueError(f"unknown velocity example {name!r}")
    y = linspace(-1.5, 1.5, 33)
    rows = [[velocity(a, b) for a in x] for b in y]
    return {"schema": "velocity-grid-v1", "x": list(x), "y": list(y),
            "u": [[u for u, _ in row] for row in rows],
            "v": [[v for _, v in row] for row in rows]}
