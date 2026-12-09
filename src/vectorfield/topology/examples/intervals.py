"""Small exact sample graphs for inspecting finite Reeb interval diagrams.

These examples specify vertex values and adjacency directly. No scalar-field
interpolation, artificial critical point, flow classification, or COT label is
inferred. A constant sampled boundary is a property of these synthetic data,
not a guarantee about an unknown smooth field between the samples.
"""

from dataclasses import dataclass
from fractions import Fraction

from ..domain import RectilinearMesh


@dataclass(frozen=True)
class RawExample:
    """Immutable input graph and its explicit sampling/model metadata.

    ``shape`` is (ny, nx) for row-major grids, or None for an abstract graph.
    ``constant_boundary_samples`` means the boundary vertices have one common
    value. It is not a claim of recovered smooth no-flux dynamics.
    """

    name: str
    values: tuple[int | Fraction, ...]
    edges: tuple[tuple[int, int], ...]
    description: str
    shape: tuple[int, int] | None
    boundary_semantics: str
    adjacency: str

    def __post_init__(self) -> None:
        values = tuple(self.values)
        edges = tuple(tuple(edge) for edge in self.edges)
        shape = None if self.shape is None else tuple(self.shape)
        if not values or any(type(value) not in (int, Fraction) for value in values):
            raise ValueError("raw examples require nonempty exact int/Fraction values")
        if any(len(edge) != 2 or any(type(v) is not int or not 0 <= v < len(values)
                                     for v in edge) or edge[0] == edge[1] for edge in edges):
            raise ValueError("edges must contain two distinct valid integer vertex indices")
        if shape is not None and (len(shape) != 2
                                  or any(type(n) is not int or n < 1 for n in shape)
                                  or shape[0] * shape[1] != len(values)):
            raise ValueError("shape must be (ny, nx) and match the number of values")
        object.__setattr__(self, "values", values)
        object.__setattr__(self, "edges", edges)
        object.__setattr__(self, "shape", shape)


def _collared_strip(
    name: str, center: tuple[int | Fraction, ...], description: str,
) -> RawExample:
    """Place a center row between two constant rows, using raw axial edges."""
    nx = len(center)
    mesh = RectilinearMesh(tuple(range(nx)), (-1, 0, 1))
    values = (8,) * nx + center + (8,) * nx
    return RawExample(name, values, mesh.axial_edges, description, (3, nx),
                      "constant_boundary_samples", "axial")


def hierarchy_examples() -> tuple[RawExample, RawExample]:
    """Return chain/balanced samples with identical finite H0 persistence.

    Both finite diagrams are {(1,4), (3,5), (2,6)}, but their finite Reeb
    posets have different attachments. Each 9-by-3 input has eight quotient
    classes and seven covers. Its twenty boundary vertices form the height-8
    class. These are combinatorial statements, not inferred center/saddle types.
    """
    chain = _collared_strip(
        "hierarchy_chain", (8, 0, 4, 1, 5, 3, 6, 2, 8),
        "Same H0 diagram as the balanced example; joins occur successively at heights 4, 5, 6.",
    )
    balanced = _collared_strip(
        "hierarchy_balanced", (8, 0, 4, 1, 6, 2, 5, 3, 8),
        "Same H0 diagram as the chain example; two branches join separately at 4 and 5, then at 6.",
    )
    return chain, balanced


def saddle_swap_examples(
    delta: Fraction = Fraction(1, 10),
) -> tuple[RawExample, RawExample]:
    """Return left-first/right-first raw join patterns with exact heights.

    The historical 'saddle swap' name identifies the model family, not a
    certified smooth dynamical type. Each poset has a connector of energy span
    2*delta between heights 4-delta and 4+delta. This span is not a proved
    PCOT stability radius. A Fraction is required to avoid float conversion.
    """
    if type(delta) is not Fraction:
        raise TypeError("delta must be an exact Fraction")
    if not 0 < delta < 1:
        raise ValueError("delta must lie strictly between 0 and 1")
    left_first = _collared_strip(
        "saddle_left_first", (8, 0, 4-delta, 1, 4+delta, 2, 8),
        f"Left join first: internal connector from 4-{delta} to 4+{delta}; no smooth saddle type inferred.",
    )
    right_first = _collared_strip(
        "saddle_right_first", (8, 0, 4+delta, 1, 4-delta, 2, 8),
        f"Right join first: internal connector from 4-{delta} to 4+{delta}; no smooth saddle type inferred.",
    )
    return left_first, right_first


def resolution_chain(count: int = 11) -> RawExample:
    """A sampled monotone path with fixed energy span 1 and exact rational steps.

    Increasing count adds regular samples, not branches. A lossless interval
    display may place them on one interval [0,1] while retaining their identities
    and intermediate heights. Small adjacent gaps are not short-lived features.
    """
    if type(count) is not int or count < 2:
        raise ValueError("count must be an integer >= 2")
    values = tuple(Fraction(i, count-1) for i in range(count))
    edges = tuple((i, i+1) for i in range(count-1))
    return RawExample(
        f"resolution_chain_{count}", values, edges,
        "Monotone sample chain: energy span stays 1 as sample gaps shrink; regular samples remain recorded.",
        None, "graph_only", "path",
    )


def checkerboard_example() -> RawExample:
    """A 2-by-2 axial graph whose finite Reeb cover graph is a four-cycle.

    Adding diagonal sample edges changes the discrete model. The cycle is not
    evidence of a hole in the filled square or of a recovered continuous orbit.
    """
    mesh = RectilinearMesh((0, 1), (0, 1))
    return RawExample(
        "checkerboard_axial", (0, 2, 2, 0), mesh.axial_edges,
        "Axial checkerboard: four quotient classes and four covers; adjacency is part of the input.",
        (2, 2), "cropped", "axial",
    )
