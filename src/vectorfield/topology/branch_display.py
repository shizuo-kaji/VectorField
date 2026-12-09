"""A connection-preserving branch barcode for an already known merge tree.

The unlabelled finite (birth, death) pairs are ordinary H0 persistence.  The
surviving parent and attachment height add the incidence lost by that PD.
Together they reconstruct this restricted height tree up to regular edge
subdivision.  No general COT completeness, stable branch matching, or stable
fixed-pixel embedding is asserted.  Equal leaf births are explicitly rejected
instead of introducing an arbitrary vertex-ID tie break.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from fractions import Fraction

from .orbit_tree import OrbitTree


@dataclass(frozen=True)
class Branch:
    """One elder-rule trajectory, with source paths kept only for inspection."""

    id: int
    birth: Fraction
    death: Fraction | None
    display_end: Fraction
    parent_survivor: int | None
    attachment_height: Fraction | None
    source_vertices: tuple[int, ...]
    source_edges: tuple[tuple[int, int], ...]

    @property
    def lifetime(self) -> Fraction | None:
        return None if self.death is None else self.death - self.birth

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "birth": str(self.birth),
            "death": None if self.death is None else str(self.death),
            "display_end": str(self.display_end),
            "parent_survivor": self.parent_survivor,
            "attachment_height": (None if self.attachment_height is None
                                  else str(self.attachment_height)),
            "source_vertices": list(self.source_vertices),
            "source_edges": [list(edge) for edge in self.source_edges],
        }


@dataclass(frozen=True)
class BranchDisplay:
    branches: tuple[Branch, ...]
    boundary_height: Fraction
    orientation: int

    def finite_pairs(self) -> tuple[tuple[Fraction, Fraction], ...]:
        return tuple((b.birth, b.death) for b in self.branches if b.death is not None)

    def depth_first_order(self) -> tuple[int, ...]:
        """A deterministic row layout; its row coordinates are not invariants."""
        _validate(self)
        children = {b.id: [] for b in self.branches}
        lookup = {b.id: b for b in self.branches}
        for b in self.branches:
            if b.parent_survivor is not None:
                children[b.parent_survivor].append(b.id)
        for ids in children.values():
            ids.sort(key=lambda i: (lookup[i].attachment_height, lookup[i].birth))
        root = next(b.id for b in self.branches if b.death is None)
        order, pending = [], [root]
        while pending:
            item = pending.pop()
            order.append(item)
            pending.extend(reversed(children[item]))
        return tuple(order)

    def to_dict(self) -> dict:
        _validate(self)
        return {
            "schema": "connected-branch-display-v1",
            "scope": "known merge tree; reconstruction modulo regular subdivision",
            "stability": "unlabelled H0 PD only; no stable rows or parent labels asserted",
            "boundary_height": str(self.boundary_height),
            "orientation": self.orientation,
            "branches": [branch.to_dict() for branch in self.branches],
            "essential_convention": "death=null; display_end is the physical boundary cap",
        }

    def to_numeric_atoms(self) -> dict:
        """Encode finite branches by (birth, death, parent birth), without IDs.

        Distinct births identify attachment targets numerically.  The exact
        triples, essential birth, cap, and orientation reconstruct this
        restricted height tree modulo regular subdivision.  Their numerical
        coordinates or rendered colors are not asserted to be stable.
        Source paths and source vertex/edge IDs are intentionally omitted.
        """
        _validate(self)
        lookup = {branch.id: branch for branch in self.branches}
        essential = next(branch for branch in self.branches if branch.death is None)
        return {
            "schema": "connected-branch-atoms-v1",
            "finite_atoms": [
                {"birth": str(branch.birth), "death": str(branch.death),
                 "parent_birth": str(lookup[branch.parent_survivor].birth)}
                for branch in sorted(self.branches, key=lambda b: b.birth)
                if branch.death is not None
            ],
            "essential": {"birth": str(essential.birth), "death": None},
            "boundary_height": str(self.boundary_height),
            "orientation": self.orientation,
        }


def _validate(display: BranchDisplay) -> None:
    """Validate the reconstruction data independently of source provenance."""
    if type(display.boundary_height) is not Fraction:
        raise ValueError("boundary height must be an exact Fraction")
    if type(display.orientation) is not int or display.orientation not in (-1, 1):
        raise ValueError("orientation must be +1 or -1")
    branches = display.branches
    if not branches:
        raise ValueError("at least one branch is required")
    if any(type(b.id) is not int for b in branches):
        raise ValueError("branch IDs must be integers")
    lookup = {b.id: b for b in branches}
    if len(lookup) != len(branches):
        raise ValueError("branch IDs must be unique")
    if len({b.birth for b in branches}) != len(branches):
        raise ValueError("equal leaf births are unsupported by this display")
    roots = 0
    for branch in branches:
        if type(branch.birth) is not Fraction or type(branch.display_end) is not Fraction:
            raise ValueError("branch heights must be exact Fractions")
        if not branch.birth < branch.display_end <= display.boundary_height:
            raise ValueError("each branch needs a positive height interval below the cap")
        if branch.death is None:
            roots += 1
            if (branch.parent_survivor is not None or branch.attachment_height is not None
                    or branch.display_end != display.boundary_height):
                raise ValueError("the essential branch ends only at the display cap")
        else:
            if (type(branch.death) is not Fraction
                    or type(branch.attachment_height) is not Fraction
                    or branch.death != branch.display_end
                    or branch.attachment_height != branch.death):
                raise ValueError("finite branches attach at their exact death height")
            if type(branch.parent_survivor) is not int or branch.parent_survivor not in lookup:
                raise ValueError("finite branches need an existing survivor parent")
            parent = lookup[branch.parent_survivor]
            if not (parent.birth < branch.birth < branch.death < parent.display_end):
                raise ValueError("the older survivor must be alive above the attachment")
    if roots != 1:
        raise ValueError("a connected tree needs exactly one essential branch")


def decompose_branches(tree: OrbitTree) -> BranchDisplay:
    """Partition source edges into elder-rule branches without reading COT words.

    A dying branch includes its merge vertex as the last source vertex.  The
    surviving branch includes that same vertex, so source vertices may overlap;
    source edges partition the original edge set exactly.  Branch IDs are the
    increasing ranks of the distinct leaf births, not the input vertex IDs.
    """
    tree.validate()
    children = tree.children
    leaves = sorted((v for v, kids in enumerate(children) if not kids),
                    key=tree.heights.__getitem__)
    if len({tree.heights[v] for v in leaves}) != len(leaves):
        raise ValueError("equal leaf births are unsupported; no ID tie breaking")
    births = [tree.heights[v] for v in leaves]
    vertex_paths = [[v] for v in leaves]
    edge_paths: list[list[tuple[int, int]]] = [[] for _ in leaves]
    deaths: list[Fraction | None] = [None] * len(leaves)
    parents: list[int | None] = [None] * len(leaves)
    active = {v: i for i, v in enumerate(leaves)}
    for vertex in sorted(range(len(tree.heights)), key=tree.heights.__getitem__):
        if not children[vertex]:
            continue
        incoming = []
        for child in children[vertex]:
            branch = active[child]
            incoming.append(branch)
            edge_paths[branch].append((child, vertex))
            vertex_paths[branch].append(vertex)
        survivor = min(incoming, key=births.__getitem__)
        for branch in incoming:
            if branch != survivor:
                deaths[branch] = tree.heights[vertex]
                parents[branch] = survivor
        active[vertex] = survivor
    cap = tree.heights[tree.boundary]
    branches = tuple(Branch(
        i, birth, deaths[i], cap if deaths[i] is None else deaths[i],
        parents[i], deaths[i], tuple(vertex_paths[i]), tuple(edge_paths[i]),
    ) for i, birth in enumerate(births))
    display = BranchDisplay(branches, cap, tree.orientation)
    _validate(display)
    return display


def reconstruct_tree(display: BranchDisplay) -> OrbitTree:
    """Reconstruct incidence using only bar endpoints and parent attachments.

    Source IDs, source edges, source vertex paths, and any original object are
    deliberately unused.  Regular unary subdivisions are not reconstructed.
    Simultaneous attachments to the same parent at the same height identify
    one multiway merge, rather than silently resolving it into binary events.
    """
    _validate(display)
    branches = {b.id: b for b in display.branches}
    heights = {b.id: {b.birth, b.display_end} for b in display.branches}
    for branch in display.branches:
        if branch.parent_survivor is not None:
            heights[branch.parent_survivor].add(branch.death)
    points = [(i, h) for i in sorted(heights) for h in sorted(heights[i])]
    representatives = {point: point for point in points}

    def find(point):
        while representatives[point] != point:
            representatives[point] = representatives[representatives[point]]
            point = representatives[point]
        return point

    for branch in display.branches:
        if branch.parent_survivor is not None:
            left = find((branch.id, branch.death))
            right = find((branch.parent_survivor, branch.death))
            representatives[left] = right
    groups: dict[tuple[int, Fraction], list[tuple[int, Fraction]]] = {}
    for point in points:
        groups.setdefault(find(point), []).append(point)
    ordered = sorted(groups, key=lambda p: (p[1], min(q[0] for q in groups[p])))
    indices = {key: i for i, key in enumerate(ordered)}
    edges = []
    for branch_id, values in heights.items():
        ordered_values = sorted(values)
        for lower, upper in itertools.pairwise(ordered_values):
            edges.append((indices[find((branch_id, lower))],
                          indices[find((branch_id, upper))]))
    essential = next(b for b in branches.values() if b.death is None)
    boundary = indices[find((essential.id, display.boundary_height))]
    return OrbitTree(tuple(point[1] for point in ordered), tuple(edges), boundary,
                     display.orientation)


def _parse_exact_height(encoded: object) -> Fraction:
    if type(encoded) is not str:
        raise ValueError("atom heights must be canonical rational strings")
    try:
        value = Fraction(encoded)
    except (ValueError, ZeroDivisionError) as error:
        raise ValueError("invalid exact atom height") from error
    if str(value) != encoded:
        raise ValueError("atom heights must be canonical rational strings")
    return value


def reconstruct_from_atoms(payload: dict) -> OrbitTree:
    """Read ID-free exact triples and reconstruct the restricted height tree.

    No source tree, source paths, cached COT words, or branch IDs are accepted.
    Equal birth values are unsupported because they do not uniquely identify
    a parent through its birth coordinate.  Essential death remains None;
    the boundary cap is distinct metadata rather than a finite death.
    """
    keys = {"schema", "finite_atoms", "essential", "boundary_height", "orientation"}
    if (type(payload) is not dict or set(payload) != keys
            or payload["schema"] != "connected-branch-atoms-v1"):
        raise ValueError("expected the complete connected-branch-atoms-v1 schema")
    if type(payload["finite_atoms"]) is not list:
        raise ValueError("finite_atoms must be a list")
    essential = payload["essential"]
    if (type(essential) is not dict or set(essential) != {"birth", "death"}
            or essential["death"] is not None):
        raise ValueError("essential must contain its birth and death=None")
    orientation = payload["orientation"]
    if type(orientation) is not int or orientation not in (-1, 1):
        raise ValueError("orientation must be +1 or -1")
    cap = _parse_exact_height(payload["boundary_height"])
    root_birth = _parse_exact_height(essential["birth"])
    parsed = [(root_birth, None, None)]
    for atom in payload["finite_atoms"]:
        if type(atom) is not dict or set(atom) != {"birth", "death", "parent_birth"}:
            raise ValueError("each finite atom needs birth, death, and parent_birth only")
        parsed.append(tuple(_parse_exact_height(atom[field])
                            for field in ("birth", "death", "parent_birth")))
    if len({atom[0] for atom in parsed}) != len(parsed):
        raise ValueError("duplicate birth values cannot identify distinct branches")
    parsed.sort(key=lambda atom: atom[0])
    ids = {birth: i for i, (birth, _, _) in enumerate(parsed)}
    branches = []
    for i, (birth, death, parent_birth) in enumerate(parsed):
        if parent_birth is not None and parent_birth not in ids:
            raise ValueError("parent_birth must identify an existing branch")
        parent = None if parent_birth is None else ids[parent_birth]
        branches.append(Branch(i, birth, death, cap if death is None else death,
                               parent, death, (), ()))
    return reconstruct_tree(BranchDisplay(tuple(branches), cap, orientation))


def pd_collision_examples() -> tuple[OrbitTree, OrbitTree]:
    """Return comb and balanced trees with identical ordinary H0 diagrams.

    Both finite PDs are {(3,4), (2,5), (1,6)} and essential birth is 0.  Their
    rooted binary shapes, and thus the restricted interior COT words, differ.
    These are combinatorial height-tree fixtures, not sampled-flow extractions.
    """
    heights = tuple(range(8))
    comb = OrbitTree(heights, ((2, 4), (3, 4), (1, 5), (4, 5),
                              (0, 6), (5, 6), (6, 7)), 7)
    balanced = OrbitTree(heights, ((0, 4), (3, 4), (1, 5), (2, 5),
                                  (4, 6), (5, 6), (6, 7)), 7)
    return comb, balanced
