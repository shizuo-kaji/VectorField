"""Conditional attachment index for generic upper-boundary disk merge trees.

Given the unlabelled finite H0 pairs and essential birth, an elder may receive a
branch exactly when it was born earlier and its interval outlives the merger.
Distinct critical heights make all of these choices independent. The index
ranges over exactly that fiber of height trees, modulo regular subdivisions.
Its integer order is for lossless encoding, not a metric or stable embedding.
"""

from dataclasses import dataclass, field
from math import prod

from .branch_display import decompose_branches, reconstruct_from_atoms
from .disk_pcot import DiskPCOT
from .orbit_tree import OrbitTree, Scalar, exact_height


@dataclass(frozen=True)
class AttachmentCode:
    pairs: tuple[tuple[Scalar, Scalar], ...]
    essential_birth: Scalar
    boundary_height: Scalar
    orientation: int
    rank: int
    fiber_size: int = field(init=False, compare=False)

    def __post_init__(self):
        pairs = tuple(sorted((exact_height(b), exact_height(d)) for b, d in self.pairs))
        start, cap = exact_height(self.essential_birth), exact_height(self.boundary_height)
        if not start < cap or any(not start < b < d < cap for b, d in pairs):
            raise ValueError("need essential birth < finite birth < death < upper cap")
        if len({h for pair in pairs for h in pair}) != 2 * len(pairs):
            raise ValueError("this code requires distinct critical heights")
        if type(self.orientation) is not int or self.orientation not in (-1, 1):
            raise ValueError("orientation must be +1 or -1")
        object.__setattr__(self, "pairs", pairs)
        object.__setattr__(self, "essential_birth", start)
        object.__setattr__(self, "boundary_height", cap)
        size = prod(len(parents) for parents in self._choices())
        if type(self.rank) is not int or not 0 <= self.rank < size:
            raise ValueError("rank outside the barcode fiber")
        object.__setattr__(self, "fiber_size", size)

    def _choices(self):
        for birth, death in self.pairs:
            # Ordered by birth, with the essential branch first.
            yield (self.essential_birth, *(b for b, d in self.pairs if b < birth and d > death))

    @property
    def attachment_bits(self) -> int:
        """Minimum fixed-width budget conditional on this PD, essential, cap and orientation."""
        return (self.fiber_size - 1).bit_length()

    def attachment_payload(self) -> bytes:
        """Store the index big-endian with only the padding needed for whole bytes."""
        return self.rank.to_bytes((self.attachment_bits + 7) // 8, "big")

    @classmethod
    def from_payload(cls, pairs, essential_birth, boundary_height, orientation, payload: bytes):
        """Restore the attachment index given the unchanged PD and disk metadata."""
        if type(payload) is not bytes:
            raise ValueError("attachment payload must be bytes")
        code = cls(
            pairs, essential_birth, boundary_height, orientation, int.from_bytes(payload, "big")
        )
        if len(payload) != (code.attachment_bits + 7) // 8:
            raise ValueError("payload length does not match the barcode fiber")
        return code

    @classmethod
    def from_disk(cls, disk: DiskPCOT):
        """Read attachment targets without retaining vertex IDs or a cached cut word."""
        if not isinstance(disk, DiskPCOT):
            raise TypeError("expected an upper-boundary DiskPCOT")
        # OrbitTree validates the upper marked root and the monotone parent condition.
        tree = OrbitTree(disk.heights, disk.edges, disk.boundary, disk.orientation)
        branches = decompose_branches(tree)
        lookup = {b.id: b.birth for b in branches.branches}
        start = next(b.birth for b in branches.branches if b.death is None)
        dying = sorted((b for b in branches.branches if b.death is not None), key=lambda b: b.birth)
        pairs = tuple((b.birth, b.death) for b in dying)
        base = cls(pairs, start, branches.boundary_height, disk.orientation, 0)
        rank = 0
        place = 1
        for branch, parents in zip(dying, base._choices()):
            rank += place * parents.index(lookup[branch.parent_survivor])
            place *= len(parents)
        return cls(pairs, start, branches.boundary_height, disk.orientation, rank)

    def to_disk(self) -> DiskPCOT:
        """Decode a representative; unrecorded regular subdivisions are suppressed."""
        rank = self.rank
        atoms = []
        for (b, d), parents in zip(self.pairs, self._choices()):
            rank, digit = divmod(rank, len(parents))
            atoms.append({"birth": str(b), "death": str(d), "parent_birth": str(parents[digit])})
        tree = reconstruct_from_atoms(
            {
                "schema": "connected-branch-atoms-v1",
                "finite_atoms": atoms,
                "essential": {"birth": str(self.essential_birth), "death": None},
                "boundary_height": str(self.boundary_height),
                "orientation": self.orientation,
            }
        )
        return DiskPCOT(tree.heights, tree.edges, tree.boundary, tree.orientation)
