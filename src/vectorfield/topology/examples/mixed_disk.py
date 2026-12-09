"""A planar Hamiltonian with nested homoclinic loops and opposite rotations.

H = (x² + y² − 7)²/4 + 6x is proper. Criticality implies y=0, since
x²+y²=7 gives H_x=6. On the x-axis H_x=(x+3)(x−1)(x−2), and at each
root the Hessian is diagonal with entries 3x²−7 and x²−7. This gives a
minimum at −3, a maximum at 1 and a saddle at 2. Their levels are
−17, 15 and 57/4. The regular cap H=16 bounds a disk.

The sublevel grows from a disk into an annulus at the saddle; the maximum
fills its hole. At the saddle the single lower band touches both loops,
one upper band surrounds the maximum, and the other leads to the cap.
The ribbon and its attachments encode this analytic incidence directly.
"""

from dataclasses import dataclass
from fractions import Fraction

from ..disk_ribbon import MorseDiskRibbon
from ..ribbon_graph import RibbonGraph
from ..ribbon_orbit import BandAttachment, CriticalRibbonFiber


@dataclass(frozen=True)
class MixedDiskExample:
    orbit: MorseDiskRibbon

    @staticmethod
    def hamiltonian(x, y):
        return Fraction(1, 4) * (x * x + y * y - 7) ** 2 + 6 * x

    def vector_field(self, x, y):
        radial = x * x + y * y - 7
        orientation = self.orbit.orientation
        return orientation * y * radial, -orientation * (x * radial + 6)


def mixed_disk_example(*, orientation: int = 1) -> MixedDiskExample:
    """Return the analytic disk with minimum, saddle, maximum and cap IDs 0..3."""
    # In counterclockwise order the darts at (2,0) point NW, SW, SE, NE.
    # NW–SW closes around the maximum; SE–NE forms the enclosing loop.
    # Boundary walks (0,2), (1,), (3,) meet min, max and cap, respectively.
    ribbon = RibbonGraph(alpha=(1, 0, 3, 2), sigma=(1, 2, 3, 0))
    fiber = CriticalRibbonFiber(
        vertex=1, ribbon=ribbon,
        attachments=(BandAttachment(0, 0), BandAttachment(1, 1), BandAttachment(2, 3)),
    )
    return MixedDiskExample(MorseDiskRibbon(
        heights=(-17, Fraction(57, 4), 15, 16),
        edges=((0, 1), (1, 2), (1, 3)),
        boundary=3, orientation=orientation, fibers=(fiber,),
    ))
