"""Ordinary and boundary-relative radial landscapes of a marked height tree.

For an anchor a, take g=|H-a| on each continuous monotone band. For r>0
its open sublevel set is exactly H^{-1}((a-r,a+r)). Compute both H_0 of this
set and H_0 relative to the physical boundary point when it belongs to that
set (over any fixed field). Insert a zero inside each band straddling a.
For the relative channel add a ghost born below zero; join the mark to it
at g(mark), then discard the ghost's essential bar. The remaining intervals
give the relative module: each component away from the ghost is a basis
element, and joining the ghost sends that element to zero. The ordinary
channel retains its one essential interval with landscape (r-birth)_+.

The closed lower-star sweep and the open filtration have identical numerical
barcode endpoints, with different endpoint inclusion conventions. In the
open module the radius-zero section is empty. Landscape tents are continuous
and take their limiting value zero there.

Why the sup-norm bound holds: restricting a marked epsilon-interleaving to
concentric intervals gives maps from radius r to r+epsilon. Linearization
gives the ordinary module; preservation of the marked basis element makes
the maps descend to its quotient, the relative module. Both round trips
descend as well. Extend by zero for nonpositive radii. Every rank persisting
from r-t to r+t on one side factors through the opposite module from
r-t+epsilon to r+t-epsilon for t>epsilon. By the rank definition of the
landscape and symmetry this bounds each landscape ordinate's change by
epsilon. Taking the infimum bounds the sup norm of the stacked samples by
the marked interleaving distance. Anchors, radii and units must be common.
The bound applies to input trees; a signal-to-tree or flow-to-tree bound
requires its own hypotheses. A finite grid need not separate all trees.

For an upper-cap profile lift this has a useful special case. At a<C,
every nonempty component below a+r remains connected and nonempty after
cutting off heights <=a-r: it has a unique ascending direction to its top.
These component bijections commute with inclusions. Hence a finite ordinary
sublevel bar (b,d) becomes (max(0,b-a), d-a) when d>a, and otherwise
vanishes. The relative channel additionally truncates the ordinary essential
bar at C-a. At a>=C the descending sweep stays connected as soon as the cap
enters. Thus these profiles are PD-based controls, including the essential
birth and common cap; neither channel recovers extra merge attachments.
"""

from fractions import Fraction
from math import isfinite

import numpy as np

from .records import ProfileRecords


def _energy(value):
    if isinstance(value, np.generic):
        value = value.item()
    if type(value) not in (int, float, Fraction) or (type(value) is float and not isfinite(value)):
        raise ValueError("energy coordinates must be finite real numbers")
    return value


def _barcode_function(source, cap):
    if isinstance(source, ProfileRecords):
        if cap is None:
            raise ValueError("profile lifts need an explicit common upper cap")
        cap = _energy(cap)
        if cap <= source.maximum:
            raise ValueError("the shared cap must exceed every observation in this profile")
        return lambda a: _profile_barcodes(source, cap, a)
    from ..disk_pcot import DiskPCOT

    if not isinstance(source, DiskPCOT):
        raise TypeError("expected DiskPCOT or ProfileRecords")
    if cap is not None:
        raise ValueError("DiskPCOT already supplies its physical boundary")
    data = source.heights, source.edges, source.boundary
    return lambda a: _barcodes(data, a)


def _profile_barcodes(source, cap, anchor):
    if (
        isinstance(anchor, Fraction)
        or isinstance(cap, Fraction)
        or any(isinstance(h, Fraction) for h in source.heights)
        or all(type(h) is int for h in source.heights)
    ):
        anchor, cap, minimum = map(Fraction, (anchor, cap, source.essential_birth))
        pairs = ((Fraction(b), Fraction(d)) for b, d, _ in source.triples)
    else:
        minimum = source.essential_birth
        pairs = ((b, d) for b, d, _ in source.triples)
    if anchor >= cap:
        return ((anchor - cap, None),), ()
    birth = max(0, minimum - anchor)
    finite = sorted((max(0, b - anchor), d - anchor) for b, d in pairs if d > anchor)
    ordinary = tuple(finite) + ((birth, None),)
    relative = tuple(sorted([*finite, (birth, cap - anchor)]))
    return ordinary, relative


def _barcodes(data, anchor):
    heights, edges, boundary = data
    # Preserve exact rational comparisons on the disk carrier. The native
    # float path also permits bulk experiments with machine-float observations.
    if isinstance(anchor, Fraction) or any(isinstance(h, Fraction) for h in heights):
        anchor = Fraction(anchor)
        heights = tuple(map(Fraction, heights))
    values = [abs(h - anchor) for h in heights]
    if any(type(v) is float and not isfinite(v) for v in values):
        raise ValueError("radial height differences must be finite")
    events = []
    for lo, hi in edges:
        if heights[lo] < anchor < heights[hi]:
            cut = len(values)
            values.append(0)
            events.extend(((values[lo], lo, cut), (values[hi], cut, hi)))
        else:
            events.append((max(values[lo], values[hi]), lo, hi))

    # A single ordered event list serves both sweeps. All edges lie above
    # their endpoints. Ties produce only zero bars or indistinguishable
    # elder births, so their processing order does not affect the diagrams.
    ghost = len(values)
    events.append((values[boundary], boundary, ghost))
    events.sort(key=lambda event: event[0])
    births = values + [-1]

    def sweep(relative):
        parent = list(range(ghost + 1))

        def find(v):
            while parent[v] != v:
                parent[v] = parent[parent[v]]
                v = parent[v]
            return v

        finite = []
        for height, a, b in events:
            if b == ghost and not relative:
                continue
            x, y = find(a), find(b)
            if x == y:
                continue
            if births[x] > births[y]:
                x, y = y, x
            if births[y] < height:
                finite.append((births[y], height))
            parent[y] = x
        finite.sort()
        if not relative:
            finite.append((min(values), None))
        return tuple(finite)

    return sweep(False), sweep(True)


def marked_barcodes(source, anchor, *, cap=None):
    """Return (ordinary, relative) bars as (radial birth, death or None).

    ProfileRecords are lifted with the caller's specified common cap. These
    scalar merge trees can include multifurcations. A physical boundary is
    already present in a genuine DiskPCOT, including mixed-saddle disks.
    """
    return _barcode_function(source, cap)(_energy(anchor))


def marked_landscape(source, anchors, radii, layers=2, *, cap=None):
    """Return physical energy ordinates shaped (2, anchors, layers, radii).

    First channel ordinary, second relative. Sample order is preserved.
    Finite tents are max(0,min(r-b,d-r)); ranks start with the largest.
    Pick an admissible shared cap before evaluating a collection of profile
    lifts. No individual cap or data normalization is selected here.
    """
    if type(layers) is not int or layers <= 0:
        raise ValueError("layers must be a positive integer")
    anchors = tuple(map(_energy, anchors))
    radii = tuple(map(_energy, radii))
    if not anchors or not radii or any(r < 0 for r in radii):
        raise ValueError("use at least one anchor and one nonnegative radius")
    r = np.asarray(radii, dtype=float)
    if not np.all(np.isfinite(r)):
        raise ValueError("sampled radii must fit a finite float array")
    result = np.zeros((2, len(anchors), layers, len(r)))
    diagrams = _barcode_function(source, cap)
    # On exact trees do the small differences before conversion to output
    # floats, preserving narrow tents even at large rational coordinates.
    exact = any(isinstance(v, Fraction) for v in (*anchors, *radii, *source.heights)) or all(
        type(v) is int for v in source.heights
    )
    if exact:
        exact_radii = tuple(map(Fraction, radii))
    for i, anchor in enumerate(anchors):
        for channel, bars in enumerate(diagrams(anchor)):
            if not bars:
                continue
            if exact:
                endpoints = [(Fraction(b), None if d is None else Fraction(d)) for b, d in bars]
                for j, radius in enumerate(exact_radii):
                    heights = sorted(
                        (
                            max(0, radius - b if d is None else min(radius - b, d - radius))
                            for b, d in endpoints
                        ),
                        reverse=True,
                    )
                    top = min(layers, len(heights))
                    result[channel, i, :top, j] = heights[:top]
                continue
            b = np.array([float(birth) for birth, _ in bars])[:, None]
            d = np.array([float(death) if death is not None else np.inf for _, death in bars])[
                :, None
            ]
            tents = np.maximum(0.0, np.minimum(r - b, d - r))
            top = min(layers, len(bars))
            result[channel, i, :top] = np.sort(tents, axis=0)[-top:][::-1]
    return result
