"""Exact finite audits and rank obstructions for raw band pre-cosheaves.

The naturality/interleaving of identity-induced maps on a fixed graph is a
general theorem.  ``audit_interleaving`` checks its implementation on a finite
representative interval grid; it is not an intrinsic distance solver and does
not infer continuous-flow topology from samples.

For epsilon >= 0, a necessary condition for an epsilon interleaving is

    |image(F(I) -> F(I^{2 epsilon}))| <= |G(I^epsilon)|,

and the reverse inequality with F and G exchanged.  Indeed the indicated map
must factor through G(I^epsilon).  A returned obstruction therefore disproves
an epsilon interleaving even when the input graphs differ.  Absence of this
obstruction does NOT establish an interleaving or an optimal distance.

Endpoint representatives include each exact shifted critical value and two
rational points in every complementary gap and exterior interval.  Two points
are needed to represent a nonempty interval whose endpoints lie in the same
gap.  These are query boundaries, never interpolated graph values or newly
inserted vertices.  All arithmetic uses Fraction, including the exact binary
value of any float accepted by the core.
"""

from __future__ import annotations

import itertools
from collections.abc import Iterable
from dataclasses import dataclass
from fractions import Fraction
from functools import cache

from .band_connectivity import (
    ComponentMap,
    OpenInterval,
    RawBandConnectivity,
    SameGraphInterleaving,
    exact_scalar,
    vertex_induced_map,
)
from .reeb_order import Scalar


class AuditFailure(AssertionError):
    """A concrete roundtrip or naturality comparison failed on the grid."""


@dataclass(frozen=True)
class InterleavingAudit:
    """Counts of exact finite implementation checks, not a distance value."""

    epsilon: Fraction
    endpoint_count: int
    interval_count: int
    roundtrip_checks: int
    naturality_checks: int
    passed: bool

    @property
    def checks(self) -> int:
        return self.roundtrip_checks + self.naturality_checks


@dataclass(frozen=True)
class RankObstruction:
    """A failed necessary condition at the specified epsilon and interval.

    ``left_to_right`` means the image of the left structure map is larger
    than the middle right section; ``right_to_left`` is the reverse test.
    This excludes an epsilon interleaving, without asserting whether an
    interleaving distance's infimum could equal epsilon without attainment.
    """

    interval: OpenInterval
    direction: str
    source_image_size: int
    target_count: int
    epsilon: Fraction


def _epsilon(value: Scalar) -> Fraction:
    epsilon = exact_scalar(value)
    if epsilon < 0:
        raise ValueError("epsilon must be nonnegative")
    return epsilon


def representative_endpoints(
    fields: Iterable[RawBandConnectivity], epsilon: Scalar
) -> tuple[Fraction, ...]:
    """Return exact endpoint strata representatives for shifts 0, eps, 2eps.

    All h(v) +/- {0, epsilon, 2 epsilon} values are included.  Each finite
    gap contributes its one-third and two-thirds points.  Each exterior gap
    contributes two points spaced one unit outside its finite boundary; the
    particular exterior spacing has no meaning beyond representing that gap.
    ``fields`` must contain at least one nonempty raw finite graph object.
    """
    radius = _epsilon(epsilon)
    field_tuple = tuple(fields)
    if not field_tuple or any(not isinstance(field, RawBandConnectivity) for field in field_tuple):
        raise ValueError("fields must be a nonempty iterable of RawBandConnectivity objects")
    shifts = (-2 * radius, -radius, Fraction(0), radius, 2 * radius)
    critical = sorted({height + shift for field in field_tuple for height in field.values for shift in shifts})
    if not critical:
        raise ValueError("at least one observed vertex value is required")
    representatives = set(critical)
    representatives.update((critical[0] - 2, critical[0] - 1, critical[-1] + 1, critical[-1] + 2))
    for left, right in itertools.pairwise(critical):
        gap = right - left
        representatives.update((left + gap / 3, left + 2 * gap / 3))
    return tuple(sorted(representatives))


def _grid(
    fields: Iterable[RawBandConnectivity], epsilon: Scalar, max_intervals: int
) -> tuple[tuple[Fraction, ...], int]:
    if type(max_intervals) is not int or max_intervals < 1:
        raise ValueError("max_intervals must be a positive integer")
    endpoints = representative_endpoints(fields, epsilon)
    count = len(endpoints) * (len(endpoints) - 1) // 2
    if count > max_intervals:
        raise ValueError(
            f"representative grid has {count} intervals, exceeding max_intervals={max_intervals}"
        )
    return endpoints, count


def _equal_maps(
    first: ComponentMap,
    second: ComponentMap,
    stage: str,
    direction: str,
    interval: OpenInterval,
    target_interval: OpenInterval | None = None,
) -> None:
    if first != second:
        context = f"{stage} failed ({direction}) at {interval}"
        if target_interval is not None:
            context += f" included in {target_interval}"
        raise AuditFailure(context)


def audit_interleaving(
    certificate: SameGraphInterleaving, max_intervals: int = 100000
) -> InterleavingAudit:
    """Check both roundtrips and grid-cover naturality squares exactly.

    Every a < b from the representative endpoint grid is queried.  Naturality
    is tested in both directions for each single-step outward movement of
    either endpoint.  These checks generate all inclusions within this grid.
    The global statement for arbitrary intervals follows from the vertex-map
    theorem, not from sampling a numerical grid.

    The report is returned only when every comparison passes.  A discrepancy
    raises AuditFailure; invalid inputs or an oversized grid raise ValueError.
    Query maps are cached only during this call.  Runtime/storage still scale
    with the grid size and finite graph size; this is a small reference audit.
    """
    if not isinstance(certificate, SameGraphInterleaving):
        raise TypeError("certificate must be a SameGraphInterleaving")
    radius = _epsilon(certificate.epsilon)
    endpoints, interval_count = _grid((certificate.left, certificate.right_aligned), radius, max_intervals)
    @cache
    def section(field: RawBandConnectivity, interval: OpenInterval):
        return field.query(interval)

    @cache
    def forward(interval: OpenInterval) -> ComponentMap:
        mapping = certificate.forward(interval)
        if (
            mapping.source != section(certificate.left, interval)
            or mapping.target != section(certificate.right_aligned, interval.expanded(radius))
        ):
            raise AuditFailure(f"forward section endpoints do not match the certificate at {interval}")
        return mapping

    @cache
    def backward(interval: OpenInterval) -> ComponentMap:
        mapping = certificate.backward(interval)
        if (
            mapping.source != section(certificate.right_aligned, interval)
            or mapping.target != section(certificate.left, interval.expanded(radius))
        ):
            raise AuditFailure(f"backward section endpoints do not match the certificate at {interval}")
        return mapping

    roundtrips = 0
    naturality = 0

    for left_index in range(len(endpoints) - 1):
        for right_index in range(left_index + 1, len(endpoints)):
            interval = OpenInterval(endpoints[left_index], endpoints[right_index])
            expanded = interval.expanded(radius)
            first_forward = forward(interval)
            shifted_backward = backward(expanded)
            _equal_maps(
                first_forward.then(shifted_backward),
                vertex_induced_map(first_forward.source, shifted_backward.target),
                "roundtrip", "left_to_right_to_left", interval,
            )
            first_backward = backward(interval)
            shifted_forward = forward(expanded)
            _equal_maps(
                first_backward.then(shifted_forward),
                vertex_induced_map(first_backward.source, shifted_forward.target),
                "roundtrip", "right_to_left_to_right", interval,
            )
            roundtrips += 2

            larger_intervals = []
            if left_index > 0:
                larger_intervals.append(OpenInterval(endpoints[left_index - 1], endpoints[right_index]))
            if right_index + 1 < len(endpoints):
                larger_intervals.append(OpenInterval(endpoints[left_index], endpoints[right_index + 1]))
            for larger in larger_intervals:
                for direction, first, second in (
                    ("left_to_right", first_forward, forward(larger)),
                    ("right_to_left", first_backward, backward(larger)),
                ):
                    source_inclusion = vertex_induced_map(first.source, second.source)
                    target_inclusion = vertex_induced_map(first.target, second.target)
                    _equal_maps(
                        first.then(target_inclusion), source_inclusion.then(second),
                        "naturality", direction, interval, larger,
                    )
                    naturality += 1
    return InterleavingAudit(radius, len(endpoints), interval_count, roundtrips, naturality, True)


def find_rank_obstruction(
    left: RawBandConnectivity,
    right: RawBandConnectivity,
    epsilon: Scalar,
    max_intervals: int = 100000,
) -> RankObstruction | None:
    """Find a section-image rank obstruction at one prescribed epsilon.

    Different graphs, vertex labels, and vertex counts are allowed.  No input
    vertex correspondence is needed.  Both directions of the necessary
    factorization inequality are checked.  Sections and maps depend only on
    endpoint strata cut out by the shifted observed values, represented by
    this finite grid.  A witness proves nonexistence of an epsilon interleaving;
    None is inconclusive about existence and never an estimated distance.
    """
    radius = _epsilon(epsilon)
    endpoints, _ = _grid((left, right), radius, max_intervals)

    @cache
    def section(field: RawBandConnectivity, interval: OpenInterval):
        return field.query(interval)

    for left_index in range(len(endpoints) - 1):
        for right_index in range(left_index + 1, len(endpoints)):
            interval = OpenInterval(endpoints[left_index], endpoints[right_index])
            middle = interval.expanded(radius)
            outer = interval.expanded(2 * radius)
            for direction, source, target in (
                ("left_to_right", left, right),
                ("right_to_left", right, left),
            ):
                image_size = vertex_induced_map(section(source, interval), section(source, outer)).image_size
                target_count = len(section(target, middle).components)
                if image_size > target_count:
                    return RankObstruction(interval, direction, image_size, target_count, radius)
    return None
