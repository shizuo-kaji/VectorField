"""Exact raw-band functor experiments and interleaving certificates.

This is a finite-data comparison core, not a COT extractor or an optimizer
for the intrinsic interleaving distance. Query endpoints are not samples.
"""

from __future__ import annotations

import argparse
import itertools
import json
from dataclasses import asdict
from fractions import Fraction
from pathlib import Path

from ..band_audit import audit_interleaving, find_rank_obstruction
from ..band_connectivity import OpenInterval, RawBandConnectivity, identity_interleaving
from ..interval_diagram import interval_diagram
from ..metrics import bottleneck_distance
from ..persistence import lower_star_h0
from ..reeb_order import discrete_reeb_poset
from .intervals import hierarchy_examples, saddle_swap_examples


def _json_safe(value):
    if isinstance(value, Fraction):
        return str(value)
    if isinstance(value, dict):
        return {key: _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    return value


def finite_presentation(field: RawBandConnectivity) -> dict:
    """All nonempty contiguous level blocks and generating inclusions.

    An interval selecting no levels has the empty component set and unique
    outgoing maps. That case is stored once, without arbitrary endpoints.
    Together with the exact critical levels this encodes every raw query.
    The representative cuts below are query boundaries only.
    """
    levels = sorted(set(field.values))
    cuts = ([levels[0] - 1]
            + [(left + right)/2 for left, right in itertools.pairwise(levels)]
            + [levels[-1] + 1])
    intervals = {(i, j): OpenInterval(cuts[i], cuts[j+1])
                 for i in range(len(levels)) for j in range(i, len(levels))}
    states, maps = [], []
    for (i, j), interval in intervals.items():
        states.append({"block": [i, j], "representative_query": [interval.lower, interval.upper],
                       "components": field.query(interval).components})
        for target in ((i-1, j), (i, j+1)):
            if target in intervals:
                morphism = field.inclusion(interval, intervals[target])
                maps.append({"source": [i, j], "target": list(target), "images": morphism.images})
    return _json_safe({"critical_levels": levels, "empty_block": {"components": []},
                       "states": states, "generating_maps": maps})


def _field(field):
    return _json_safe({"values": field.values, "edges": field.edges,
                       "presentation": finite_presentation(field)})


def _pair(left, right, *, mod_constant=True):
    certificate = identity_interleaving(left, right, mod_constant=mod_constant)
    audit = audit_interleaving(certificate)
    return _json_safe({
        "certified_upper_bound": certificate.epsilon,
        "right_additive_shift": certificate.right_shift,
        "upper_bound_scope": "additive quotient" if mod_constant else "unshifted",
        "upper_bound_method": "identity vertex correspondence; not an intrinsic optimum",
        "audit": asdict(audit),
        "left": _field(left), "right_unaligned": _field(right),
    })


def _band_endpoints(field):
    return tuple(band.extent for band in
                 interval_diagram(discrete_reeb_poset(field.values, field.edges)).bands)


def build_report():
    tiny = []
    edges = ((0, 1), (1, 2), (1, 3))
    baseline = RawBandConnectivity((0, 1, 2, 1), edges)
    for denominator in (16, 256, 4096):
        epsilon = Fraction(1, denominator)
        perturbed = RawBandConnectivity((0, 1, 2, 1-epsilon), edges)
        record = _pair(baseline, perturbed)
        endpoint_distance = bottleneck_distance(_band_endpoints(baseline), _band_endpoints(perturbed))
        aligned_endpoints = tuple((b + Fraction(1, 2), d + Fraction(1, 2))
                                  for b, d in _band_endpoints(perturbed))
        aligned_endpoint_distance = bottleneck_distance(_band_endpoints(baseline), aligned_endpoints)
        assert endpoint_distance == 1
        assert aligned_endpoint_distance == 0.5
        assert Fraction(record["certified_upper_bound"]) == epsilon/2
        record.update(input_sup_error=str(epsilon), endpoint_bottleneck=endpoint_distance,
                      endpoint_bottleneck_mod_constant=aligned_endpoint_distance,
                      endpoint_alignment_proof="analytic bound: additive shift 1/2 attains the global infimum over constant shifts",
                      old_band_endpoints=_json_safe(_band_endpoints(baseline)),
                      new_band_endpoints=_json_safe(_band_endpoints(perturbed)))
        tiny.append(record)

    chain, balanced = hierarchy_examples()
    left = RawBandConnectivity(chain.values, chain.edges)
    right = RawBandConnectivity(balanced.values, balanced.edges)
    hierarchy = _pair(left, right)
    epsilon = Fraction(1, 4)
    witness = find_rank_obstruction(left, right, epsilon)
    assert witness is not None
    query = OpenInterval(Fraction(3, 2), Fraction(11, 2))
    rank = left.inclusion(query, query.expanded(2*epsilon)).image_size
    target_count = len(right.query(query.expanded(epsilon)).components)
    assert (rank, target_count) == (3, 2)
    h0_left = lower_star_h0(left.values, left.edges)
    h0_right = lower_star_h0(right.values, right.edges)
    pairs_left = [(pair.birth, pair.death) for pair in h0_left.finite_pairs]
    pairs_right = [(pair.birth, pair.death) for pair in h0_right.finite_pairs]
    assert pairs_left == pairs_right
    hierarchy.update({"finite_h0_common": pairs_left,
                      "noninterleaving_scale": str(epsilon),
                      "certified_lower_bound": str(epsilon),
                      "lower_bound_scope": "unshifted",
                      "lower_bound_meaning": "no epsilon-interleaving; infimum distance >= epsilon",
                      "additive_quotient_lower_bound": str(epsilon),
                      "additive_quotient_lower_bound_proof": "analytic lower bound uniform over all additive shifts, not a generic gauge solver",
                      "automatically_found_obstruction": _json_safe(asdict(witness)),
                      "readable_obstruction": {"query": ["3/2", "11/2"],
                                               "source_inclusion_image_size": rank,
                                               "target_component_count": target_count}})

    saddles = []
    for delta in (Fraction(1, 10), Fraction(1, 100)):
        a, b = saddle_swap_examples(delta)
        pair = _pair(RawBandConnectivity(a.values, a.edges), RawBandConnectivity(b.values, b.edges))
        assert Fraction(pair["certified_upper_bound"]) == 2*delta
        pair["delta"] = str(delta)
        saddles.append(pair)

    # Induced-band connectivity is not a cosheaf on ordinary open intervals.
    edge = RawBandConnectivity((0, 2), ((0, 1),))
    cover = [OpenInterval(-1, Fraction(3, 2)), OpenInterval(Fraction(1, 2), 3)]
    overlap, union = OpenInterval(Fraction(1, 2), Fraction(3, 2)), OpenInterval(-1, 3)
    cover_counts = [len(edge.query(i).components) for i in cover]
    overlap_count = len(edge.query(overlap).components)
    union_count = len(edge.query(union).components)
    assert (cover_counts, overlap_count, union_count) == ([1, 1], 0, 1)

    cycle_values = (0, 1, 2, 1)
    cycle_edges = ((0, 1), (1, 2), (2, 3), (3, 0))
    cycle = RawBandConnectivity(cycle_values, cycle_edges)
    quotient = discrete_reeb_poset(cycle_values, cycle_edges)
    quotient_field = RawBandConnectivity(quotient.heights, quotient.cover_relations)
    middle = OpenInterval(Fraction(1, 2), Fraction(3, 2))
    raw_count = len(cycle.query(middle).components)
    quotient_count = len(quotient_field.query(middle).components)
    assert (raw_count, quotient_count) == (2, 1)

    # A connected-band invariant need not remember redundant graph edges.
    path = RawBandConnectivity((0, 1, 2), ((0, 1), (1, 2)))
    triangle = RawBandConnectivity((0, 1, 2), ((0, 1), (1, 2), (0, 2)))
    assert finite_presentation(path) == finite_presentation(triangle)

    sparse = RawBandConnectivity((0, 1), ((0, 1),))
    dense = RawBandConnectivity((0, Fraction(1, 2), 1), ((0, 1), (1, 2)))
    sampling_obstruction = find_rank_obstruction(sparse, dense, Fraction(1, 4))
    assert sampling_obstruction is not None

    return {
        "schema": "persistent-cot.band-connectivity-experiments/v1",
        "number_encoding": "exact rational strings, except explicitly identified H0/bottleneck baselines",
        "scope": "raw induced-band component functors; no COT decorations or interpolation",
        "tiny_branch": tiny,
        "same_h0_different_hierarchy": hierarchy,
        "saddle_exchange": saddles,
        "scope_diagnostics": {
            "cosheaf_failure": {"values": [0, 2], "cover_components": cover_counts,
                                "overlap_components": overlap_count, "union_components": union_count,
                                "local_colimit_components": 2},
            "uda_quotient_information_loss": {"raw_middle_components": raw_count,
                                               "quotient_middle_components": quotient_count},
            "path_and_triangle_same_functor": True,
            "monotone_path_sampling": {"sparse_values": ["0", "1"],
                                       "dense_values": ["0", "1/2", "1"],
                                       "exact_distance_in_this_subclass": "1/2",
                                       "reason": "finite observed-height Hausdorff distance theorem",
                                       "obstruction_at_1_over_4": _json_safe(asdict(sampling_obstruction))},
        },
        "limitations": ["identity certificates give upper bounds, not the optimal intrinsic distance",
                        "rank obstructions prove nonexistence only; their absence proves nothing",
                        "the raw functor is generally not a cosheaf and is not Uda's Reeb poset",
                        "COT local types, cyclic order and a continuous-flow reconstruction theorem are absent"],
    }


def main(*, default_output=Path("results/band_connectivity.json")):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=default_output)
    args = parser.parse_args()
    report = build_report()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    comparisons = report["tiny_branch"] + [report["same_h0_different_hierarchy"]] + report["saddle_exchange"]
    queries = sum(item["audit"]["interval_count"] for item in comparisons)
    print(f"Wrote {args.output}; {len(comparisons)} comparison certificates, {queries} finite query checks")


if __name__ == "__main__":
    main()
