"""Export the proposed finite interval-diagram output and contraction audits.

python3 -m vectorfield.topology.examples.interval_report --output results/interval_output.json
"""

import argparse
import json
from datetime import datetime, timezone
from fractions import Fraction
from pathlib import Path

from ..contraction_audit import audit_event_block
from ..interval_diagram import IntervalDiagram, interval_diagram
from ..persistence import lower_star_h0
from ..reeb_order import discrete_reeb_poset
from .intervals import (
    checkerboard_example,
    hierarchy_examples,
    resolution_chain,
    saddle_swap_examples,
)


def _audit_json(audit):
    return {
        "class_ids": audit.class_ids,
        "epsilon": str(audit.epsilon),
        "observed_height_range": [str(audit.observed_min), str(audit.observed_max)],
        "minimum_flattening_radius": str(audit.minimum_flattening_radius),
        "feasible_height_window": None if audit.feasible_height_window is None else
            [str(v) for v in audit.feasible_height_window],
        "height_compatible": audit.height_compatible,
        "connected": audit.connected,
        "order_convex": audit.order_convex,
        "missing_order_intermediates": audit.missing_order_intermediates,
        "internal_cycle_rank": audit.internal_cycle_rank,
        "external_ports": audit.external_ports,
        "scope": "height compatibility only; no PCOT quotient or metric certificate",
    }


def run_interval_experiments() -> dict:
    cases = (*hierarchy_examples(), *saddle_swap_examples(),
             resolution_chain(), checkerboard_example())
    records = []
    for case in cases:
        poset = discrete_reeb_poset(case.values, case.edges)
        diagram = interval_diagram(poset)
        encoded = diagram.to_json_dict()
        restored = IntervalDiagram.from_json_dict(json.loads(json.dumps(encoded)))
        if restored.to_poset() != poset:
            raise AssertionError("interval serialization lost the original finite poset")
        h0 = lower_star_h0(case.values, case.edges)
        records.append({
            "name": case.name,
            "description": case.description,
            "source": {
                "shape": case.shape, "adjacency": case.adjacency,
                "boundary_semantics": case.boundary_semantics,
                "values_text": [str(v) for v in case.values],
                "value_types": [type(v).__name__ for v in case.values],
                "edges": case.edges,
            },
            "quotient_classes": len(poset.classes),
            "junctions": len(diagram.junctions), "bands": len(diagram.bands),
            "cover_graph_is_tree": poset.cover_graph_is_tree,
            "lossless_roundtrip_verified": True,
            "interval_diagram": encoded,
            "finite_H0_baseline_float": [(p.birth, p.death) for p in h0.finite_pairs],
        })
    saddle_audits = []
    for delta in (Fraction(1, 10), Fraction(1, 100), Fraction(1, 1000)):
        case = saddle_swap_examples(delta)[0]
        poset = discrete_reeb_poset(case.values, case.edges)
        ids = tuple(i for i, h in enumerate(poset.heights) if h in (4-delta, 4+delta))
        saddle_audits.append({
            "delta": str(delta),
            "below_collision": _audit_json(audit_event_block(poset, ids, delta/2)),
            "at_collision": _audit_json(audit_event_block(poset, ids, delta)),
        })
    chain = resolution_chain()
    poset = discrete_reeb_poset(chain.values, chain.edges)
    epsilon = Fraction(1, 20)
    local = [audit_event_block(poset, edge, epsilon) for edge in poset.cover_relations]
    return {
        "schema": "persistent-cot.interval-experiments/v1",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "finite lossless output prototype; COT decoration and stable disappearance rules remain research tasks",
        "height_axis": "observed Hamiltonian/scalar values; not physical time or epsilon",
        "bands_are_not_PH_birth_death_intervals": True,
        "unobserved_heights_are_not_inserted": True,
        "cases": records,
        "saddle_collision_audits": saddle_audits,
        "short_edge_chain_counterexample": {
            "epsilon": str(epsilon),
            "all_adjacent_pairs_height_compatible": all(a.height_compatible for a in local),
            "whole_chain": _audit_json(audit_event_block(poset, range(len(poset.classes)), epsilon)),
        },
    }


def main(*, default_output=Path("results/interval_output.json")):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=default_output)
    args = parser.parse_args()
    report = run_interval_experiments()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    print(f"Wrote {args.output}; {len(report['cases'])} lossless interval-diagram cases")


if __name__ == "__main__":
    main()
