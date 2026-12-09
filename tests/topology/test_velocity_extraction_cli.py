"""Velocity snapshots at the user's CLI entry points, including ambiguous traces."""

import json
import subprocess
import sys
import unittest
from pathlib import Path

from vectorfield.topology.separatrix import extract_saddle_connections
from vectorfield.topology.velocity_data import velocity_example, velocity_grid_from_dict


class VelocityExtractionTests(unittest.TestCase):
    def run_cli(self, *args, data, ok=True):
        proc = subprocess.run(
            [sys.executable, "-B", "-m", "vectorfield.topology.planar_cli", *args],
            input=json.dumps(data).encode("utf-8"), capture_output=True, check=False,
            cwd=Path(__file__).resolve().parents[2] / "src",
        )
        self.assertEqual(proc.returncode, 0 if ok else 2, proc.stderr)
        self.assertNotIn(b"Traceback", proc.stderr)
        return proc.stdout.decode("utf-8").strip()

    def test_automatic_duffing_diagram_with_no_saddle_ids_in_input(self):
        data = velocity_example("duffing")
        report = json.loads(self.run_cli("connections", "--file", "-", "--domain", "auto", data=data))
        self.assertEqual(report["schema"], "saddle-connections-v1")
        self.assertEqual(report["enclosing_band"]["kind"], "sublevel")
        self.assertEqual([b["status"] for b in report["branches"]], ["connected"] * 4)
        self.assertEqual([c["kind"] for c in report["connections"]], ["homoclinic"] * 2)
        for source in (report, data):
            self.assertEqual(self.run_cli("word", "--file", "-", "--abbreviated", data=source),
                             "b_empty-(b--)")

    def test_heteroclinic_fiber_retains_all_arcs_when_word_is_unavailable(self):
        report = json.loads(self.run_cli("connections", "--file", "-", "--domain", "open_disk",
                                         data=velocity_example("triplewell")))
        arcs = [(c["source"], c["target"]) for c in report["connections"]]
        self.assertCountEqual(arcs, [(1, 1), (1, 3), (3, 1), (3, 3)])
        self.assertIsNone(report["diagram"])
        self.assertIn("heteroclinic", report["diagram_error"])
        self.run_cli("word", "--file", "-", data=report, ok=False)

    def test_small_velocity_bias_separates_visually_coincident_saddle_levels(self):
        data = velocity_example("triplewell")
        data["v"] = [[v + 1e-9 for v in row] for row in data["v"]]
        result = extract_saddle_connections(velocity_grid_from_dict(data))
        self.assertFalse(any(e.source != e.target for e in result.connections))
        rejected = [b for b in result.branches if b.reason == "different_stream_levels"]
        self.assertEqual(len(rejected), 4)
        self.assertTrue(all(b.status == "unresolved" for b in rejected))

    def test_weak_damping_rules_out_apparent_homoclinic_loops(self):
        data = velocity_example("duffing")
        data["v"] = [[v - 1e-8 * y for v in row] for y, row in zip(data["y"], data["v"])]
        result = extract_saddle_connections(velocity_grid_from_dict(data))
        self.assertFalse(result.connections)
        self.assertEqual([b.reason for b in result.branches], ["one_signed_divergence"] * 4)

    def test_limited_budget_and_bad_input_are_observable(self):
        data = velocity_example("duffing")
        report = json.loads(self.run_cli("connections", "--file", "-", "--max-steps", "1", data=data))
        self.assertFalse(report["connections"])
        self.assertEqual([b["reason"] for b in report["branches"]], ["step_limit"] * 4)
        for key, wrong in [("u", [[0]]), ("v", None), ("x", [True, 1]),
                           ("periodic", [False]), ("periods", ["two", None])]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                velocity_grid_from_dict({**data, key: wrong})
        self.run_cli("connections", "--file", "-", data={"schema": "wrong"}, ok=False)
