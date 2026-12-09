"""Command-line input, output, error handling and legacy disk conversion."""

import json
import subprocess
import sys
import unittest
from contextlib import redirect_stderr, redirect_stdout
from fractions import Fraction
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from xml.etree import ElementTree

from vectorfield.topology.disk_cli import main
from vectorfield.topology.disk_pcot import DiskPCOT
from vectorfield.topology.examples.mixed_disk import mixed_disk_example
from vectorfield.topology.examples.ribbon import doublewell_example, triplewell_example


class DiskCommandTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.directory = Path(temp.name)

    def write(self, name, data):
        path = self.directory / name
        path.write_text(json.dumps(data), encoding="utf-8")
        return str(path)

    def run_command(self, *args):
        output = StringIO()
        with redirect_stdout(output):
            main(args)
        return output.getvalue().strip()

    def assert_error(self, *args):
        stdout, stderr = StringIO(), StringIO()
        with redirect_stderr(stderr), redirect_stdout(stdout), self.assertRaises(SystemExit) as error:
            main(args)
        self.assertEqual(error.exception.code, 2)
        self.assertEqual(stdout.getvalue(), "")
        self.assertNotIn("Traceback", stderr.getvalue())
        self.assertIn("error:", stderr.getvalue())
        return stderr.getvalue()

    def test_module_entry_point_prints_an_example(self):
        result = subprocess.run([sys.executable, "-B", "-m", "vectorfield.topology.disk_cli",
                                 "example", "mixed", "--reverse"], capture_output=True, text=True,
                                check=True, cwd=Path(__file__).resolve().parents[2] / "src")
        expected = DiskPCOT.from_ribbon(mixed_disk_example(orientation=-1).orbit)
        self.assertEqual(DiskPCOT.from_dict(json.loads(result.stdout)), expected)
        self.assertEqual(result.stderr, "")

    def test_encode_both_legacy_schemas_and_reencode_compact_json(self):
        for name, orbit in (("duffing", doublewell_example().orbit),
                            ("mixed", mixed_disk_example().orbit)):
            with self.subTest(name=name):
                original = self.write(name + "-legacy.json", orbit.to_dict())
                encoded = json.loads(self.run_command("encode", original))
                self.assertEqual(encoded, json.loads(self.run_command("example", name)))
                compact = self.write(name + ".json", encoded)
                self.assertEqual(json.loads(self.run_command("encode", compact)), encoded)
                self.assertEqual(self.run_command("word", compact, "--band", "0"), orbit.decode_cut_word(0))
                band_at_boundary = next(i for i, edge in enumerate(encoded["edges"])
                                        if encoded["boundary"] in edge)
                self.assertEqual(self.run_command("word", original), orbit.decode_cut_word(band_at_boundary))

    def test_section_uses_exact_open_endpoints_and_negative_fractions(self):
        path = self.write("well.json", json.loads(self.run_command("example", "duffing")))
        self.assertEqual(json.loads(self.run_command("section", path, "-1/4", "1/4")), {
            "interval": ["-1/4", "1/4"], "components": [[0], [1]], "boundary_component": None,
        })
        self.assertEqual(json.loads(self.run_command("section", path, "1/4", "5/4")), {
            "interval": ["1/4", "5/4"], "components": [[2]], "boundary_component": 0,
        })

    def test_svg_bars_connect_each_event_and_mark_centers_and_boundary(self):
        # The boundary and maximum have identical heights but distinct events.
        disk = DiskPCOT((-1, 0, 1, 1), ((0, 1), (1, 2), (1, 3)), 3)
        svg = ElementTree.fromstring(self.run_command("bars", self.write("disk.json", disk.to_dict())))
        self.assertEqual(svg.tag, "{http://www.w3.org/2000/svg}svg")
        for band, (low, high) in enumerate(disk.edges):
            line = svg.find(f".//*[@id='band-{band}']")
            self.assertEqual((line.get("data-low"), line.get("data-high")), (str(low), str(high)))
            self.assertEqual(line.get("x1"), line.get("x2"))
            self.assertGreater(float(line.get("y1")), float(line.get("y2")))
        for v, role in enumerate(("center", "saddle", "center", "boundary")):
            event = svg.find(f".//*[@id='vertex-{v}']")
            self.assertEqual(event.get("data-role"), role)
            self.assertEqual(event.get("data-height"), str(disk.heights[v]))
            bands = [str(i) for i, edge in enumerate(disk.edges) if v in edge]
            self.assertEqual(event.get("data-bands").split(), bands)
            endpoints = svg.findall(f".//*[@data-port-vertex='{v}']")
            self.assertEqual(sorted(p.get("data-port-band") for p in endpoints), bands)
        self.assertEqual(svg.find(".//*[@id='band-1']").get("y2"), svg.find(".//*[@id='band-2']").get("y2"))

    def test_svg_keeps_two_same_height_saddles_in_distinct_connection_rows(self):
        disk = DiskPCOT((0, 0, 0, 0, 1, 1, 2, 3), ((0, 4), (2, 5), (1, 4), (3, 5), (4, 6),
                                                     (5, 6), (6, 7)), 7)
        svg = ElementTree.fromstring(self.run_command("bars", self.write("two.json", disk.to_dict())))
        first = svg.find(".//*[@id='vertex-4']")
        second = svg.find(".//*[@id='vertex-5']")
        self.assertEqual((first.get("data-bands"), second.get("data-bands")), ("0 2 4", "1 3 5"))
        self.assertNotEqual(first.find("{*}text").get("y"), second.find("{*}text").get("y"))

    def test_svg_normalizes_large_rational_heights_before_float_conversion(self):
        low = -10**400
        step = Fraction(1, 10**60)
        disk = DiskPCOT((low, low + step, low + 2*step), ((0, 1), (1, 2)), 2)
        svg = ElementTree.fromstring(self.run_command("bars", self.write("large.json", disk.to_dict())))
        first = svg.find(".//*[@id='band-0']")
        second = svg.find(".//*[@id='band-1']")
        y_low, y_mid, y_high = map(float, (first.get("y1"), first.get("y2"), second.get("y2")))
        self.assertGreater(y_low, y_high)
        self.assertEqual(y_mid, (y_low + y_high) / 2)
        self.assertEqual(second.get("y1"), first.get("y2"))
        self.assertEqual(svg.find(".//*[@id='vertex-1']").get("data-height"), str(disk.heights[1]))

    def test_invalid_files_schema_band_and_interval_are_reported(self):
        invalid = self.directory / "broken.json"
        invalid.write_text("{", encoding="utf-8")
        self.assert_error("encode", str(invalid))
        self.assert_error("encode", str(self.directory / "missing.json"))
        self.assert_error("encode", self.write("other.json", {"schema": "unknown"}))
        self.assert_error("encode", self.write("simultaneous.json", triplewell_example().orbit.to_dict()))
        path = self.write("valid.json", json.loads(self.run_command("example", "duffing")))
        self.assert_error("word", path, "--band", "-1")
        for bounds in (("0",), ("2", "1"), ("NaN", "2"), ("0", "1/0"), ("0", "1", "2")):
            with self.subTest(bounds=bounds):
                self.assert_error("section", path, *bounds)

    def test_exact_distance_and_feasibility_on_shifted_intervals(self):
        left = self.write("left.json", DiskPCOT((0, 1), ((0, 1),), 1).to_dict())
        right = self.write("right.json", {"schema": "disk-pcot-v1", "heights": ["1/3", "4/3"],
                                          "edges": [[0, 1]], "boundary": 1, "orientation": 1})
        self.assertEqual(json.loads(self.run_command("distance", left, right)), {"distance": "1/3"})
        for radius, feasible in (("1/4", False), ("1/3", True), ("1", True)):
            with self.subTest(radius=radius):
                self.assertEqual(json.loads(self.run_command("distance", left, right, "--epsilon", radius)),
                                 {"epsilon": radius, "feasible": feasible})

    def test_reference_distance_vector_preserves_order_exact_values_and_duplicates(self):
        query = self.write("query.json", DiskPCOT((0, 1), ((0, 1),), 1).to_dict())
        offset = Fraction(7, 13)
        ref = self.write("ref.json", DiskPCOT((offset, 1 + offset), ((0, 1),), 1).to_dict())
        reverse = self.write("reverse.json", DiskPCOT((0, 1), ((0, 1),), 1, -1).to_dict())
        self.assertEqual(json.loads(self.run_command("features", query, ref, query, ref)),
                         {"distances": ["7/13", "0", "7/13"]})
        self.assert_error("features", query, query, reverse)
        self.assert_error("features", query)

    def test_distance_rejects_invalid_radii_and_incompatible_orientations(self):
        path = self.write("up.json", DiskPCOT((0, 1), ((0, 1),), 1).to_dict())
        reverse = self.write("down.json", DiskPCOT((0, 1), ((0, 1),), 1, -1).to_dict())
        for radius in ("-1", "not-a-number", "1/0"):
            with self.subTest(radius=radius):
                self.assert_error("distance", path, path, "--epsilon", radius)
        self.assert_error("distance", path, reverse)
        self.assert_error("distance", path, reverse, "--epsilon", "1000")


if __name__ == "__main__":
    unittest.main()
