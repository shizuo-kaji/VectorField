"""The example diagram, disk carriers and both serialized/text CLI paths."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


class PlanarCLITests(unittest.TestCase):
    def run_cli(self, *args, data=None, ok=True, module="planar_cli"):
        run = subprocess.run(
            [sys.executable, "-B", "-m", "vectorfield.topology." + module, *args],
            input=data, capture_output=True, check=False, cwd=Path(__file__).resolve().parents[2] / "src",
        )
        if ok:
            self.assertEqual(run.returncode, 0, run.stderr)
        else:
            self.assertEqual(run.returncode, 2, run.stderr)
            self.assertNotIn(b"Traceback", run.stderr)
        return run.stdout

    def test_diagram_to_word_json_and_back_via_stdin_and_file(self):
        diagram = self.run_cli("example")
        serialized = self.run_cli("word", "--file", "-", "--json", data=diagram)
        self.assertEqual(json.loads(serialized)["schema"], "planar-cot-v1")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "word.json"
            path.write_bytes(serialized)
            text = self.run_cli("word", "--file", str(path), "--abbreviated")
        self.assertEqual(text.decode("utf-8").strip(), "a2(c-(b--,c+))·a+")

    def test_disk_and_guide_transition_at_normal_entry_points(self):
        disk = self.run_cli("example", "mixed", module="disk_cli")
        outer = self.run_cli("word", "--file", "-", "--abbreviated", data=disk)
        self.assertEqual(outer.decode().strip(), "beta_empty+(b-+,{})")
        cut = self.run_cli("word", "--file", "-", "--band", "0", data=disk)
        self.assertTrue(cut.startswith(b"b_empty("))
        rows = json.loads(self.run_cli("transitions", "a+(b++)", "--reverse", "--family", "H21",
                                      "--abbreviated"))
        self.assertEqual(rows, [{"family": "H21", "word": "a+·a+"}])

    def test_wrong_schema_band_and_rule_are_cli_errors(self):
        self.run_cli("word", "--file", "-", data=b'{"schema":"unknown"}', ok=False)
        self.run_cli("word", "a+", "--band", "0", ok=False)
        self.run_cli("transitions", "a2", "--family", "H00", ok=False)
