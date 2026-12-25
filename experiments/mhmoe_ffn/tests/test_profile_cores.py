"""Offline tests for the msprof report reader. No CANN dependency."""
import json
import tempfile
import unittest
from pathlib import Path

from profile_cores import parse_case


class TestProfile(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        self.row = dict(device="0", tokens="32400", shared_tokens="8100", routing="random",
                        aic="1", mean_ms="8", median_ms="7", p90_ms="10")

    def test_separate_core_types_and_counter_units(self):
        (self.folder / "ai_core_utilization_1.csv").write_text(
            "Device_id,Core ID,mac_ratio,scalar_ratio,mte2_ratio\n0,Core0,0.25,N/A,0\n0,Average,0.25,N/A,0\n")
        (self.folder / "ai_vector_core_utilization_1.csv").write_text(
            "Device_id,Core ID,vec_ratio\n0,Core 0,0.5\n0,Core1,30%\n")
        events = [{"name": "process_name", "pid": 8, "args": {"name": "AI Core Utilization"}}]
        for ts, pid in enumerate((8, 8, 9)):
            events.append({"ph": "C", "name": "Core 0", "pid": pid, "ts": ts,
                           "args": {"Utilization(%)": 20 * ts}})
        (self.folder / "msprof_1.json").write_text(json.dumps({"traceEvents": events}))
        case = parse_case(self.folder, self.row)
        self.assertFalse(case["warnings"])
        self.assertEqual(case["baseline_ms"], {"avg": 8, "p50": 7, "p90": 10})
        aic, v0, v1 = case["cores"]
        self.assertEqual(aic["busy_pct"], 10)
        self.assertEqual(aic["pipe_pct"], {"mac": 25, "mte2": 0})
        self.assertEqual(v0["pipe_pct"]["vec"], 50)
        self.assertEqual(v1["pipe_pct"]["vec"], 30)
        self.assertIsNone(v0["busy_pct"])

    def test_summary_only_and_missing_data(self):
        self.assertEqual(parse_case(self.folder, self.row)["cores"], [])
        (self.folder / "ai_core_utilization_1.csv").write_text(
            "Core ID,mac_ratio\nAverage,0.6\nCore4,NaN\nCore7,0.6\n")
        case = parse_case(self.folder, self.row)
        self.assertTrue(case["warnings"])
        self.assertEqual([c["id"] for c in case["cores"]], [7])
        self.assertIsNone(case["cores"][0]["busy_pct"])


if __name__ == "__main__":
    unittest.main()
