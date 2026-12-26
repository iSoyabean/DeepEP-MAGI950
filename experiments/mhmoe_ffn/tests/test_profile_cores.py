"""Offline tests for msprof op data and independent SQLite captures."""
import json
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from profile_cores import KERNEL, capture, parse_case


class TestProfile(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.folder = self.root / "profile-split-random"
        self.op = self.folder / "op" / "OPPROF_123" / KERNEL / "0"
        self.db = self.folder / "db" / "PROF_456" / "msprof_456.db"
        self.row = dict(device="0", tokens="32400", shared_tokens="8100", routing="random",
                        aic="1", mean_ms="8", median_ms="7", p90_ms="10")
        (self.root / "summary.csv").write_text(",".join(self.row) + "\n" + ",".join(self.row.values()) + "\n")

    def create_op(self):
        self.op.mkdir(parents=True)
        (self.op / "OpBasicInfo_1.csv").write_text(f"Op Name,Task Duration(us),Block Dim\n{KERNEL},103,1\n")
        (self.op / "PipeUtilization_1.csv").write_text(
            "\ufeffblock_id,sub_block_id,aic_time(us),aic_total_cycles,aic_cube_ratio,aic_cube_time(us),"
            "aic_mte2_ratio,aiv_time(us),aiv_vec_ratio,aiv_mte3_ratio\n"
            "0,cube0,100,160000,0.65,65,0,NA,NA,NA\n"
            "0,vector0,NA,NA,NA,NA,NA,90,0.35,0.24\n"
            "0,vector1,NA,NA,NA,NA,NA,85,40%,NA\n"
            "Average,NA,NA,NA,NA,NA,NA,NA,NA,NA\n")

    def create_db(self):
        self.db.parent.mkdir(parents=True, exist_ok=True)
        db = sqlite3.connect(self.db)
        db.executescript("""
            CREATE TABLE TASK(deviceId, globalTaskId, startNs, endNs);
            INSERT INTO TASK VALUES (0,5,100,104100),(0,6,50,90);
            CREATE TABLE COMPUTE_TASK_INFO(globalTaskId,name);
            INSERT INTO COMPUTE_TASK_INFO VALUES (5,4),(6,3);
            CREATE TABLE STRING_IDS(id,value);
            INSERT INTO STRING_IDS VALUES (4,'mhmoe_ffn_cv_kernel'),(3,'other');
        """)
        db.close()

    def test_offline_reparse_preserves_database(self):
        self.create_op()
        self.create_db()
        original = self.db.read_bytes()
        subprocess.run([sys.executable, str(Path(__file__).with_name("profile_cores.py")), str(self.root)],
                       check=True, capture_output=True)
        case = json.loads((self.root / "profile.json").read_text())["cases"][0]
        self.assertEqual(original, self.db.read_bytes())
        self.assertFalse(case["errors"] + case["warnings"])
        self.assertEqual(case["baseline_ms"], {"avg": 8, "p50": 7, "p90": 10})
        aic, v0, v1 = case["cores"]
        self.assertEqual(aic["pipe_pct"], {"cube": 65, "mte2": 0})
        self.assertEqual(aic["pipe_time_us"]["cube"], 65)
        self.assertEqual(v0["pipe_pct"], {"vec": 35, "mte3": 24})
        self.assertEqual(v1["pipe_pct"], {"vec": 40})
        self.assertEqual(v1["sub_block_id"], "vector1")
        db = case["databases"][0]
        self.assertEqual(db["task_count"], 2)
        self.assertEqual([x["duration_us"] for x in db["matching_tasks"]], [104])

    def test_reject_wrong_operator_and_ambiguous_capture(self):
        self.create_op()
        (self.op / "OpBasicInfo_1.csv").write_text("Op Name\nother_kernel\n")
        case = parse_case(self.folder, self.row)
        self.assertFalse(case["cores"])
        self.assertIn("Unexpected operator", str(case["errors"]))
        (self.op / "PipeUtilization_2.csv").touch()
        self.assertIn("found 2", str(parse_case(self.folder, self.row)["errors"]))

    def test_missing_db_is_not_silent(self):
        self.create_op()
        case = parse_case(self.folder, self.row)
        self.assertTrue(case["cores"])
        self.assertIn("msprof*.db", str(case["errors"]))

    def test_timeline_is_separate_and_reports_loss(self):
        self.create_db()
        self.create_op()
        dest = self.folder / "pipe" / "OPPROF_789"
        dest.mkdir(parents=True)
        (dest / "OpBasicInfo.csv").write_text(f"Op Name\n{KERNEL}\n")
        path = dest / "trace.json"
        path.write_text(json.dumps({"traceEvents": [{"ph": "X", "dur": 1, "tid": "CUBE"}]}))
        (self.folder / "pipe.log").write_text("[WARN] core4.cubecore0 has data loss\n")
        case = parse_case(self.folder, self.row)
        self.assertFalse(case["errors"])
        self.assertIn("data loss", str(case["warnings"]))
        self.assertEqual(case["timelines"]["PipeTimeline"],
                         {"file": "pipe/OPPROF_789/trace.json", "events": 1})
        for bad in ("", "{}", '{"traceEvents":[]}', '{"traceEvents":[{"ph":"M"}]}'):
            path.write_text(bad)
            case = parse_case(self.folder, self.row)
            self.assertIn("Invalid PipeTimeline", str(case["errors"]))
            self.assertEqual(len(case["cores"]), 3)
        path.unlink()
        self.assertIn("found 0", str(parse_case(self.folder, self.row)["errors"]))

    def test_timeline_commands(self):
        with patch("profile_cores.subprocess.run") as run:
            self.assertFalse(capture(self.folder, Path("bench"), self.row, True, "both"))
        commands = [call.args[0] for call in run.call_args_list]
        self.assertEqual([cmd[2] for cmd in commands if cmd[1] == "op"],
                         ["--aic-metrics=" + metric for metric in
                          ("PipeUtilization", "PipeTimeline", "InstrTimeline")])
        for cmd in commands[-2:]:
            self.assertIn("--launch-count=1", cmd)
            self.assertIn("--launch-skip-before-match=5", cmd)
            self.assertEqual(cmd[-3:], ["--magi-tokens", "32400", "--random-routing"])

    def test_commands_and_export_fallback(self):
        commands = []

        def fake_run(cmd, **kwargs):
            commands.append(cmd)
            if cmd[1] == "op":
                self.create_op()
            elif "--export=on" in cmd:
                self.create_db()
            else:
                self.db.parent.mkdir()

        with patch("profile_cores.subprocess.run", side_effect=fake_run):
            self.assertFalse(capture(self.folder, Path("bench"), self.row, True))
        op, db, export = commands
        self.assertEqual(op[:2], ["msprof", "op"])
        self.assertIn("--launch-skip-before-match=5", op)
        self.assertIn("--launch-count=1", op)
        self.assertIn("--random-routing", op)
        self.assertIn("--aic-mode=task-based", db)
        self.assertIn("--type=db", export)
        self.assertFalse(parse_case(self.folder, self.row)["errors"])


if __name__ == "__main__":
    unittest.main()
