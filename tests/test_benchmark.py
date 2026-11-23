import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from failpoint_x.score import score

ROOT = Path(__file__).resolve().parents[1]
REC = ROOT / "examples/base_restart/rec.jsonl"
NORM = ROOT / "examples/base_restart/norm.jsonl"


class BenchmarkTests(unittest.TestCase):
    def test_reference_cli(self):
        result = subprocess.check_output(
            [sys.executable, "-m", "failpoint_x", "score", "--recovery", str(REC), "--nominal", str(NORM)],
            cwd=ROOT, text=True,
        )
        report = json.loads(result)
        self.assertEqual(report["policy"], "base_restart")
        self.assertEqual(report["recovery"]["rollouts"], 1152)
        self.assertAlmostEqual(report["recovery"]["l1_l3_pct"], 22.22222222222222)
        self.assertAlmostEqual(report["recovery"]["l4_l5_pct"], 7.638888888888888)
        self.assertEqual(report["nominal"]["valid_starts"], 437)
        self.assertEqual(report["nominal"]["successes_1200"], 192)
        self.assertEqual(report["nominal"]["successes_1p1x"], 147)

    def test_shards_order_and_coverage(self):
        lines = REC.read_text().splitlines(keepends=True)
        with tempfile.TemporaryDirectory() as temp:
            a, b = Path(temp) / "a.jsonl", Path(temp) / "b.jsonl"
            a.write_text("".join(lines[::2]))
            b.write_text("".join(lines[1::2]))
            self.assertEqual(score([b, a], [NORM]), score([REC], [NORM]))
            with self.assertRaisesRegex(ValueError, "incomplete recovery"):
                score([a], [NORM])
            with self.assertRaisesRegex(ValueError, "duplicate"):
                score([a, b, b], [NORM])

    def test_checkpoint_identity_across_tracks(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rec, norm = root / "rec.jsonl", root / "norm.jsonl"
            rec.write_bytes(REC.read_bytes())
            norm.write_bytes(NORM.read_bytes())
            server = {"params_digest": "checkpoint-A", "mode": "single"}
            def sidecar(path, track_config, digest):
                data = {"tag": "base_restart", "server": {**server, "params_digest": digest},
                        "server_paths": {"ckpt": str(path.parent / path.stem)}, **track_config}
                path.with_suffix(".jsonl.identity.json").write_text(json.dumps(data))
            sidecar(rec, {"k": 3}, "checkpoint-A")
            sidecar(norm, {"trials": 10}, "checkpoint-A")
            self.assertEqual(score([rec], [norm]), score([REC], [NORM]))
            sidecar(norm, {"trials": 10}, "checkpoint-B")
            with self.assertRaisesRegex(ValueError, "checkpoint identities"):
                score([rec], [norm])

    def test_invalid_nominal(self):
        row = json.loads(NORM.read_text().splitlines()[0])
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "fault.jsonl"
            for patch, message in [
                ({"start_valid": not row["start_valid"]}, "validity"),
                ({"tag": "another_model"}, "one policy"),
                ({"success_1200": "false"}, "bool"),
                ({"success_1200": not row["success_1200"]}, "success_step"),
                ({"task_name": "unknown"}, "unexpected rollout"),
            ]:
                with self.subTest(patch=patch):
                    path.write_text(json.dumps({**row, **patch}))
                    with self.assertRaisesRegex(ValueError, message):
                        score([REC], [path])

    def test_preview_shard(self):
        args = [sys.executable, "-m", "failpoint_x", "run", "--harness", "hf-kit/eval",
                "--liberox", "LIBERO-X", "--output", "results/test", "--tag", "test",
                "--shard", "1", "--num-shards", "3", "--dry-run"]
        result = subprocess.check_output(args, cwd=ROOT, text=True).splitlines()
        self.assertEqual(len(result), 2)
        self.assertIn("fpx_eval.py", result[0])
        self.assertIn("--k 3 --horizon 1800", result[0])
        self.assertIn("fpx_nominal_eval.py", result[1])
        self.assertIn("--trials 10 --max-steps 1200", result[1])
        for line in result:
            self.assertIn("--shard 1 --num-shards 3", line)
