import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from failpoint_x.protocol import KITS, code_digest, expected_identity
from failpoint_x.score import score

ROOT = Path(__file__).resolve().parents[1]
REC = ROOT / "examples/base_restart/rec.jsonl"
NORM = ROOT / "examples/base_restart/norm.jsonl"


def write_identity(path, track, *, kit="bundled", **changes):
    identity = {
        **expected_identity(track),
        "code_sha256": code_digest(KITS[kit][track]),
        "tag": "base_restart",
        "server": {"ckpt_digest": "checkpoint-A", "mode": "single"},
        "server_paths": {"ckpt": str(path.parent / path.stem)},
        **changes,
    }
    sidecar = path.with_name(path.name + ".identity.json")
    sidecar.write_text(json.dumps(identity))
    return sidecar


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
            write_identity(rec, "recovery")
            write_identity(norm, "nominal")
            report = score([rec], [norm])
            self.assertEqual(report["identity_check"], "checkpoint_digest_present")
            self.assertEqual(report["nominal"], score([REC], [NORM])["nominal"])
            write_identity(norm, "nominal", server={"ckpt_digest": "checkpoint-B", "mode": "single"})
            with self.assertRaisesRegex(ValueError, "checkpoint identities"):
                score([rec], [norm])
            write_identity(norm, "nominal", kit="original")
            with self.assertRaisesRegex(ValueError, "evaluator versions"):
                score([rec], [norm])
            write_identity(rec, "recovery", kit="original")
            self.assertEqual(score([rec], [norm]), report)

    def test_frozen_protocol_fields(self):
        with tempfile.TemporaryDirectory() as tmp:
            for track, source in [("recovery", REC), ("nominal", NORM)]:
                path = Path(tmp) / source.name
                path.write_bytes(source.read_bytes())
                inputs = {track + "_paths": [path]}
                cases = {key: "changed" for key in expected_identity(track)}
                cases["code_sha256"] = "changed"
                if track == "recovery":
                    cases.update(k=2, horizon=1200)
                else:
                    cases.update(trials=5, max_steps=600)
                for key, value in cases.items():
                    with self.subTest(track=track, field=key):
                        write_identity(path, track, **{key: value})
                        with self.assertRaisesRegex(ValueError, key):
                            score(**inputs)
                sidecar = write_identity(path, track)
                metadata = json.loads(sidecar.read_text())
                del metadata["code_sha256"]
                sidecar.write_text(json.dumps(metadata))
                with self.assertRaisesRegex(ValueError, "code_sha256"):
                    score(**inputs)

    def test_native_shards_and_attempt_logs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            lines = NORM.read_text().splitlines(keepends=True)
            shards = [root / "norm.shard0.jsonl", root / "norm.shard12.jsonl"]
            for i, shard in enumerate(shards):
                shard.write_text("".join(lines[i::2]))
                shard.with_name(shard.name + ".attempts.jsonl").write_text('{"attempt": 1}\n')
            with self.assertRaisesRegex(ValueError, "missing run identity"):
                score(nominal_paths=shards)
            write_identity(shards[0], "nominal")
            with self.assertRaisesRegex(ValueError, "missing run identity"):
                score(nominal_paths=shards[::-1])
            write_identity(shards[1], "nominal", server={"ckpt_digest": "checkpoint-B"})
            with self.assertRaisesRegex(ValueError, "different evaluator"):
                score(nominal_paths=shards)
            write_identity(shards[1], "nominal")
            with self.assertRaisesRegex(ValueError, "attempt log"):
                score(nominal_paths=root.glob("norm.shard*.jsonl"))
            results = score(nominal_paths=root.glob("norm.shard*[0-9].jsonl"))
            self.assertEqual(results["nominal"], score(nominal_paths=[NORM])["nominal"])

    def test_truncated_rollout_and_recorded_fault(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "nominal.jsonl"
            lines = NORM.read_text().splitlines()
            row = json.loads(lines[0])
            row.update(success=False, success_step=None, steps=600, success_1200=False, success_1p1x=False)
            lines[0] = json.dumps(row)
            path.write_text("\n".join(lines))
            with self.assertRaisesRegex(ValueError, "stopped before"):
                score(nominal_paths=[path])
            lines[0] = json.dumps({**row, "error": "physics: test fault"})
            path.write_text("\n".join(lines))
            self.assertEqual(score(nominal_paths=[path])["nominal"]["successes_1200"], 191)

    def test_single_track_cli(self):
        for option, path in [("--nominal", NORM), ("--recovery", REC)]:
            command = [sys.executable, "-m", "failpoint_x", "score", option, str(path)]
            report = json.loads(subprocess.check_output(command, cwd=ROOT, text=True))
            track = option[2:]
            self.assertEqual(report[track], score([REC], [NORM])[track])
            self.assertEqual(report["identity_check"], "tag_only")
            self.assertEqual(set(report), {"policy", "identity_check", track})
        with self.assertRaisesRegex(ValueError, "supply"):
            score()

    def test_partial_identity(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "norm.jsonl"
            path.write_bytes(NORM.read_bytes())
            path.with_suffix(".jsonl.identity.json").write_text(json.dumps({
                "tag": "base_restart", "server": {"ckpt_digest": "A"}}))
            with self.assertRaisesRegex(ValueError, "missing run identity"):
                score([REC], [path])

    def test_contradictory_native_success(self):
        lines = REC.read_text().splitlines()
        index, record = next((i, json.loads(s)) for i, s in enumerate(lines)
                             if json.loads(s)["success_1200"])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "rec.jsonl"
            for patch, message in [({"success": False}, "success disagrees"),
                                   ({"steps": 0}, "executed steps"),
                                   ({"restore_ok": False}, "unsuccessful restore"),
                                   ({"physics": {"physics_glitch": "fault"}}, "physics fault"),
                                   ({"success_1800": False}, "success_1800"),
                                   ({"success_600": record["success_step"] > 600}, "success_600")]:
                with self.subTest(patch=patch):
                    lines[index] = json.dumps({**record, **patch})
                    path.write_text("\n".join(lines))
                    with self.assertRaisesRegex(ValueError, message):
                        score([path])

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
