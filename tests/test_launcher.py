import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from failpoint_x.protocol import BUNDLED_KIT, PROTOCOL_DIR, read_json
from failpoint_x.run import check_kit, run


class LauncherTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.args = SimpleNamespace(
            harness=BUNDLED_KIT,
            liberox=self.root,
            output=self.root / "results",
            track="nominal",
            tag="test",
            host="localhost",
            port=8000,
            shard=0,
            num_shards=1,
            dry_run=False,
            check=False,
        )

    def test_bundled_kit_and_task_coverage(self):
        check_kit(BUNDLED_KIT, ["nominal", "recovery"])
        bundle = BUNDLED_KIT / "test_bundle"
        configs = read_json(bundle / "nominal_configs.json")["configs"]
        points = read_json(bundle / "test_manifest.json")["points"]
        assets = read_json(PROTOCOL_DIR / "liberox.json")
        names = {f"{task['bddl_level']}/{task['task_name']}.bddl" for task in configs + points}
        self.assertEqual(names, set(assets["bddl"]))
        self.assertEqual(len(names), 40)
        self.assertEqual(set(assets["prompts"]), {f"L5-{i}.jsonl" for i in range(1, 6)})

    @patch("failpoint_x.run.subprocess.run")
    def test_empty_checkout_stops_before_launch(self, launch):
        assets = self.root / "libero/libero_x"
        (assets / "bddl").mkdir(parents=True)
        (assets / "LEVEL5").mkdir()
        (assets / "LEVEL5/L5-1.jsonl").touch()
        for track in ("recovery", "nominal", "both"):
            with self.subTest(track=track), self.assertRaisesRegex(ValueError, "missing LIBERO-X asset"):
                self.args.track = track
                run(self.args)
        self.assertFalse(self.args.output.exists())
        launch.assert_not_called()

    @patch("failpoint_x.run.subprocess.run")
    def test_prompt_and_state_validation(self, launch):
        assets = self.root / "libero/libero_x"
        bddl = assets / "bddl/LEVEL4/task.bddl"
        bddl.parent.mkdir(parents=True)
        bddl.write_bytes(b"task\n")
        prompt = assets / "LEVEL5/L5-1.jsonl"
        prompt.parent.mkdir()
        content = b'{"task_id": 1, "task_desc": "test"}\n'
        pins = {
            "bddl": {"LEVEL4/task.bddl": hashlib.sha256(b"task\n").hexdigest()},
            "prompts": {prompt.name: hashlib.sha256(content).hexdigest()},
        }
        task = {"task_name": "task", "bddl_level": "LEVEL4", "rollout_file": "state.npz"}
        bundle = self.root / "test_bundle"
        bundle.mkdir()
        (bundle / "nominal_configs.json").write_text(json.dumps({"configs": [task]}))
        (bundle / "test_manifest.json").write_text(json.dumps({"points": [task]}))
        (self.root / "liberox.json").write_text(json.dumps(pins))
        self.args.harness = self.root
        with patch("failpoint_x.run.PROTOCOL_DIR", self.root), patch("failpoint_x.run.check_kit"):
            for data in (None, b"", b"{}\n"):
                if data is not None:
                    prompt.write_bytes(data)
                with self.subTest(data=data), self.assertRaisesRegex(ValueError, "L5-1.jsonl"):
                    run(self.args)
            prompt.write_bytes(content)
            extra = prompt.with_name("L5-extra.jsonl")
            extra.touch()
            with self.assertRaisesRegex(ValueError, "unexpected LIBERO-X prompt"):
                run(self.args)
            extra.unlink()
            self.args.track = "both"
            with self.assertRaisesRegex(ValueError, "recorded simulator state"):
                run(self.args)
            launch.assert_not_called()
            self.args.track = "nominal"
            self.args.check = True
            with patch("builtins.print"):
                run(self.args)
            launch.assert_not_called()
            self.assertFalse(self.args.output.exists())
            self.args.check = False
            run(self.args)
            launch.assert_called_once()
            self.assertEqual(launch.call_args.kwargs["cwd"], self.root.resolve())
