"""Launch the versioned simulation clients in their native environment."""
import hashlib
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path


def commands(args):
    if args.num_shards < 1 or not 0 <= args.shard < args.num_shards:
        raise ValueError("--shard must be between zero and --num-shards minus one")
    if not 1 <= args.port <= 65535:
        raise ValueError("--port must be between 1 and 65535")
    if not args.tag.strip():
        raise ValueError("supply a nonempty --tag")
    kit = args.harness.resolve()
    bundle = kit / "test_bundle"
    root = args.liberox.resolve()
    output = args.output.resolve()
    script_prefix = [sys.executable]
    shared = ["--tag", args.tag, "--host", args.host, "--port", str(args.port),
              "--shard", str(args.shard), "--num-shards", str(args.num_shards)]
    rec = script_prefix + [str(kit / "fpx_eval.py"), "--manifest", str(bundle / "test_manifest.json"),
                           "--liberox-root", str(root), "--out", str(output / f"rec.shard{args.shard}.jsonl"),
                           "--k", "3", "--horizon", "1800"] + shared
    norm = script_prefix + [str(kit / "fpx_nominal_eval.py"), "--configs", str(bundle / "nominal_configs.json"),
                            "--validity", str(bundle / "nominal_validity.json"),
                            "--out", str(output / f"norm.shard{args.shard}.jsonl"),
                            "--trials", "10", "--max-steps", "1200"] + shared
    return {"recovery": rec, "nominal": norm}


def run(args):
    selected = commands(args)
    if args.track != "both":
        selected = {args.track: selected[args.track]}
    kit = args.harness.resolve()
    bundle = kit / "test_bundle"
    root = args.liberox.resolve()
    if args.dry_run:
        for command in selected.values():
            print(shlex.join(command))
        return
    if not (root / "libero/libero_x/bddl").is_dir():
        raise ValueError("LIBERO-X checkout must contain libero/libero_x/bddl")
    pins_path = Path(__file__).parent / "protocol" / "sources.json"
    pins = json.loads(pins_path.read_text(encoding="utf-8"))
    for track in selected:
        for rel_name, checksum in pins[track].items():
            path = kit / rel_name
            if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != checksum:
                raise ValueError(f"missing or mismatched frozen evaluator input: {path}")
    if "recovery" in selected:
        for p in json.loads((bundle / "test_manifest.json").read_text(encoding="utf-8"))["points"]:
            if not (bundle / p["rollout_file"]).is_file():
                raise ValueError(f"missing recorded simulator state: {p['rollout_file']}")
    if "nominal" in selected and not any((root / "libero/libero_x/LEVEL5").glob("L5-*.jsonl")):
        raise ValueError("missing LIBERO-X level-five prompt files")
    args.output.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "MUJOCO_GL": os.environ.get("MUJOCO_GL", "egl")}
    for command in selected.values():
        subprocess.run(command, cwd=root, env=env, check=True)
