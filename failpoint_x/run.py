"""Launch the versioned simulation clients in their native environment."""
import hashlib
import os
import shlex
import subprocess
import sys

from .protocol import (
    KITS, NOMINAL_HORIZON, NOMINAL_TRIALS, PROTOCOL_DIR, RECOVERY_HORIZON,
    RECOVERY_REPEATS, read_json,
)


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
                           "--k", str(RECOVERY_REPEATS), "--horizon", str(RECOVERY_HORIZON)] + shared
    norm = script_prefix + [str(kit / "fpx_nominal_eval.py"), "--configs", str(bundle / "nominal_configs.json"),
                            "--validity", str(bundle / "nominal_validity.json"),
                            "--out", str(output / f"norm.shard{args.shard}.jsonl"),
                            "--trials", str(NOMINAL_TRIALS), "--max-steps", str(NOMINAL_HORIZON)] + shared
    return {"recovery": rec, "nominal": norm}


def check_kit(kit, selected):
    # The two published clients have different code digests but identical schedules.
    common = kit / "fpx_common.py"
    digest = hashlib.sha256(common.read_bytes()).hexdigest()
    for pins in KITS.values():
        if pins["recovery"]["fpx_common.py"] == digest:
            break
    else:
        raise ValueError(f"unrecognized evaluator version: {common}")
    for track in selected:
        for name, checksum in pins[track].items():
            path = kit / name
            if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != checksum:
                raise ValueError(f"missing or mismatched frozen evaluator input: {path}")


def check_asset(path, checksum):
    if not path.is_file():
        raise ValueError(f"missing LIBERO-X asset: {path}")
    content = path.read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(content).hexdigest() != checksum:
        raise ValueError(f"LIBERO-X asset differs from revision f528726: {path}")


def check_assets(kit, root, selected):
    bundle = kit / "test_bundle"
    assets = root / "libero/libero_x"
    frozen = read_json(PROTOCOL_DIR / "liberox.json")
    tasks = []
    points = []
    if "recovery" in selected:
        points = read_json(bundle / "test_manifest.json")["points"]
        tasks.extend(points)
    if "nominal" in selected:
        tasks.extend(read_json(bundle / "nominal_configs.json")["configs"])
    names = {f"{task['bddl_level']}/{task['task_name']}.bddl" for task in tasks}
    for name in sorted(names):
        check_asset(assets / "bddl" / name, frozen["bddl"][name])
    if "nominal" in selected:
        # The client rotates over all matching files, so extra files change the schedule.
        prompts = assets / "LEVEL5"
        for name, checksum in frozen["prompts"].items():
            check_asset(prompts / name, checksum)
        extra = {p.name for p in prompts.glob("L5-*.jsonl")} - frozen["prompts"].keys()
        if extra:
            raise ValueError(f"unexpected LIBERO-X prompt files: {sorted(extra)}")
    for point in points:
        state = bundle / point["rollout_file"]
        if not state.is_file() or not state.stat().st_size:
            raise ValueError(f"missing or empty recorded simulator state: {state}")


def run(args):
    selected = commands(args)
    if args.track != "both":
        selected = {args.track: selected[args.track]}
    if args.dry_run:
        for command in selected.values():
            print(shlex.join(command))
        return
    kit = args.harness.resolve()
    root = args.liberox.resolve()
    check_kit(kit, selected)
    check_assets(kit, root, selected)
    if getattr(args, "check", False):
        print("Evaluator and task files checked for " + ", ".join(selected))
        return
    args.output.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "MUJOCO_GL": os.environ.get("MUJOCO_GL", "egl")}
    # LIBERO-X includes the OpenPI WebSocket client used by these scripts.
    imports = [str(root), str(root / "packages/openpi-client/src")]
    if env.get("PYTHONPATH"):
        imports.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(imports)
    for command in selected.values():
        subprocess.run(command, cwd=root, env=env, check=True)
