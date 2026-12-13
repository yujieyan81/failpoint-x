"""FailPoint-X restore-and-continue evaluation client (failpoint sim env: MuJoCo 2.3.0, robosuite 1.4.0, LIBERO-X
f528726).

Per (test point, k): a FRESH task env; the collector's takeover-start restore sequence (fixture layout; canonical_restore
of sim_state[m] with the gripper controller rebuilt from env_action[:m]; one zero-motion warm step with the gripper
command in force; canonical_restore again), then robosuite observation state is cleared so the policy's first and later
observations depend only on the MuJoCo state; the restored MuJoCo state must equal the recording exactly. The served
policy then runs for up to --horizon policy steps (observations as the generator/eval_template: vertical flip,
resize_with_pad 224, eef pos + axis-angle + gripper qpos, prompt; 10-step chunks executed fully) under the generator's
physics guard. Success = env done (LIBERO-X task predicates).
Bookkeeping: every job is logged as started in <out>.attempts.jsonl before it runs and writes exactly one result row
(restore errors, physics faults, server/client exceptions are failures with a stage and reason). A job that was started
but never wrote a row (process killed / interrupted) is an infrastructure interruption: it is re-run on resume and the
attempt index is recorded. After a server exception the client reconnects and re-verifies the server identity, or stops.
Outputs are bound to <out>.identity.json (content identity: tag, server content digests, manifest + selected points
digests, K, horizon, script digests); resuming with a different identity, or onto rows without an identity, is refused.
Usage (from LIBERO-X root, MUJOCO_GL=egl):
  python fpx_eval.py --manifest test_bundle/test_manifest.json --out results_<arm>.jsonl --port 8000 --tag <arm>
         [--k 3 --horizon 1800 --points ids.txt --shard i --num-shards n]
"""

import argparse
import collections
import hashlib
import json
import pathlib
import time
import traceback
import zlib
import numpy as np
from openpi_client import image_tools

from simulator import make_env, camera_observations, axis_angle
from physics_guard import PhysicsGuard
from collector.fixtures import apply_rollout_layout
from collector.sim import (
    canonical_restore,
    gripper_command_before,
    gripper_controller_state,
    substeps_per_control_step,
)
from fpx_common import (
    connect_policy,
    identity_check,
    reconnect_or_stop,
    reset_observables,
    resume_state,
    server_content_identity,
    sha256_json,
)

HERE = pathlib.Path(__file__).resolve().parent
ap = argparse.ArgumentParser()
ap.add_argument("--manifest", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--tag", required=True)
ap.add_argument("--host", default="127.0.0.1")
ap.add_argument("--port", type=int, default=8000)
ap.add_argument("--k", type=int, default=3)
ap.add_argument("--horizon", type=int, default=1800)
ap.add_argument("--points", default="", help="file with point ids (one per line); empty = all")
ap.add_argument("--shard", type=int, default=0)
ap.add_argument("--num-shards", type=int, default=1)
ap.add_argument("--liberox-root", default=str(pathlib.Path.cwd()))
args = ap.parse_args()

manifest = pathlib.Path(args.manifest)
M = json.loads(manifest.read_text(encoding="utf-8"))
base = manifest.parent
pts = M["points"]
if args.points:
    keep = set(pathlib.Path(args.points).read_text().split())
    pts = [p for p in pts if p["point_id"] in keep]
    if len(pts) != len(keep):
        raise ValueError("unknown point ids in --points")


def make_client():
    return connect_policy(args.host, args.port)


client = make_client()
server_meta = client.get_server_metadata()
code_digest = sha256_json(
    {
        f: hashlib.sha256((HERE / f).read_bytes()).hexdigest()
        for f in [
            "fpx_eval.py",
            "fpx_common.py",
            "physics_guard.py",
            "collector/sim.py",
            "collector/fixtures.py",
            "simulator.py",
        ]
    }
)
identity = dict(
    tag=args.tag,
    server=server_content_identity(server_meta),
    server_paths={k: server_meta.get(k) for k in ("ckpt", "critic")},
    manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest(),
    points_sha256=M.get("sha256"),
    selected_points_sha256=sha256_json(sorted(p["point_id"] for p in pts)),
    k=args.k,
    horizon=args.horizon,
    code_sha256=code_digest,
)
out = pathlib.Path(args.out)
identity_check(
    out,
    identity,
    ["tag", "server", "manifest_sha256", "selected_points_sha256", "k", "horizon", "code_sha256"],
)
done, attempts, att_path = resume_state(out, lambda r: (r["point_id"], r["k"]))
jobs = [(p, k) for p in pts for k in range(args.k)]
jobs = [j for i, j in enumerate(jobs) if i % args.num_shards == args.shard]
jobs = [j for j in jobs if (j[0]["point_id"], j[1]) not in done]


def element(env, obs, prompt, seed):
    obs = camera_observations(env, obs)
    img = np.ascontiguousarray(obs["agentview_image"][::-1, :])
    wrist = np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, :])
    state = np.concatenate(
        (obs["robot0_eef_pos"], axis_angle(obs["robot0_eef_quat"]), obs["robot0_gripper_qpos"])
    )
    return {
        "observation/image": image_tools.convert_to_uint8(image_tools.resize_with_pad(img, 224, 224)),
        "observation/wrist_image": image_tools.convert_to_uint8(image_tools.resize_with_pad(wrist, 224, 224)),
        "observation/state": state,
        "prompt": str(prompt),
        "fpx_seed": int(seed),
    }


def restore_like_collector(env, states, acts, m, layout):
    inner = getattr(env, "env", env)
    sub = substeps_per_control_step(env)
    apply_rollout_layout(env, {"fixture_layout": layout})
    canonical_restore(env, states[m], gripper_controller_state(acts, m, sub))
    warm = np.zeros(7)
    warm[6] = gripper_command_before({"env_action": acts}, m)
    env.step(warm.tolist())  # collector warm-up step
    apply_rollout_layout(env, {"fixture_layout": layout})
    canonical_restore(env, states[m], gripper_controller_state(acts, m, sub))
    obs = reset_observables(env)
    return obs, float(np.abs(inner.sim.get_state().flatten() - states[m]).max())


for p, k in jobs:
    key = [p["point_id"], k]
    attempt = attempts.get(tuple(key), 0) + 1
    with open(att_path, "a") as fh:
        fh.write(json.dumps({"key": key, "attempt": attempt, "started": time.time(), "tag": args.tag}) + "\n")
    t0 = time.time()
    stage = "init"
    t = q = 0
    row = dict(
        tag=args.tag,
        point_id=p["point_id"],
        k=k,
        attempt=attempt,
        family=p["family"],
        level=p["eval_level"],
        midpoint=int(p["midpoint"]),
        success=False,
        success_step=None,
        restore_ok=False,
        physics=None,
        error=None,
    )
    env = guard = None
    trace = hashlib.sha1()
    server_error = False
    try:
        stage = "env"
        bddl = (
            pathlib.Path(args.liberox_root)
            / "libero"
            / "libero_x"
            / "bddl"
            / p["bddl_level"]
            / f"{p['task_name']}.bddl"
        )
        env = make_env(bddl, args.horizon + 50, int(p["seed"]))
        stage = "restore"
        with np.load(base / p["rollout_file"]) as archive:
            states, acts = archive["sim_state"], archive["env_action"]
        m = int(p["midpoint"])
        obs, diff = restore_like_collector(env, states, acts, m, p["fixture_layout"])
        row["restore_max_abs_diff"] = diff
        row["restore_ok"] = diff == 0.0
        if not row["restore_ok"]:
            raise RuntimeError(f"restored state differs from the recording (max abs diff {diff})")
        stage = "rollout"
        guard = PhysicsGuard(env).attach()
        plan, done_flag = collections.deque(), False
        while t < args.horizon and not done_flag:
            if not plan:
                el = element(env, obs, p["prompt"], zlib.crc32(f"{p['point_id']}|{k}|{q}".encode()))
                if q < 10:
                    trace.update(np.round(el["observation/state"], 6).tobytes())
                stage = "infer"
                try:
                    res = client.infer(el)
                except Exception:
                    server_error = True
                    raise
                stage = "rollout"
                chunk = np.asarray(res["actions"], dtype=np.float32)[:10]
                if chunk.shape != (10, 7) or not np.isfinite(chunk).all():
                    raise RuntimeError(f"bad action chunk {chunk.shape}")
                plan.extend(chunk)
                q += 1
            obs, reward, done_flag, _ = env.step(plan.popleft().tolist())
            t += 1
            if guard.check_step():
                break
            if done_flag:
                row["success"], row["success_step"] = True, t
        if guard.summary().get("physics_glitch"):
            row["success"], row["success_step"] = False, None  # physics fault = failure
            row["error"] = f"physics: {guard.summary().get('physics_glitch')}"
    except Exception as e:  # recorded failure of a started job (fixed denominators); no silent retry
        row["success"], row["success_step"] = False, None
        row["error"] = f"{stage}: {type(e).__name__}: {e}"
        row["traceback"] = traceback.format_exc()[-1500:]
    finally:
        if guard is not None:
            try:
                row["physics"] = guard.summary()
                guard.detach()
            except Exception:
                pass
        if env is not None:
            try:
                env.close()
            except Exception:
                pass
    s = row["success_step"]
    row.update(
        steps=t,
        queries=q,
        success_600=s is not None and s <= 600,
        success_1200=s is not None and s <= 1200,
        success_1800=s is not None and s <= 1800,
        obs_trace=trace.hexdigest(),
        elapsed_sec=round(time.time() - t0, 1),
    )
    with open(out, "a") as fh:
        fh.write(json.dumps(row) + "\n")
    print(
        p["point_id"],
        k,
        "success" if row["success"] else "fail",
        s,
        t,
        row["elapsed_sec"],
        row["error"] or "",
        flush=True,
    )
    if server_error:
        client = reconnect_or_stop(make_client, server_meta)
print("EVAL_DONE", args.shard, len(jobs), flush=True)
