"""FailPoint-X nominal-task evaluation (SR_norm, forgetting check) for the 50 benchmark configurations.

Mirrors the LIBERO-X eval_template used for the base policy (the original nominal evaluation client):
fresh OffScreenRenderEnv per episode, bddl mode, env.seed(ep_id) for ep_id in 0..9 (shared by all arms), 10 wait steps
with [0]*6+[-1], vertical flip only, resize_with_pad 224, eef pos + axis-angle + gripper qpos, 10-step chunks executed
fully, up to 1200 policy steps; L5 prompts rotate as in eval_template ((ep_id // 2) % n over sorted prompt tags).
Added for the protocol (v3.3 sec. 3; amendment #3): the generator's physics guard over wait and policy steps (a fault is
a failure, never a success), and a frozen start-validity list shared by all arms:
  --precheck   no policy: fresh env, seed, reset, record object positions, the same 10 wait steps, then the refined
               amendment #3 (2026-10-23, refined 10-28/29): invalid if a non-robot contact (>= 1 free body) penetrates
               > 2 mm, or an object's displacement exceeds its own baseline (median over the 10 seeds of the same
               configuration; LIBERO objects drop onto their supports during the wait) by > 5 cm or exceeds 30 cm;
               the generator's catastrophic guard faults are invalid too.
               Writes --validity (one record per config/seed). Run ONCE; every arm reads the same file.
Rows carry start_valid, so SR_norm is reported on the fixed 500 and on the common valid subset; success within the
task's 1.1T limit (primary) and within 1200 steps both come from success_step. Runs are bound to <out>.identity.json.
Usage (failpoint env, from LIBERO-X root, MUJOCO_GL=egl):
  python fpx_nominal_eval.py --configs test_bundle/nominal_configs.json --validity new_validity.json --precheck
  python fpx_nominal_eval.py --configs ... --validity ... --out nominal_<arm>.jsonl --port 8000 --tag <arm>
"""

import argparse
import collections
import hashlib
import json
import pathlib
import re
import sys
import time
import traceback
import zlib
import numpy as np

from physics_guard import PhysicsGuard
from fpx_common import (
    connect_policy,
    identity_check,
    reconnect_or_stop,
    resume_state,
    server_content_identity,
    sha256_json,
)
import mujoco
from libero.libero.envs import OffScreenRenderEnv
from libero.libero.utils.parse_bddl import parse_bddl_file
from robosuite.utils.errors import RandomizationError

HERE = pathlib.Path(__file__).resolve().parent
ap = argparse.ArgumentParser()
ap.add_argument("--configs", required=True)
ap.add_argument("--validity", required=True)
ap.add_argument("--precheck", action="store_true")
ap.add_argument("--out")
ap.add_argument("--tag")
ap.add_argument("--host", default="127.0.0.1")
ap.add_argument("--port", type=int, default=8000)
ap.add_argument("--trials", type=int, default=10)
ap.add_argument("--max-steps", type=int, default=1200)
ap.add_argument("--level5-prompt-root", default="libero/libero_x/LEVEL5")
ap.add_argument("--shard", type=int, default=0)
ap.add_argument("--num-shards", type=int, default=1)
args = ap.parse_args()
WAIT, DUMMY = 10, [0.0] * 6 + [-1.0]


def quat2axisangle(quat):
    quat = np.array(quat, dtype=np.float64)
    quat[3] = min(max(quat[3], -1.0), 1.0)
    den = np.sqrt(1.0 - quat[3] * quat[3])
    if np.isclose(den, 0.0):
        return np.zeros(3)
    return (quat[:3] * 2.0 * np.arccos(quat[3])) / den


# copied verbatim from the original nominal evaluation client (base-policy eval), lines 50-81
def _parse_bddl_task_key(bddl_name: str) -> tuple[str, str]:
    m = re.search(r"__T(\d+)(?:__A(\d+))?", bddl_name)
    if not m:
        raise ValueError(f"Could not parse task id from BDDL name: {bddl_name}")
    task_id = m.group(1).zfill(3)
    variant = f"A{m.group(2)}" if m.group(2) else ""
    return task_id, variant


def _load_level5_prompts(prompt_root: pathlib.Path) -> dict[str, dict[tuple[str, str], str]]:
    prompt_files = sorted(prompt_root.glob("L5-*.jsonl"))
    if not prompt_files:
        raise FileNotFoundError(f"No L5-*.jsonl files found under {prompt_root}")
    prompt_map: dict[str, dict[tuple[str, str], str]] = {}
    for path in prompt_files:
        tag = path.stem
        per_tag: dict[tuple[str, str], str] = {}
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                task_id = str(rec.get("task_id", "")).zfill(3)
                variant = rec.get("variant") or ""
                task_desc = rec.get("task_desc", "")
                if not task_id or not task_desc:
                    continue
                per_tag[(task_id, variant)] = task_desc
        prompt_map[tag] = per_tag
    return prompt_map


C = json.loads(pathlib.Path(args.configs).read_text(encoding="utf-8"))["configs"]
configs = sorted(((c["eval_level"], c["task_name"]), c) for c in C)
if len(configs) != 50:
    raise ValueError("expected 50 nominal configurations")
jobs = [(c, ep) for c in configs for ep in range(args.trials)]


def make_env(c, ep):
    bddl = pathlib.Path("libero/libero_x/bddl") / c["bddl_level"] / f"{c['task_name']}.bddl"
    env = OffScreenRenderEnv(
        bddl_file_name=bddl, camera_heights=256, camera_widths=256, horizon=args.max_steps + WAIT + 1
    )
    env.seed(ep)
    return env, bddl


def start_validity(env):
    """Amendment #3 measured after the 10 wait steps (same code as fpx_runs/screening_v2_analysis/start_frames_sheet.py)."""
    inner = env.env
    pos0 = {k: inner.sim.data._data.xpos[b].copy() for k, b in inner.obj_body_id.items()}
    guard = PhysicsGuard(env).attach()
    try:
        for _ in range(WAIT):
            env.step(DUMMY)
            if guard.check_step():
                break
        catastrophic = guard.summary()
    finally:
        guard.detach()
    model, data = inner.sim.model._model, inner.sim.data._data
    disp = {k: float(np.linalg.norm(data.xpos[b] - pos0[k])) for k, b in inner.obj_body_id.items()}
    moved = max(((d, k) for k, d in disp.items()), default=(0.0, None))
    free = {model.jnt_bodyid[j] for j in range(model.njnt) if model.jnt_type[j] == 0}

    def owner(b):
        while b > 0:
            if b in free:
                return b
            b = model.body_parentid[b]
        return None

    best, pair = 0.0, None
    for i in range(data.ncon):
        c = data.contact[i]
        b1, b2 = model.geom_bodyid[c.geom1], model.geom_bodyid[c.geom2]
        n1 = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, b1) or ""
        n2 = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, b2) or ""
        if n1.startswith(("robot", "gripper", "mount")) or n2.startswith(("robot", "gripper", "mount")):
            continue
        if owner(b1) is None and owner(b2) is None:
            continue
        if -float(c.dist) > best:
            best, pair = -float(c.dist), (n1, n2)
    return dict(
        max_start_penetration_m=round(best, 5),
        pair=pair,
        displacement_m={k: round(d, 5) for k, d in disp.items()},
        max_settle_displacement_m=round(moved[0], 4),
        moved_object=moved[1],
        catastrophic=catastrophic,
    )


PEN_M, EXCESS_M, ABS_M = 0.002, 0.05, 0.30


def flag_records(recs):
    """Refined rule: overlap if penetration > 2 mm; unsettled if any object's displacement exceeds its own baseline
    (median over the seeds of the same configuration) by > 5 cm, or exceeds 30 cm; catastrophic guard faults invalid."""
    groups = collections.defaultdict(list)
    for r in recs:
        for obj, d in (r.get("displacement_m") or {}).items():
            groups[(r["eval_level"], r["task_name"], obj)].append(d)
    base = {k: float(np.median(v)) for k, v in groups.items()}
    for r in recs:
        if "error" in r:
            r.update(valid=False, flag="error")
            continue
        over = [
            (obj, d, base[(r["eval_level"], r["task_name"], obj)])
            for obj, d in r["displacement_m"].items()
            if d - base[(r["eval_level"], r["task_name"], obj)] > EXCESS_M or d > ABS_M
        ]
        if r["max_start_penetration_m"] > PEN_M:
            flag = "overlap"
        elif over:
            flag = "unsettled"
        elif r["catastrophic"].get("physics_glitch"):
            flag = "physics_glitch"
        else:
            flag = None
        r.update(valid=flag is None, flag=flag, unsettled_objects=over)
    return recs


MAX_RESET_TRIES = 50


def safe_reset(env):
    """Reset like ControlEnv.reset but WITHOUT its `finally: continue` (which swallows every exception and interrupt and
    silently re-samples the start): retry only RandomizationError, at most MAX_RESET_TRIES times; anything else
    propagates. Returns (obs, number_of_RandomizationError_retries)."""
    for tries in range(MAX_RESET_TRIES):
        try:
            return env.env.reset(), tries
        except RandomizationError:
            continue
    raise RuntimeError(f"reset failed: {MAX_RESET_TRIES} RandomizationErrors")


def start_digest(env):
    st = env.env.sim.get_state().flatten()
    return hashlib.sha1(np.round(st, 9).tobytes()).hexdigest()


if args.precheck:  # start-validity list, no policy; one record per (config, seed)
    recs = []
    for ((elvl, task), c), ep in jobs:
        env = None
        try:
            env, _ = make_env(c, ep)
            _, tries = safe_reset(env)
            dig = start_digest(env)
            recs.append(
                dict(
                    eval_level=elvl,
                    task_name=task,
                    ep_id=ep,
                    reset_retries=tries,
                    start_sha1=dig,
                    **start_validity(env),
                )
            )
        except Exception as e:
            recs.append(dict(eval_level=elvl, task_name=task, ep_id=ep, error=f"{type(e).__name__}: {e}"))
        finally:
            if env is not None:
                env.close()
        r = recs[-1]
        print(
            elvl,
            task[:40],
            ep,
            r.get("max_start_penetration_m"),
            r.get("max_settle_displacement_m"),
            r.get("moved_object"),
            r.get("error", ""),
            flush=True,
        )
    recs = flag_records(recs)
    with open(args.validity, "w", encoding="utf-8") as handle:
        json.dump(
            {
                "records": recs,
                "n": len(recs),
                "n_valid": sum(r["valid"] for r in recs),
                "sha256": sha256_json(recs),
                "rule": "refined amendment #3 after 10 wait steps: penetration > 2 mm (non-robot contact, >= 1 free body); unsettled if an object's displacement exceeds its per-(config, object) median over the 10 seeds by > 5 cm or exceeds 30 cm; catastrophic guard faults invalid",
            },
            handle,
            indent=1,
        )
    print("PRECHECK_DONE", len(recs), "valid", sum(r["valid"] for r in recs), flush=True)
    sys.exit(0)

from openpi_client import image_tools  # noqa: E402 - precheck runs without a policy client

V = json.loads(pathlib.Path(args.validity).read_text(encoding="utf-8"))
if sha256_json(V["records"]) != V["sha256"]:
    raise ValueError("validity file content does not match its digest")
valid = {(r["eval_level"], r["task_name"], r["ep_id"]): r["valid"] for r in V["records"]}
start_sha = {(r["eval_level"], r["task_name"], r["ep_id"]): r.get("start_sha1") for r in V["records"]}
start_tries = {(r["eval_level"], r["task_name"], r["ep_id"]): r.get("reset_retries") for r in V["records"]}
if len(valid) != len(V["records"]) or set(valid) != {(e, t, ep) for ((e, t), _), ep in jobs}:
    raise ValueError("validity list differs from expected keys")
prompt_map = _load_level5_prompts(pathlib.Path(args.level5_prompt_root))
prompt_order = sorted(prompt_map.keys())


def make_client():
    return connect_policy(args.host, args.port)


client = make_client()
meta = client.get_server_metadata()
identity = dict(
    tag=args.tag,
    server=server_content_identity(meta),
    server_paths={k: meta.get(k) for k in ("ckpt", "critic")},
    configs_sha256=hashlib.sha256(pathlib.Path(args.configs).read_bytes()).hexdigest(),
    validity_sha256=V["sha256"],
    l5_prompts_sha256=sha256_json(
        {t: sorted([list(k), v] for k, v in d.items()) for t, d in prompt_map.items()}
    ),
    trials=args.trials,
    max_steps=args.max_steps,
    code_sha256=sha256_json(
        {
            f: hashlib.sha256((HERE / f).read_bytes()).hexdigest()
            for f in ["fpx_nominal_eval.py", "fpx_common.py", "physics_guard.py"]
        }
    ),
)
out = pathlib.Path(args.out)
identity_check(
    out,
    identity,
    [
        "tag",
        "server",
        "configs_sha256",
        "validity_sha256",
        "l5_prompts_sha256",
        "trials",
        "max_steps",
        "code_sha256",
    ],
)
done, attempts, att_path = resume_state(out, lambda r: (r["eval_level"], r["task_name"], r["ep_id"]))
jobs = [j for i, j in enumerate(jobs) if i % args.num_shards == args.shard]
for ((elvl, task), c), ep in jobs:
    if (elvl, task, ep) in done:
        continue
    attempt = attempts.get((elvl, task, ep), 0) + 1
    with open(att_path, "a") as fh:
        fh.write(
            json.dumps({"key": [elvl, task, ep], "attempt": attempt, "started": time.time(), "tag": args.tag})
            + "\n"
        )
    server_error = False
    t0 = time.time()
    success_step, err, t, q, stage, phys, tag = None, None, 0, 0, "env", None, ""
    env = guard = None
    try:
        env, bddl = make_env(c, ep)
        prompt = parse_bddl_file(bddl)["language"]
        if elvl == "LEVEL5":
            key = _parse_bddl_task_key(bddl.name)
            cands = [(tg, prompt_map[tg][key]) for tg in prompt_order]
            tag, prompt = cands[(ep // 2) % len(cands)]
        stage = "reset"
        obs, tries = safe_reset(env)
        if start_digest(env) != start_sha[(elvl, task, ep)] or tries != start_tries[(elvl, task, ep)]:
            raise RuntimeError("start differs from the frozen precheck start (digest or reset retries)")
        guard = PhysicsGuard(env).attach()
        stage = "wait"
        for _ in range(WAIT):
            obs, _, _, _ = env.step(DUMMY)
            if guard.check_step():
                break
        stage = "rollout"
        plan = collections.deque()
        while t < args.max_steps and guard.reason is None:
            if not plan:
                img = np.ascontiguousarray(obs["agentview_image"][::-1, :])
                wr = np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, :])
                el = {
                    "observation/image": image_tools.convert_to_uint8(
                        image_tools.resize_with_pad(img, 224, 224)
                    ),
                    "observation/wrist_image": image_tools.convert_to_uint8(
                        image_tools.resize_with_pad(wr, 224, 224)
                    ),
                    "observation/state": np.concatenate(
                        (
                            obs["robot0_eef_pos"],
                            quat2axisangle(obs["robot0_eef_quat"]),
                            obs["robot0_gripper_qpos"],
                        )
                    ),
                    "prompt": str(prompt),
                    "fpx_seed": zlib.crc32(f"nominal|{elvl}|{task}|{ep}|{q}".encode()),
                }
                try:
                    res = client.infer(el)
                except Exception:
                    server_error = True
                    raise
                chunk = np.asarray(res["actions"], dtype=np.float32)[:10]
                if chunk.shape != (10, 7) or not np.isfinite(chunk).all():
                    raise RuntimeError(f"bad action chunk {chunk.shape}")
                plan.extend(chunk)
                q += 1
            obs, _, d, _ = env.step(plan.popleft().tolist())
            t += 1
            if guard.check_step():
                break
            if d:
                success_step = t
                break
        phys = guard.summary()
        if phys.get("physics_glitch"):
            success_step, err = None, f"physics: {phys.get('physics_glitch')}"
    except Exception as e:
        success_step, err = None, f"{stage}: {type(e).__name__}: {e} | {traceback.format_exc()[-600:]}"
    finally:
        if guard is not None:
            try:
                phys = phys or guard.summary()
                guard.detach()
            except Exception:
                pass
        if env is not None:
            try:
                env.close()
            except Exception:
                pass
    row = dict(
        tag=args.tag,
        eval_level=elvl,
        task_name=task,
        family=c["family"],
        ep_id=ep,
        attempt=attempt,
        prompt_tag=tag,
        start_valid=valid[(elvl, task, ep)],
        success=success_step is not None,
        success_step=success_step,
        limit_1p1x=c["limit_1p1x"],
        success_1p1x=success_step is not None and success_step <= c["limit_1p1x"],
        success_1200=success_step is not None and success_step <= 1200,
        steps=t,
        queries=q,
        physics=phys,
        error=err,
        elapsed_sec=round(time.time() - t0, 1),
    )
    with open(out, "a") as fh:
        fh.write(json.dumps(row) + "\n")
    print(
        elvl,
        task[:40],
        ep,
        "success" if row["success"] else "fail",
        success_step,
        row["elapsed_sec"],
        (err or "")[:80],
        flush=True,
    )
    if server_error:
        client = reconnect_or_stop(make_client, meta)
print("NOMINAL_DONE", args.shard, flush=True)
