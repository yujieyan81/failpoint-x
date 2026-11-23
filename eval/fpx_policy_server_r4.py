"""FailPoint-X policy server, revision 4 (one-time shared-prefix check: action baseline over all n samples, feature
tolerance calibrated; used only for the first / rerank modes, single-mode arms keep revision 3). (openpi env, one GPU): a trained openpi checkpoint behind openpi's websocket protocol.

Modes
  single  one flow-matching sample per query (all trained arms, Base-restart)
  first   N samples per query from the same observation, execute sample 0 (same N and sampling path as rerank;
          implementation / inference-budget control for the reranking arms)
  rerank  N samples, execute argmax_i min(Q1,Q2)(s, a_i) of a critic trained by fpx_critic.py (IDQL: IQL critic;
          CQL: conservative critic). s = [frozen-VLM prefix feature (2048) | raw state (8)] computed by THIS policy's
          model: the VLM is frozen in every arm, so it equals the features the critic was trained on.
Reproducibility: the client sends "fpx_seed" with every query; the sampling key is jax.random.key(fpx_seed).
Usage from the patched OpenPI environment:
  python "$FPX_REVIEW/eval/fpx_policy_server_r4.py" --config pi05_fpx_takeover_bc --ckpt "$FPX_BC_CKPT" --mode first --n 32
For IDQL-R2 use --mode rerank --n 32 --critic "$FPX_WEIGHTS_DIR/critic_iql_r2.pt" --verify-features "$FPX_FEATURES".
The bundled critic module is in training/critic/. See training/README.md for the checkpoint and server for each arm.
"""
import argparse, hashlib, logging, sys, time
import pathlib as _pl
ap = argparse.ArgumentParser()
ap.add_argument("--config", required=True); ap.add_argument("--ckpt", required=True)
ap.add_argument("--port", type=int, default=8000)
ap.add_argument("--mode", choices=["single", "first", "rerank"], default="single")
ap.add_argument("--n", type=int, default=32)
ap.add_argument("--critic")
ap.add_argument("--critic-code", type=_pl.Path, default=_pl.Path(__file__).resolve().parents[1] / "training" / "critic",
                help="directory containing fpx_critic.py (defaults to the bundled implementation)")
ap.add_argument("--verify-features", help="features dir used to train the critic (fpx_features.py output)")
ap.add_argument("--verify-repo", default="local/fpx_takeover_success_v1/formal_r000_v1")
args = ap.parse_args()
logging.basicConfig(level=logging.INFO, force=True)
if args.mode == "rerank":
    if not args.critic or not args.verify_features:
        ap.error("--mode rerank needs --critic and --verify-features")
    if not (args.critic_code / "fpx_critic.py").is_file():
        ap.error(f"missing critic implementation: {args.critic_code / 'fpx_critic.py'}")
    if not _pl.Path(args.critic).is_file():
        ap.error(f"missing critic checkpoint: {args.critic}")
    feature_file = _pl.Path(args.verify_features) / (args.verify_repo.replace("/", "__") + ".feat.npy")
    if not feature_file.is_file():
        ap.error(f"missing verification features: {feature_file}")

import numpy as np
import jax, jax.numpy as jnp
import flax.nnx as nnx
import torch

import openpi.models.model as _model
from openpi.models.pi0 import make_attn_mask
from openpi.policies import policy_config as _policy_config
from openpi.serving import websocket_policy_server
from openpi.training import config as _config

policy = _policy_config.create_trained_policy(_config.get_config(args.config), args.ckpt)
model = policy._model


@nnx.jit
def prefix_feature(model, obs):
    obs = _model.preprocess_observation(None, obs, train=False)
    tokens, mask, ar = model.embed_prefix(obs)
    (out, _), _ = model.PaliGemma.llm([tokens, None], mask=make_attn_mask(mask, ar), positions=jnp.cumsum(mask, axis=1) - 1)
    m = mask[..., None].astype(jnp.float32)
    return (out.astype(jnp.float32) * m).sum(axis=1) / jnp.maximum(m.sum(axis=1), 1.0)


def _kv_batch_axis(obs1):
    """Find the batch axis of the KV cache from abstract shapes of the real prefix at batch 1 and batch 2."""
    o = _model.preprocess_observation(None, obs1, train=False)
    tokens, mask, ar = model.embed_prefix(o)

    def kv_for(b):
        t, mk = jnp.repeat(tokens, b, axis=0), jnp.repeat(mask, b, axis=0)
        _, kv = model.PaliGemma.llm([t, None], mask=make_attn_mask(mk, ar), positions=jnp.cumsum(mk, axis=1) - 1)
        return kv
    s1 = jax.tree.leaves(jax.eval_shape(lambda: kv_for(1)))
    s2 = jax.tree.leaves(jax.eval_shape(lambda: kv_for(2)))
    axes = {[i for i, (a, b) in enumerate(zip(x.shape, y.shape)) if a != b][0] for x, y in zip(s1, s2)}
    assert len(axes) == 1, axes
    return axes.pop()


KV_AXIS = None


def shared_prefix_sample(model, rng, obs1, n, num_steps=10):
    """pi0.sample_actions for N noise samples of ONE observation, computing the VLM prefix once and tiling its KV cache
    (mathematically identical to sampling a batch of N copies). Also returns the frozen-VLM prefix feature."""
    obs1 = _model.preprocess_observation(None, obs1, train=False)
    obsn = jax.tree.map(lambda x: jnp.repeat(x, n, axis=0), obs1)
    dt = -1.0 / num_steps
    noise = jax.random.normal(rng, (n, model.action_horizon, model.action_dim))
    prefix_tokens, prefix_mask, prefix_ar_mask = model.embed_prefix(obs1)
    positions = jnp.cumsum(prefix_mask, axis=1) - 1
    (prefix_out, _), kv1 = model.PaliGemma.llm([prefix_tokens, None], mask=make_attn_mask(prefix_mask, prefix_ar_mask), positions=positions)
    m = prefix_mask[..., None].astype(jnp.float32)
    feat = (prefix_out.astype(jnp.float32) * m).sum(axis=1) / jnp.maximum(m.sum(axis=1), 1.0)
    kv_cache = jax.tree.map(lambda x: jnp.repeat(x, n, axis=KV_AXIS), kv1)
    prefix_mask_n = jnp.repeat(prefix_mask, n, axis=0)

    def step(carry):
        x_t, time = carry
        suffix_tokens, suffix_mask, suffix_ar_mask, adarms_cond = model.embed_suffix(obsn, x_t, jnp.broadcast_to(time, n))
        suffix_attn = make_attn_mask(suffix_mask, suffix_ar_mask)
        prefix_attn = jnp.repeat(prefix_mask_n[:, None, :], suffix_tokens.shape[1], axis=1)
        full = jnp.concatenate([prefix_attn, suffix_attn], axis=-1)
        pos = jnp.sum(prefix_mask_n, axis=-1)[:, None] + jnp.cumsum(suffix_mask, axis=-1) - 1
        (_, suffix_out), _ = model.PaliGemma.llm([None, suffix_tokens], mask=full, positions=pos, kv_cache=kv_cache,
                                                 adarms_cond=[None, adarms_cond])
        v_t = model.action_out_proj(suffix_out[:, -model.action_horizon:])
        return x_t + dt * v_t, time + dt

    x0, _ = jax.lax.while_loop(lambda c: c[1] >= -dt / 2, step, (noise, 1.0))
    return x0, feat[0], noise


shared_prefix_sample_jit = nnx.jit(shared_prefix_sample, static_argnums=(3,))
CHECKED = {"done": False}

critic = None
if args.mode == "rerank":
    sys.path.insert(0, str(args.critic_code))
    from fpx_critic import Critic  # same network definition the weights were trained with
    ck = torch.load(args.critic, map_location="cpu", weights_only=False)
    critic = Critic(ck["sdim"] - 0, ck["adim"]); critic.load_state_dict(ck["state_dict"]); critic.eval()
    stats = {k: np.asarray(ck[k], dtype=np.float32) for k in ["fm", "fsd", "sm", "ssd", "am", "asd"]}
    for k, v in stats.items():
        if not np.isfinite(v).all() or (k.endswith("sd") and not (v > 0).all()):
            raise SystemExit(f"critic normalisation statistic {k} is not finite / positive")

    # Feature-source check: the critic was trained on offline features (fpx_features.py) of the base VLM; recompute a
    # few frames with THIS policy's model through the training data transforms and compare.
    import lerobot.common.datasets.lerobot_dataset as _ld
    import openpi.transforms as _tr
    _cfg = _config.get_config("pi05_fpx_takeover_bc"); _dc = _cfg.data.create(_cfg.assets_dirs, _cfg.model)
    _meta = _ld.LeRobotDatasetMetadata(args.verify_repo)
    _ds = _ld.LeRobotDataset(args.verify_repo, delta_timestamps={"actions": [t / _meta.fps for t in range(10)]})
    _offline = np.load(feature_file, mmap_mode="r")
    _repack = _tr.compose([_tr.PromptFromLeRobotTask(_meta.tasks), *_dc.repack_transforms.inputs])
    _worst = 0.0
    for _i in [i for i in [0, 1, 50, 100, 200, 400, 800, 1600] if i < len(_ds)]:
        _x = policy._input_transform(_repack(dict(_ds[_i])))
        _f = np.asarray(prefix_feature(model, _model.Observation.from_dict(jax.tree.map(lambda x: jnp.asarray(np.asarray(x)[None]), _x))))[0]
        _o = np.asarray(_offline[_i], dtype=np.float32)
        _cos = float(_f @ _o / (np.linalg.norm(_f) * np.linalg.norm(_o)))
        _worst = max(_worst, float(np.abs(_f - _o).max()))
        if _cos < 0.999:
            raise SystemExit(f"feature-source check failed at frame {_i}: cosine {_cos:.4f}")
    logging.info(f"feature-source check passed: 8 frames, cosine >= 0.999, max|diff| {_worst:.3e}")


def _digest(path):
    """Content identity: sha256 of a file, or of all files (relative path + bytes) under a checkpoint dir."""
    p = _pl.Path(path)
    h = hashlib.sha256()
    files = [p] if p.is_file() else sorted(x for x in p.rglob("*") if x.is_file())
    for f in files:
        h.update(str(f.relative_to(p) if p.is_dir() else f.name).encode())
        with open(f, "rb") as fh:
            for block in iter(lambda: fh.read(16 << 20), b""):
                h.update(block)
    return h.hexdigest()


META = {"feature_source_checked": bool(args.verify_features), "fpx_mode": args.mode, "fpx_n": args.n if args.mode != "single" else 1, "config": args.config, "ckpt": args.ckpt,
        "ckpt_digest": _digest(args.ckpt), "critic": args.critic, "critic_sha256": _digest(args.critic) if args.critic else None,
        "server_sha256": hashlib.sha256(_pl.Path(__file__).read_bytes()).hexdigest()}


class FpxPolicy:
    def __init__(self):
        self._rng = jax.random.key(0)

    @property
    def metadata(self):
        return META

    def infer(self, obs: dict) -> dict:
        obs = dict(obs)
        seed = obs.pop("fpx_seed", None)
        if seed is None:
            self._rng, rng = jax.random.split(self._rng)
        else:
            rng = jax.random.key(int(seed))
        t0 = time.monotonic()
        global KV_AXIS
        inputs = policy._input_transform(jax.tree.map(lambda x: x, obs))
        n = 1 if args.mode == "single" else args.n
        one = _model.Observation.from_dict(jax.tree.map(lambda x: jnp.asarray(np.asarray(x)[None]), inputs))
        if args.mode == "single":
            acts = np.asarray(policy._sample_actions(rng, one, **policy._sample_kwargs))
            feat = None
        else:
            if KV_AXIS is None:
                KV_AXIS = _kv_batch_axis(one)
                logging.info(f"KV cache batch axis = {KV_AXIS}")
            acts, feat, noise = shared_prefix_sample_jit(model, rng, one, n)
            acts, feat = np.asarray(acts), np.asarray(feat)
            if not CHECKED["done"]:  # one-time equivalence check against openpi's own batched sampler (same noise)
                batched = _model.Observation.from_dict(jax.tree.map(lambda x: jnp.asarray(np.repeat(np.asarray(x)[None], n, axis=0)), inputs))
                ref = np.asarray(policy._sample_actions(rng, batched, noise=noise, **policy._sample_kwargs))
                ref1 = np.asarray(policy._sample_actions(rng, one, noise=noise[:1], **policy._sample_kwargs))
                ref_feat = np.asarray(prefix_feature(model, one))[0]
                ref_feat_n = np.asarray(prefix_feature(model, batched))[0]  # same prefix computed at batch N
                d_act, d_feat = float(np.abs(ref - acts).max()), float(np.abs(ref_feat - feat).max())
                # openpi's own batch-1 vs batch-N bf16 difference over ALL n samples (rev 3 compared sample 0 only while
                # d_act takes the max over n samples: some noise draws are far more sensitive than others)
                ref1_all = np.concatenate([np.asarray(policy._sample_actions(rng, one, noise=noise[i:i + 1], **policy._sample_kwargs))
                                           for i in range(n)])
                base = float(np.abs(ref1_all - ref).max())
                d_med = float(np.median(np.abs(ref - acts).reshape(n, -1).max(1)))
                base_med = float(np.median(np.abs(ref1_all - ref).reshape(n, -1).max(1)))
                base_feat = float(np.abs(ref_feat_n - ref_feat).max())
                cos_feat = float(feat @ ref_feat / (np.linalg.norm(feat) * np.linalg.norm(ref_feat)))
                rel_feat = float(np.linalg.norm(feat - ref_feat) / np.linalg.norm(ref_feat))
                logging.info(f"shared-prefix check: max|a - a_ref| = {d_act:.2e} (openpi batch1-vs-batchN baseline "
                             f"{base:.2e}; per-sample medians {d_med:.2e} vs {base_med:.2e}), max|feat - feat_ref| = {d_feat:.2e} (batch1-vs-batchN baseline {base_feat:.2e}, "
                             f"max|feat_ref| {float(np.abs(ref_feat).max()):.2e}, cosine {cos_feat:.7f}, rel L2 {rel_feat:.2e})")
                # rev 4 (2026-11-10): the absolute 1e-2 feature bound of rev 3 was calibrated on the RTX 5090 (difference
                # exactly 0); on H200 the separately jitted prefix differs by bf16 fusion noise (7.3e-2, deterministic).
                # Accept the feature if it is within the absolute bound, OR within 4x openpi's own batch-1-vs-batch-N
                # feature difference, OR at cosine >= 0.9999 (10x stricter in 1 - cos than the frozen feature-source check)
                # together with a relative L2 error <= 1e-2 (bounds the magnitude too).
                # Actions: the max over the n samples against openpi's own max, AND the per-sample median against openpi's
                # own median (a structural error that shifts most samples cannot hide behind one sensitive sample).
                feat_ok = d_feat <= max(1e-2, 4 * base_feat) or (cos_feat >= 0.9999 and rel_feat <= 1e-2)
                act_ok = d_act <= max(0.05, 4 * base) and d_med <= max(0.05, 4 * base_med)
                if not (act_ok and feat_ok):  # also catches NaN
                    raise RuntimeError(f"shared-prefix sampler differs from openpi sample_actions ({d_act}, {d_feat})")
                CHECKED["done"] = True
        if not np.isfinite(acts).all() or (feat is not None and not np.isfinite(feat).all()):
            raise FloatingPointError("non-finite actions or features")
        state = np.asarray(inputs["state"])
        chunks = [np.asarray(policy._output_transform({"state": state, "actions": acts[i]})["actions"]) for i in range(n)]
        info = {"mode": args.mode, "n": n}
        idx = 0
        if args.mode == "rerank":
            raw_state = np.asarray(obs["observation/state"], dtype=np.float32)
            s = np.concatenate([(feat - stats["fm"]) / stats["fsd"], (raw_state - stats["sm"]) / stats["ssd"]]).astype(np.float32)
            A = np.stack([((c[:10, :7] - stats["am"]) / stats["asd"]).reshape(-1) for c in chunks]).astype(np.float32)
            A = np.concatenate([A, np.ones((n, 10), np.float32)], 1)  # full chunks: validity mask all ones
            with torch.no_grad():
                q = torch.min(*critic.q(torch.from_numpy(np.repeat(s[None], n, 0)), torch.from_numpy(A))).numpy()
            if not np.isfinite(q).all():
                raise FloatingPointError("non-finite critic values")
            idx = int(np.argmax(q)); info.update(q=q.tolist(), idx=idx)
        info["infer_ms"] = (time.monotonic() - t0) * 1000
        return {"actions": chunks[idx], "fpx": info}


server = websocket_policy_server.WebsocketPolicyServer(policy=FpxPolicy(), host="0.0.0.0", port=args.port,
                                                       metadata=META)
logging.info(f"serving {args.config} {args.ckpt} mode={args.mode} n={args.n} on :{args.port}")
server.serve_forever()
