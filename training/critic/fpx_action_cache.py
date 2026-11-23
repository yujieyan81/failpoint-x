"""FailPoint-X action-sample cache for the one-step AWAC / CQL critics.

For every frame of every RL dataset (and every stored final observation), sample K = 8 action chunks from the trained
Takeover-BC actor (pi05_fpx_takeover_bc, seed-42 run, last checkpoint) with openpi's flow-matching sampler (10 Euler
steps). The VLM prefix of each observation is computed once and its KV cache is tiled K times (identical to sampling a
batch of K copies; checked against openpi's own sampler on the first batch). Inputs go through the same openpi data
transforms as training and feature extraction; outputs go through the policy's output transforms, so cached chunks are
in the dataset's raw action space (10 x 7), like the `actions` column.
Noise is a pure function of (repo, row): key = fold_in(fold_in(key(42), crc32(repo)), row) -> independent of batching
and sharding. Final observations use rows N .. N + E - 1.
Output per dataset (aligned with the dataset's global frame index):
  <out>/<name>.acts.npy        float32 [N, K, 10, 7]
  <out>/<name>.final_acts.npy  float32 [E, K, 10, 7]   if meta/fpx_final_obs.npz exists
  <out>/<name>.cache.json      completion marker (written last, atomically): repo, frames, K, seed, ckpt, ckpt digest
A repo whose marker exists is skipped only if the marker's actor digest / config / K / seed / steps match; otherwise the
script stops ( tier-3 review r1).
Usage (openpi env, one GPU; split across GPUs by repo):
  python fpx_action_cache.py --ckpt <takeover_bc ckpt dir> --out $FPX_ROOT/action_cache --repos <repo>[,<repo>...]
"""
import argparse, hashlib, json, logging, pathlib, time, zlib
import numpy as np
import jax, jax.numpy as jnp
import flax.nnx as nnx
import torch

import openpi.models.model as _model
from openpi.models.pi0 import make_attn_mask
from openpi.policies import policy_config as _policy_config
import openpi.training.config as _config
import openpi.training.data_loader as _dl
import openpi.transforms as _transforms
import lerobot.common.datasets.lerobot_dataset as ld

K, SEED, NUM_STEPS = 8, 42, 10


class _ListDataset(torch.utils.data.Dataset):  # module level: picklable for spawn workers
    def __init__(self, items):
        self.items = items
    def __getitem__(self, i):
        return self.items[i]
    def __len__(self):
        return len(self.items)


def ckpt_digest(path):
    h = hashlib.sha256(); p = pathlib.Path(path)
    for f in sorted(x for x in p.rglob("*") if x.is_file()):
        h.update(str(f.relative_to(p)).encode())
        with open(f, "rb") as fh:
            for block in iter(lambda: fh.read(16 << 20), b""):
                h.update(block)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True, help="trained Takeover-BC checkpoint dir (params/, assets/)")
    ap.add_argument("--config", default="pi05_fpx_takeover_bc")
    ap.add_argument("--out", required=True)
    ap.add_argument("--repos", required=True)
    ap.add_argument("--batch", type=int, default=32, help="observations per step (x K samples)")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0, help="frames per dataset (testing only; no marker is written)")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, force=True)
    out = pathlib.Path(args.out); out.mkdir(parents=True, exist_ok=True)

    train_cfg = _config.get_config(args.config)
    data_cfg = train_cfg.data.create(train_cfg.assets_dirs, train_cfg.model)  # same transforms as training / features
    policy = _policy_config.create_trained_policy(train_cfg, args.ckpt)
    model = policy._model
    digest = ckpt_digest(args.ckpt)
    logging.info(f"actor {args.config} {args.ckpt} digest {digest}")
    H, D = model.action_horizon, model.action_dim

    def kv_axis_for(obs1):
        o = _model.preprocess_observation(None, obs1, train=False)
        tokens, mask, ar = model.embed_prefix(o)
        def kv_for(b):
            t, mk = jnp.repeat(tokens, b, axis=0), jnp.repeat(mask, b, axis=0)
            _, kv = model.PaliGemma.llm([t, None], mask=make_attn_mask(mk, ar), positions=jnp.cumsum(mk, axis=1) - 1)
            return kv
        s1 = jax.tree.leaves(jax.eval_shape(lambda: kv_for(1))); s2 = jax.tree.leaves(jax.eval_shape(lambda: kv_for(2)))
        axes = {[i for i, (a, b) in enumerate(zip(x.shape, y.shape)) if a != b][0] for x, y in zip(s1, s2)}
        assert len(axes) == 1, axes
        return axes.pop()

    def sample_k(model, obs, noise, kv_axis):
        """obs: batch B; noise [B*K, H, D] ordered b*K + k. Prefix once per observation, KV tiled K times."""
        obs = _model.preprocess_observation(None, obs, train=False)
        obsk = jax.tree.map(lambda x: jnp.repeat(x, K, axis=0), obs)
        pt, pm, par = model.embed_prefix(obs)
        _, kv = model.PaliGemma.llm([pt, None], mask=make_attn_mask(pm, par), positions=jnp.cumsum(pm, axis=1) - 1)
        kv = jax.tree.map(lambda x: jnp.repeat(x, K, axis=kv_axis), kv)
        pmk = jnp.repeat(pm, K, axis=0); n = noise.shape[0]; dt = -1.0 / NUM_STEPS

        def step(carry):
            x_t, time = carry
            st, sm, sar, cond = model.embed_suffix(obsk, x_t, jnp.broadcast_to(time, n))
            full = jnp.concatenate([jnp.repeat(pmk[:, None, :], st.shape[1], axis=1), make_attn_mask(sm, sar)], axis=-1)
            pos = jnp.sum(pmk, axis=-1)[:, None] + jnp.cumsum(sm, axis=-1) - 1
            (_, so), _ = model.PaliGemma.llm([None, st], mask=full, positions=pos, kv_cache=kv, adarms_cond=[None, cond])
            return x_t + dt * model.action_out_proj(so[:, -model.action_horizon:]), time + dt

        x0, _ = jax.lax.while_loop(lambda c: c[1] >= -dt / 2, step, (noise, 1.0))
        return x0

    sample_k_jit = nnx.jit(sample_k, static_argnums=(3,))

    def noise_for(repo, rows):
        base = jax.random.fold_in(jax.random.key(SEED), zlib.crc32(repo.encode()) & 0x7FFFFFFF)
        ks = jax.vmap(lambda r: jax.random.fold_in(base, r))(jnp.asarray(rows, dtype=jnp.uint32))
        return jax.vmap(lambda k: jax.random.normal(k, (K, H, D)))(ks).reshape(len(rows) * K, H, D)

    state = {"kv_axis": None, "checked": False}

    def run(tds, n, repo, row0):
        loader = torch.utils.data.DataLoader(tds, batch_size=args.batch, shuffle=False, num_workers=args.workers,
                                             collate_fn=_dl._collate_fn, drop_last=False,
                                             multiprocessing_context="spawn" if args.workers > 0 else None,
                                             worker_init_fn=_dl._worker_init_fn if args.workers > 0 else None)
        res = np.empty((n, K, H, 7), np.float32); done, t0 = 0, time.time()
        for batch in loader:
            b = len(batch["state"])
            if b < args.batch:  # pad the last batch to the jitted shape
                batch = jax.tree.map(lambda x: np.concatenate([x, np.repeat(x[-1:], args.batch - b, axis=0)]), batch)
            obs = _model.Observation.from_dict(jax.tree.map(jnp.asarray, batch))
            if state["kv_axis"] is None:
                state["kv_axis"] = kv_axis_for(jax.tree.map(lambda x: x[:1], obs))
                logging.info(f"KV cache batch axis = {state['kv_axis']}")
            rows = np.arange(row0 + done, row0 + done + args.batch)
            noise = noise_for(repo, rows)
            acts = np.asarray(sample_k_jit(model, obs, noise, state["kv_axis"])).reshape(args.batch, K, H, D)
            if not state["checked"]:  # equivalence with openpi's sampler on K copies of the first observation
                o1 = jax.tree.map(lambda x: jnp.repeat(x[:1], K, axis=0), obs)
                ref = np.asarray(model.sample_actions(jax.random.key(0), o1, num_steps=NUM_STEPS, noise=noise[:K]))
                ref1 = np.asarray(model.sample_actions(jax.random.key(0), jax.tree.map(lambda x: x[:1], obs), num_steps=NUM_STEPS, noise=noise[:1]))
                d, base = float(np.abs(ref - acts[0]).max()), float(np.abs(ref1[0] - ref[0]).max())
                logging.info(f"sampler check: max|a - a_ref| = {d:.2e} (openpi batch1-vs-batchK baseline {base:.2e})")
                if not d <= max(0.05, 4 * base):
                    raise RuntimeError(f"batched shared-prefix sampler differs from openpi sample_actions ({d})")
                state["checked"] = True
            if not np.isfinite(acts).all():
                raise FloatingPointError("non-finite sampled actions")
            st = np.asarray(batch["state"])
            for i in range(b):
                for k in range(K):
                    res[done + i, k] = np.asarray(policy._output_transform({"state": st[i], "actions": acts[i, k]})["actions"])[:H, :7]
            done += b
            if done % (args.batch * 50) < args.batch:
                logging.info(f"  {repo}: {done}/{n} states, {done / (time.time() - t0):.1f} states/s")
            if done >= n:
                break
        return res

    for repo in [r.strip() for r in args.repos.split(",") if r.strip()]:
        name = repo.replace("/", "__")
        if (out / f"{name}.cache.json").exists():  # resume only onto a cache of the SAME actor and settings
            old = json.load(open(out / f"{name}.cache.json"))
            want = {"K": K, "seed": SEED, "num_steps": NUM_STEPS, "config": args.config, "ckpt_digest": digest}
            bad = {k: (old.get(k), v) for k, v in want.items() if old.get(k) != v}
            if bad:
                raise SystemExit(f"{out} holds a cache of {repo} from a different actor/settings {bad}: use a fresh --out")
            logging.info(f"skip {repo} (complete, same actor)"); continue
        meta = ld.LeRobotDatasetMetadata(repo)
        ds = ld.LeRobotDataset(repo, delta_timestamps={"actions": [t / meta.fps for t in range(10)]})
        n = len(ds) if not args.limit else min(args.limit, len(ds))
        assert list(ds.hf_dataset["index"][:n]) == list(range(n)), "dataset index is not the row order"
        tds = _dl.transform_dataset(_dl.TransformedDataset(ds, [_transforms.PromptFromLeRobotTask(meta.tasks)]), data_cfg)
        logging.info(f"{repo}: {n} frames")
        acts = run(tds if not args.limit else torch.utils.data.Subset(tds, range(n)), n, repo, 0)
        np.save(out / f"{name}.acts.npy", acts)
        fo_path = pathlib.Path(meta.root) / "meta" / "fpx_final_obs.npz"
        has_final = fo_path.exists()
        if has_final:
            fo = np.load(fo_path); fimg, fwr, fst = fo["image"], fo["wrist_image"], fo["state"]
            eps = [meta.episodes[e] for e in range(meta.total_episodes)]
            items = [{"image": torch.from_numpy(fimg[e]).permute(2, 0, 1).float() / 255.0,
                      "wrist_image": torch.from_numpy(fwr[e]).permute(2, 0, 1).float() / 255.0,
                      "state": torch.from_numpy(fst[e]), "actions": torch.zeros(10, 7),
                      "prompt": eps[e]["tasks"][0]} for e in range(len(eps))]
            facts = run(_dl.transform_dataset(_ListDataset(items), data_cfg), len(items), repo, len(ds))
            np.save(out / f"{name}.final_acts.npy", facts)
        if args.limit:
            logging.info(f"limit set: no completion marker for {repo}"); continue
        tmp = out / f"{name}.cache.json.tmp"
        json.dump({"repo": repo, "frames": int(n), "final": bool(has_final), "K": K, "seed": SEED, "num_steps": NUM_STEPS,
                   "config": args.config, "ckpt": args.ckpt, "ckpt_digest": digest}, open(tmp, "w"))
        tmp.rename(out / f"{name}.cache.json")
        logging.info(f"done {repo}")


if __name__ == "__main__":
    main()
