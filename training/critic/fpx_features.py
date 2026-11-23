"""FailPoint-X critic features: frozen pi0.5 VLM prefix embedding (mean over valid prefix tokens, 2048-d) per frame.

The prefix is computed exactly as in Pi0.sample_actions (preprocess_observation(train=False) -> embed_prefix ->
PaliGemma.llm on the prefix only), with the same openpi data transforms as training (LeRobotLiberoDataConfig repack,
LiberoInputs, base-policy norm stats, tokenizer). The VLM has no LoRA, so the base checkpoint gives the frozen features
every trained arm sees. Output per dataset (aligned with the dataset's global frame index):
  <out>/<name>.feat.npy   float16 [N, 2048]
  <out>/<name>.state.npy  float32 [N, 8]   raw (unnormalised) proprio state
  <out>/<name>.final_feat.npy / .final_state.npy for meta/fpx_final_obs.npz (one row per episode), if present
Usage (openpi env, one GPU):
  python fpx_features.py --params $FPX_BASE_CKPT/params --out $FPX_ROOT/features --repos <repo_id>[,<repo_id>...]
"""
import argparse, json, logging, pathlib, time
import numpy as np
import jax, jax.numpy as jnp
import flax.nnx as nnx
import torch
from feature_cache import checkpoint_digest, completed, feature_export

import openpi.models.model as _model
import openpi.models.pi0_config as pi0_config
from openpi.models.pi0 import make_attn_mask
import openpi.training.config as _config
import openpi.training.data_loader as _dl
import openpi.transforms as _transforms
import lerobot.common.datasets.lerobot_dataset as ld

class _ListDataset(torch.utils.data.Dataset):  # module level: picklable for spawn workers
    def __init__(self, items):
        self.items = items
    def __getitem__(self, i):
        return self.items[i]
    def __len__(self):
        return len(self.items)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--params", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--repos", required=True)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--workers", type=int, default=8)  # spawn workers
    ap.add_argument("--limit", type=int, default=0, help="frames per dataset (testing only)")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO)
    digest = checkpoint_digest(args.params)
    with feature_export(args.out, args.limit, digest) as out:
        extract(args, out, digest)


def extract(args, out, digest):

    train_cfg = _config.get_config("pi05_fpx_takeover_bc")          # data transforms + base norm stats
    data_cfg = train_cfg.data.create(train_cfg.assets_dirs, train_cfg.model)
    model_cfg = pi0_config.Pi0Config(pi05=True, action_horizon=10, discrete_state_input=False)  # no LoRA: VLM is frozen
    params = _model.restore_params(args.params, dtype=jnp.bfloat16)
    model = model_cfg.load(params, remove_extra_params=True)
    del params


    @nnx.jit
    def prefix_features(model, obs):
        obs = _model.preprocess_observation(None, obs, train=False)
        tokens, mask, ar = model.embed_prefix(obs)
        attn = make_attn_mask(mask, ar)
        positions = jnp.cumsum(mask, axis=1) - 1
        (prefix_out, _), _ = model.PaliGemma.llm([tokens, None], mask=attn, positions=positions)
        m = mask[..., None].astype(jnp.float32)
        return (prefix_out.astype(jnp.float32) * m).sum(axis=1) / jnp.maximum(m.sum(axis=1), 1.0)




    def run(tds, n):
        loader = torch.utils.data.DataLoader(tds, batch_size=args.batch, shuffle=False, num_workers=args.workers,
                                             collate_fn=_dl._collate_fn, drop_last=False,
                                             multiprocessing_context="spawn" if args.workers > 0 else None,
                                             worker_init_fn=_dl._worker_init_fn if args.workers > 0 else None,
                                             persistent_workers=False)
        feats, done, t0 = [], 0, time.time()
        for batch in loader:
            b = len(batch["state"])
            if b < args.batch:  # pad the last batch to the jitted shape
                batch = jax.tree.map(lambda x: np.concatenate([x, np.repeat(x[-1:], args.batch - b, axis=0)]), batch)
            obs = _model.Observation.from_dict(jax.tree.map(jnp.asarray, batch))
            f = np.asarray(prefix_features(model, obs))[:b]
            feats.append(f.astype(np.float16))
            done += b
            if done % (args.batch * 100) < args.batch:
                logging.info(f"  {done}/{n} frames, {done / (time.time() - t0):.0f} frames/s")
            if done >= n:
                break
        return np.concatenate(feats)[:n]


    for repo in [r.strip() for r in args.repos.split(",") if r.strip()]:
        name = repo.replace("/", "__")
        meta = ld.LeRobotDatasetMetadata(repo)
        ds = ld.LeRobotDataset(repo, delta_timestamps={"actions": [t / meta.fps for t in range(10)]})
        n = len(ds) if not args.limit else min(args.limit, len(ds))
        fo_path = pathlib.Path(meta.root) / "meta" / "fpx_final_obs.npz"
        has_final = fo_path.is_file() and not args.limit
        marker = out / f"{name}.json"
        expected = {"repo": repo, "frames": int(n), "params_digest": digest,
                    "final": bool(has_final), "limit": args.limit}
        suffixes = ["state", "feat"]
        if has_final:
            suffixes.extend(["final_state", "final_feat"])
        if completed(marker, expected, [out / f"{name}.{s}.npy" for s in suffixes]):
            logging.info(f"skip {repo} (complete, matching checkpoint)")
            continue
        assert list(ds.hf_dataset["index"][:n]) == list(range(n)), "dataset index is not the row order"
        state = np.stack([np.asarray(s, dtype=np.float32) for s in ds.hf_dataset["state"][:n]])
        tds = _dl.transform_dataset(_dl.TransformedDataset(ds, [_transforms.PromptFromLeRobotTask(meta.tasks)]), data_cfg)
        logging.info(f"{repo}: {n} frames")
        feat = run(tds if not args.limit else torch.utils.data.Subset(tds, range(n)), n)
        assert feat.shape == (n, 2048) and np.isfinite(feat).all()
        np.save(out / f"{name}.state.npy", state)
        np.save(out / f"{name}.feat.npy", feat)
        if has_final:
            fo = np.load(fo_path)
            fimg, fwr, fst = fo["image"], fo["wrist_image"], fo["state"]  # decompress once
            eps = [meta.episodes[e] for e in range(meta.total_episodes)]
            items = [{"image": torch.from_numpy(fimg[e]).permute(2, 0, 1).float() / 255.0,
                      "wrist_image": torch.from_numpy(fwr[e]).permute(2, 0, 1).float() / 255.0,
                      "state": torch.from_numpy(fst[e]),
                      "actions": torch.zeros(10, 7),
                      "prompt": eps[e]["tasks"][0]} for e in range(len(eps))]
            ffeat = run(_dl.transform_dataset(_ListDataset(items), data_cfg), len(items))
            np.save(out / f"{name}.final_feat.npy", ffeat)
            np.save(out / f"{name}.final_state.npy", fst.astype(np.float32))
        tmp = out / f"{name}.json.tmp"
        tmp.write_text(json.dumps({**expected, "params": args.params}))
        tmp.replace(marker)  # atomic completion marker
        logging.info(f"done {repo}")


if __name__ == "__main__":
    main()
