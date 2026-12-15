# FailPoint-X Benchmark

FailPoint-X evaluates how a vision–language–action policy recovers from recorded failures and how often it completes tasks from nominal starts.

[中文说明](README_zh.md) · [Project website](https://failpoint-x-benchmark.yujieyan81.chatgpt.site) · [Paper on arXiv](https://arxiv.org/abs/2611.33769) · [BibTeX](CITATION.bib) · [MIT license](LICENSE)

| Goal | What you need |
| --- | --- |
| Reproduce the archived Base-restart scores | Python 3.9+ and this repository |
| Evaluate your policy from nominal starts | Bundled client, LIBERO-X, Linux with EGL, and an OpenPI-compatible policy server |
| Evaluate recovery | The same environment and authorized access to the recorded simulator states |

## Score the example offline

```bash
git clone https://github.com/yujieyan81/failpoint-x.git
cd failpoint-x
python3 -m failpoint_x score \
  --recovery examples/base_restart/rec.jsonl \
  --nominal examples/base_restart/norm.jsonl
```

Scoring uses the Python standard library. To install the CLI in your current environment, run `python3 -m pip install .`. You can then use `failpoint-x` anywhere in place of `python3 -m failpoint_x`.

| Base-restart metric | Expected result |
| --- | ---: |
| Recovery, L1–L3 | 22.2% |
| Recovery, L4–L5 | 7.6% |
| Nominal, 1,200 steps | 43.9% (192/437) |
| Nominal, task-specific 1.1T deadline | 33.6% (147/437) |

The example contains the scoring fields for all 1,152 recovery rollouts and 500 scheduled nominal starts. The JSON report gives checkpoint point estimates. Run `python3 -m unittest discover -s tests -v` to check the scorer and launcher offline.

## Evaluate your own policy

### Set up the simulation client

Start in the project root on a Linux host with EGL support. Use a separate Python 3.10 environment for the simulator. The launcher loads LIBERO-X and its OpenPI client directly from the checkout.

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-sim.txt
git clone https://github.com/meituan/LIBERO-X.git LIBERO-X
git -C LIBERO-X checkout f528726421c7211d8eb05fe48e9e5e2535ccc813
export MUJOCO_GL=egl
export LIBERO_CONFIG_PATH="$PWD/.venv/libero-config"
PYTHONPATH="$PWD/LIBERO-X" python -c "import libero.libero"
```

Choose `N` at the initial LIBERO dataset-path prompt to use the default. The simulator uses MuJoCo 2.3.0 and robosuite 1.4.0. Check the client, task files and all five L5 prompt files before starting a policy server.

```bash
python -m failpoint_x run --track nominal --liberox LIBERO-X \
  --output results/my_policy --tag my_policy --check
```

`--check` validates files without running simulation. `--dry-run` prints the underlying commands.

### Connect a policy and run nominal evaluation

Start your policy server in its own environment. The default address is `127.0.0.1:8000`. Send stable model metadata on connection, including a checkpoint content digest under `ckpt_digest` or `params_digest`. Each query contains two 224 × 224 RGB arrays (`observation/image`, `observation/wrist_image`), an eight-dimensional `observation/state`, a language `prompt` and a deterministic `fpx_seed`. Return an `actions` array with at least ten finite 7-D environment actions. The client executes the first ten.

```bash
python -m failpoint_x run --track nominal --liberox LIBERO-X \
  --output results/my_policy --tag my_policy --host 127.0.0.1 --port 8000
python -m failpoint_x score --nominal results/my_policy/norm.shard*[0-9].jsonl
```

Use a separate output directory per checkpoint. To distribute the work, add `--shard I --num-shards N` to each launch with a distinct index from 0 to N−1. Repeat the same command to resume an interrupted shard. Wait for all shards before scoring.

### Run recovery and nominal evaluation with the original kit

The [original evaluation kit](https://huggingface.co/Adam-YAN/fpx-posttrain-code) requires an authorized Hugging Face account. It supplies the recorded simulator states under `eval/test_bundle/rollouts/`. Download the pinned revision with the authenticated Hugging Face CLI. The original recovery client also imports PyTorch and imageio. Follow the kit's environment instructions and use its clients for both tracks in a fresh output directory.

```bash
hf download Adam-YAN/fpx-posttrain-code \
  --revision 6a76c4952974112969a069471e17e149e6c664c9 \
  --include 'eval/*' README.md openpi_fpx.diff --local-dir hf-kit
python -m failpoint_x run --harness hf-kit/eval --liberox LIBERO-X \
  --output results/full_run --tag my_policy --host 127.0.0.1 --port 8000
python -m failpoint_x score \
  --recovery results/full_run/rec.shard*[0-9].jsonl \
  --nominal results/full_run/norm.shard*[0-9].jsonl
```

Use `--track recovery` and `score --recovery` for recovery alone. The bundled recovery client also accepts the recorded files at the relative paths in [its manifest](failpoint_x/eval/test_bundle/test_manifest.json), under `failpoint_x/eval/test_bundle/rollouts/` in a source checkout. Keep the same client version across both tracks.

To serve Base-restart, follow the kit's `README.md` and `eval/RUN_EVAL.md` in a separate patched OpenPI environment. Set `FPX_EVAL_DIR` to the absolute path of `hf-kit/eval` and `FPX_BASE_CKPT` to the [base checkpoint](https://huggingface.co/Adam-YAN/pi05-liberox-base) directory containing `params/` and `assets/`.

```bash
python "$FPX_EVAL_DIR/fpx_policy_server.py" --config pi05_liberox \
  --ckpt "$FPX_BASE_CKPT" --mode single --port 8000
```

[Post-training code and serving instructions](https://github.com/yujieyan81/failpoint-x/tree/399e952d21aecf3a15416c8d188ec9dd1fc11b64/training) · [Recovery training data](https://huggingface.co/datasets/Adam-YAN/fpx_takeover_success_v1)

## Scoring protocol

- **Recovery.** The frozen roster has 384 points, each repeated three times with indices 0, 1 and 2. The client runs up to 1,800 steps. The primary score uses success by step 1,200. Average repeats per point, points per family and level, covered levels per family, then families. L1–L3 and L4–L5 cover ten and nine families respectively. The report also includes the pooled success count.
- **Nominal.** Supply all 500 scheduled (level, task, episode) keys. The frozen mask selects 437 valid starts. Both success rates pool those starts using the respective deadlines. Recorded faults count as failures.
- **Inputs.** Keep each native result shard beside its `.jsonl.identity.json` file. The filename patterns above exclude `.attempts.jsonl` logs. The scorer checks coverage, consistency of recorded outcomes, policy metadata, evaluator version, protocol digests and execution budgets. A missing shard, partial identity set or disagreement stops scoring.
- **Identity.** The report marks native inputs as `checkpoint_digest_present` or `server_metadata_only` according to the supplied model metadata. Historical unsharded exports without sidecars, including the example, report `tag_only`. Their checkpoint identity and run settings cannot be independently confirmed from these files.

The [protocol files](failpoint_x/protocol/) contain the rosters and frozen digests. The CLI computes point estimates only. Paired-family bootstrap intervals require a separate analysis.

## License and citation

The original code in this repository is released under the [MIT License](LICENSE). See [third-party notices](THIRD_PARTY_NOTICES.md) for the LIBERO-X code in the nominal client. External datasets, checkpoints and dependencies retain their respective terms.

To cite the [FailPoint-X paper](https://arxiv.org/abs/2611.33769), use the BibTeX entry in [CITATION.bib](CITATION.bib).
