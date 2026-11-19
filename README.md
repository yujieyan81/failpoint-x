# FailPoint-X Benchmark

Score a policy on held-out failure recovery and nominal task starts. Try the complete archived Base-restart example offline, or connect a policy server to the original simulation clients.

[中文说明](README_zh.md) · [Project website](https://failpoint-x-benchmark.yujieyan81.chatgpt.site) · [GitHub](https://github.com/yujieyan81/failpoint-x) · [Hugging Face evaluation kit](https://huggingface.co/Adam-YAN/fpx-posttrain-code) · [Hugging Face recovery data](https://huggingface.co/datasets/Adam-YAN/fpx_takeover_success_v1) · [BibTeX](CITATION.bib)

## Try the benchmark

From the extracted benchmark folder, using Python 3.9+:

```bash
python3 -m failpoint_x score \
  --recovery examples/base_restart/rec.jsonl \
  --nominal examples/base_restart/norm.jsonl
python3 -m unittest discover -s tests
```

The example contains the fields needed for scoring from all 1,152 recovery rollouts and 500 nominal starts of the archived Base-restart run. Scoring needs only Python's standard library. Expected percentages rounded to one decimal are **22.2** for L1–L3 recovery, **7.6** for L4–L5 recovery, **43.9** for 1,200-step nominal success and **33.6** for nominal success within each task's 1.1T deadline.

## Evaluate your policy

The original evaluator and trajectory data on Hugging Face require an authorized account. The downloadable example works independently of those resources. For new simulation runs, use the original two environments described in the kit's `README.md` and `eval/RUN_EVAL.md`.

1. With authorized Hugging Face CLI access, obtain the client, reference setup and restore states. Use LIBERO-X revision `f528726`, MuJoCo 2.3.0 and robosuite 1.4.0 for the simulation client. Set `LIBERO_CONFIG_PATH` to your LIBERO configuration and configure EGL. Install the OpenPI client used by that environment.

   ```bash
   hf download Adam-YAN/fpx-posttrain-code \
     --revision 6a76c4952974112969a069471e17e149e6c664c9 \
     --include 'eval/*' README.md openpi_fpx.diff --local-dir hf-kit
   ```

2. Start your policy on the OpenPI WebSocket interface. The client sends two 224 × 224 RGB images, the 8-dimensional robot state, the language prompt and a deterministic `fpx_seed`. Return a finite `actions` array with at least ten 7-D environment actions per query. The first ten are executed. Expose stable identifying metadata so clients can check the model on resume. For the supplied Base-restart arm, apply the kit's patch and install its pinned OpenPI environment, obtain the [base checkpoint](https://huggingface.co/Adam-YAN/pi05-liberox-base), and in that **server** environment run:

   ```bash
   python "$FPX_EVAL_DIR/fpx_policy_server.py" --config pi05_liberox \
     --ckpt "$FPX_BASE_CKPT" --mode single --port 8000
   ```

   `FPX_EVAL_DIR` points to the downloaded `hf-kit/eval` folder. `FPX_BASE_CKPT` points to the local checkpoint containing `params/` and `assets/`. The original kit documents additional environment variables and reranking options.

3. From the benchmark folder, using the **simulation** environment's Python, launch both clients. Replace the LIBERO-X path. The default runs one shard and writes identity-bound, resumable records. Use a separate output directory per checkpoint.

   ```bash
   python -m failpoint_x run --harness hf-kit/eval --liberox /path/to/LIBERO-X \
     --output results/my_policy --tag my_policy --host 127.0.0.1 --port 8000
   python -m failpoint_x score \
     --recovery results/my_policy/rec.shard*.jsonl \
     --nominal results/my_policy/norm.shard*.jsonl
   ```

   Use `--dry-run` to inspect exact commands, `--track recovery` or `--track nominal` to run one track, or `--shard I --num-shards N` to run disjoint shards for `I=0,…,N−1`. Use the same partition count across workers and wait for all shards before scoring. Redirect the JSON report to a file to compare policy checkpoints.

## How scores are calculated

- Recovery uses the frozen 384-point test roster. Every (point, repeat) pair must appear once, with repeats 0, 1 and 2. At the 1,200-step deadline, average repeats per point, then points per family/level, covered levels per family and the families. L1–L3 and L4–L5 are reported separately. The two strata cover ten and nine families respectively. The JSON also contains the pooled success count across all levels.
- Nominal uses all 500 scheduled (level, task, episode) keys. The frozen validity mask selects 437 starts. Both nominal rates pool those starts and use the relevant deadline. Recorded faults count as failures. Incomplete and duplicate outputs, mixed tags, and modified validity masks fail validation.
- Scores are checkpoint point estimates. The scorer accepts native JSONL plus the field projection illustrated in `examples/base_restart/`; the included case carries real recorded outcomes. It does not run policy sampling during scoring or calculate paired-family bootstrap confidence intervals.
- `failpoint_x/protocol/` contains only the roster and deadline fields needed by the scorer, plus SHA-256 digests of the original evaluator inputs used by the launcher. The recorded MuJoCo states and learned weights are separate downloads.

## Cite

Use [CITATION.bib](CITATION.bib) for author order, manuscript title and year.
