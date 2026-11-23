# FailPoint-X benchmark

Evaluate a vision–language–action policy on two tracks: recovery from a recorded failure and task success from a nominal start.

[中文使用说明](README_zh.md) · [Anonymous project website](https://anonymous.4open.science/w/failpoint-x-website-68EB/index.html) · [BibTeX](CITATION.bib)

## Reproduce the Base-restart scores

Download the repository from its anonymous review page and open a terminal in the directory containing this README. The following commands need Python 3.9 or later and only the standard library.

```bash
python3 -m failpoint_x score \
  --recovery examples/base_restart/rec.jsonl \
  --nominal examples/base_restart/norm.jsonl
python3 -m unittest discover -s tests
```

The example contains the recorded scoring fields for all 1,152 recovery rollouts and 500 nominal trials. The four published percentages, rounded to one decimal, are:

| Track | Success |
|---|---:|
| Recovery, L1–L3 | 22.2% |
| Recovery, L4–L5 | 7.6% |
| Nominal start, 1,200 steps | 43.9% |
| Nominal start, task-specific 1.1T deadline | 33.6% |

Recovery averages three repeats per point, points within a family and level, covered levels within a family, then families. Nominal scores pool the 437 valid starts from the frozen schedule. The scorer checks roster coverage, repeat IDs, duplicates, validity flags and policy tags before calculating scores.

## Test a policy

`eval/` contains the recovery and nominal simulation clients, physics checks, checkpoint servers and frozen manifests. In a LIBERO-X environment with revision `f528726`, MuJoCo 2.3.0, robosuite 1.4.0 and the OpenPI client installed, configure EGL and `LIBERO_CONFIG_PATH`. Serve your policy on the OpenPI WebSocket interface. Each request contains two 224 × 224 RGB images, an eight-dimensional robot state, the instruction and a deterministic seed. Return at least ten finite seven-dimensional actions. The client executes the first ten.

Preview the commands from the root of this repository:

```bash
python3 -m failpoint_x run --liberox /path/to/LIBERO-X \
  --output results/my_policy --tag my_policy --port 8000 --dry-run
```

For nominal evaluation, replace `--dry-run` with `--track nominal`. Recovery also requires the recorded simulator states in the paths named by `eval/test_bundle/test_manifest.json`. Place those states under `eval/test_bundle/rollouts/` before running both tracks. The code repository includes the protocol and score records. Simulator-state bundles, LeRobot trajectories and model weights are distributed separately; this review link does not provide those assets. The offline example above works as downloaded.

Use `--shard I --num-shards N` for distributed runs with a separate output directory per checkpoint. After all shards finish, pass the corresponding `rec.shard*.jsonl` and `norm.shard*.jsonl` to the scorer.

## Post-training

[Training instructions](training/README.md) cover the OpenPI actor patch, critic and feature-extraction scripts, and policy-server entry points. [Frozen scoring protocol](failpoint_x/protocol/) · [Recorded outcomes](examples/base_restart/) · [Validation tests](tests/).
