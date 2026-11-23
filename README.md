# FailPoint-X benchmark

Evaluate a vision–language–action policy on two tracks: recovery from a recorded failure and task success from a nominal start.

[Anonymous project website](https://anonymous.4open.science/w/failpoint-x-website-68EB/index.html) · [BibTeX](CITATION.bib)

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

The simulator used Python 3.10.16. Apply [the tested dependency constraints](eval/constraints.txt) with pip’s `-c` option when preparing the LIBERO-X environment.

Nominal evaluation requires the LIBERO-X BDDL tasks and `libero/libero_x/LEVEL5/L5-*.jsonl` prompt files.

```bash
python3 -m failpoint_x run --track nominal --liberox /path/to/LIBERO-X \
  --output results/my_policy --tag my_policy --host 127.0.0.1 --port 8000
```

Score the resulting nominal shards independently:

```bash
python3 -m failpoint_x score --nominal results/my_policy/norm.shard*.jsonl
```

Add `--dry-run` to preview the command before starting the simulator. This track uses the nominal start schedule included in the code package.

## Evaluate recovery from recorded failures

The anonymous release provides the recovery evaluator and its manifest. The recorded simulator states required to run this track are unavailable through the review link. If you have those files, place them at the paths in `eval/test_bundle/test_manifest.json` under `eval/test_bundle/rollouts/`. After running the nominal track above, use the same policy checkpoint and server settings to evaluate recovery and score both tracks.

```bash
python3 -m failpoint_x run --track recovery --liberox /path/to/LIBERO-X \
  --output results/my_policy --tag my_policy --host 127.0.0.1 --port 8000
python3 -m failpoint_x score \
  --recovery results/my_policy/rec.shard*.jsonl \
  --nominal results/my_policy/norm.shard*.jsonl
```

Keep every generated `.identity.json` beside its result shard. The scorer rejects incomplete sets of sidecars. Historical exports without any sidecars, including the bundled example, are scored by policy tag only.

Use `--shard I --num-shards N` to distribute evaluations. Use a separate output directory per policy.

## Post-training

[Training instructions](training/README.md) cover the OpenPI actor patch, critic and feature-extraction scripts, and policy-server entry points. [Frozen scoring protocol](failpoint_x/protocol/) · [Recorded outcomes](examples/base_restart/) · [Validation tests](tests/).
