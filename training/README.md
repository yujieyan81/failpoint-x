# Post-training and policy serving

Start in the benchmark root. The offline scoring example in the [benchmark guide](../README.md) needs only Python. The commands below require a CUDA-capable OpenPI environment and separately supplied training data and checkpoints.

## Install the actor and critic environment

```bash
export FPX_REVIEW="$PWD"
git clone https://github.com/Physical-Intelligence/openpi.git
cd openpi
git checkout 215abfb217dbac7d5f1273282331b9b1866c0479
git submodule update --init --recursive
git apply "$FPX_REVIEW/training/openpi_fpx.diff"
GIT_LFS_SKIP_SMUDGE=1 uv sync --frozen --python 3.11
```

The upstream `uv.lock` at this commit matches the archived training lock (SHA-256 `793488b5a55bb87200db90a61fd0af51922b686d94e1da4f4c587ab119b37d74`). It pins JAX 0.5.3 with CUDA 12, Flax 0.10.2, PyTorch 2.7.1 and LeRobot revision `0cf864870cf29f4738d3ade893e6fd13fbd7cdb5`.

## Prepare training inputs

Set these variables to local absolute paths. Run subsequent commands from the patched OpenPI checkout.

| Variable | Contents |
|---|---|
| `FPX_BASE_CKPT` | Base checkpoint directory with `params/` and `assets/`. |
| `HF_LEROBOT_HOME` | Dataset root with `local/fpx_takeover_success_v1/<family shard>`, `local/fpx_failure_prefix_v1` and `local/fpx_unsuccessful_v1` as required by the selected arm. The demonstration dataset is `meituan/LIBERO-X`. |
| `FPX_WEIGHTS_DIR` | Directory of critic outputs, including per-frame `.npy` weights for weighted actor training. |
| `FPX_FEATURES` | Output directory from `training/critic/fpx_features.py` for the local dataset namespace. IDQL-R2 uses it to verify online/offline features before serving. |

[Development exclusions](development_exclusions.csv) lists all 80 accepted takeover attempts from the eight reserved source rollouts. Within each completed configuration, order the five selected training sources by seed. Reserve the fifth for family 0 at L1–L5 and family 9 at L1–L3. When preparing accepted trajectories, failure prefixes and unsuccessful attempts from raw collection records, exclude the entire source using `(batch, rollout_id)`. The prepared training export already contains 232 source rollouts and 2,320 accepted episodes. Its `meta/fpx_episodes.jsonl` sidecars can be joined on the same two fields to check for any overlap with this CSV.

## Train and serve

The six trained actor configurations are `pi05_fpx_takeover_bc`, `pi05_fpx_demo_continue`, `pi05_fpx_mix_bc`, `pi05_fpx_iql_r0`, `pi05_fpx_iql_r2` and `pi05_fpx_awac`. A Takeover-BC run with the recorded schedule uses:

```bash
export FPX_U=12134 FPX_BATCH=64
uv run --frozen python scripts/train.py pi05_fpx_takeover_bc \
  --exp-name=formal_s42 --seed=42 --save-interval=2000
export FPX_BC_CKPT="$PWD/checkpoints/pi05_fpx_takeover_bc/formal_s42/12133"
```

| Evaluation arm | Server | Actor and sampling |
|---|---|---|
| Base-restart | `fpx_policy_server.py` | `pi05_liberox`, base checkpoint, `single` |
| Six trained actor arms | `fpx_policy_server.py` | Corresponding actor config and final checkpoint, `single` |
| First-of-32 | `fpx_policy_server_r4.py` | Final Takeover-BC actor, return candidate 0 of 32 |
| IDQL-R2 | `fpx_policy_server_r4.py` | Same final Takeover-BC actor, select the best of 32 using the trained IQL-R2 critic |

Start one server at a time on the evaluation port. For First-of-32 and IDQL-R2, set `FPX_BC_CKPT` to the same final Takeover-BC checkpoint. For IDQL-R2 also supply the R2 critic checkpoint, verification features and corresponding local LeRobot verification shard.

```bash
# Base-restart
uv run --frozen python "$FPX_REVIEW/eval/fpx_policy_server.py" \
  --config pi05_liberox --ckpt "$FPX_BASE_CKPT" --mode single --port 8000

# First-of-32
uv run --frozen python "$FPX_REVIEW/eval/fpx_policy_server_r4.py" \
  --config pi05_fpx_takeover_bc --ckpt "$FPX_BC_CKPT" --mode first --n 32 --port 8000

# IDQL-R2
uv run --frozen python "$FPX_REVIEW/eval/fpx_policy_server_r4.py" \
  --config pi05_fpx_takeover_bc --ckpt "$FPX_BC_CKPT" --mode rerank --n 32 --port 8000 \
  --critic "$FPX_WEIGHTS_DIR/critic_iql_r2.pt" --critic-code "$FPX_REVIEW/training/critic" \
  --verify-features "$FPX_FEATURES" --verify-repo local/fpx_takeover_success_v1/formal_r000_v1
```

The critic tools in `training/critic/` provide `--help`. Use `fpx_features.py` to extract frozen features, `fpx_critic.py` to fit the IQL critic and export per-frame weights, `fpx_action_cache.py` to cache policy proposals and `fpx_qcritic.py` to train the action-conditioned critics.

## 中文使用说明

在 benchmark 根目录执行上方的安装命令，进入指定版本的 OpenPI，应用补丁并按上游锁文件安装 Python 3.11 环境。完整训练与策略服务需要单独准备数据、checkpoint 和 GPU。将上表四个环境变量设为实际绝对路径。仅需复算随包示例时，可直接按[中文评测指南](../README_zh.md)操作。

[开发集排除清单](development_exclusions.csv)逐条列出 8 个原始 rollout 和 80 次成功接管。族 0 的 L1 至 L5、族 9 的 L1 至 L3 各自将 5 个选定来源按 seed 排序，第 5 个留作开发。自行导出时，用 `batch` 和 `rollout_id` 联合匹配，从成功接管、失败前缀和未成功接管三类输入中排除同一来源的全部记录。正式训练导出已保留 232 个来源和 2,320 条成功轨迹，可用各分片的 `meta/fpx_episodes.jsonl` 核对交集为空。

上方训练命令给出了 Takeover-BC 的步数、批量、随机种子和最终 checkpoint 目录。单采样模型使用对应的训练配置与 checkpoint。First-of-32 和 IDQL-R2 均使用同一个 Takeover-BC 最终 checkpoint 和修订版 `fpx_policy_server_r4.py`。前者执行 32 个候选中的第一个，后者额外加载 IQL-R2 的 critic 和特征验证数据，执行评分最高的候选。各组启动命令使用同一个端口，每次启动一组，再从评测环境连接该服务。
