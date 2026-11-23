# Post-training

Apply the actor patch to OpenPI revision `215abfb217dbac7d5f1273282331b9b1866c0479`:

```bash
export FPX_REVIEW="$PWD"  # run this in the benchmark root
git clone https://github.com/Physical-Intelligence/openpi.git
cd openpi
git checkout 215abfb217dbac7d5f1273282331b9b1866c0479
git submodule update --init --recursive
git apply "$FPX_REVIEW/training/openpi_fpx.diff"
GIT_LFS_SKIP_SMUDGE=1 uv sync
```

Set `FPX_BASE_CKPT` to the local base checkpoint with its `params/` and `assets/` directories. Set `HF_LEROBOT_HOME` to the local LeRobot dataset root and `FPX_WEIGHTS_DIR` to the critic weights. The anonymous configs use the local dataset namespace `local/`. Under that directory place `fpx_takeover_success_v1/<family shard>`, `fpx_failure_prefix_v1` and `fpx_unsuccessful_v1` as required by the selected arm. The demonstration dataset uses `meituan/LIBERO-X`. Use the experiment's development split exclusions and dataset revisions when preparing training inputs.

The actor configs include `pi05_fpx_takeover_bc`, `pi05_fpx_demo_continue`, `pi05_fpx_mix_bc`, `pi05_fpx_iql_r0`, `pi05_fpx_iql_r2` and `pi05_fpx_awac`. The learning-rate schedule uses `FPX_U` (12,134 updates) and `FPX_BATCH` (64). The release omits model weights and training data.

| File | Purpose |
|---|---|
| `critic/fpx_features.py` | Extract frozen features from local datasets. |
| `critic/fpx_critic.py` | Fit the IQL critic and export per-frame weights. |
| `critic/fpx_action_cache.py` | Build frozen-policy action chunks for the Q critic. |
| `critic/fpx_qcritic.py` | Train action-conditioned critics and export weights. |
| `../eval/fpx_policy_server.py` and `fpx_policy_server_r4.py` | Serve a checkpoint for evaluation, including candidate-action comparisons. |

Use each program's `--help` in its native training environment. To serve a base policy from the patched OpenPI environment:

```bash
uv run python "$FPX_REVIEW/eval/fpx_policy_server.py" \
  --config pi05_liberox --ckpt "$FPX_BASE_CKPT" --mode single --port 8000
```

## 中文说明

从 benchmark 根目录执行上述安装命令，将补丁应用到指定的 OpenPI 版本。通过 `FPX_BASE_CKPT`、`HF_LEROBOT_HOME`、`FPX_WEIGHTS_DIR` 指向本机模型、数据和 critic 权重。匿名配置使用本地 `local/` 命名空间，数据与权重单独准备。上表从特征提取、critic 拟合到策略服务列出了各个入口。
