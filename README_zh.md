# FailPoint-X Benchmark 中文使用说明

FailPoint-X 评测视觉语言动作策略从记录的失败状态恢复的能力，以及从常规起点完成任务的成功率。

[English guide](README.md) · [项目网站](https://failpoint-x-benchmark.yujieyan81.chatgpt.site) · [arXiv 论文](https://arxiv.org/abs/2611.33769) · [BibTeX](CITATION.bib) · [MIT 许可](LICENSE)

| 目标 | 运行条件 |
| --- | --- |
| 复算 Base-restart 归档分数 | Python 3.9 或更高版本及本仓库 |
| 用自己的策略跑常规评测 | 内置客户端、LIBERO-X、支持 EGL 的 Linux 环境及兼容 OpenPI 的策略服务 |
| 跑失败恢复评测 | 上述环境及经授权获取的仿真状态文件 |

## 离线复算示例

```bash
git clone https://github.com/yujieyan81/failpoint-x.git
cd failpoint-x
python3 -m failpoint_x score \
  --recovery examples/base_restart/rec.jsonl \
  --nominal examples/base_restart/norm.jsonl
```

评分只依赖 Python 标准库。也可以用 `python3 -m pip install .` 安装命令行工具，随后在任意目录用 `failpoint-x` 代替 `python3 -m failpoint_x`。

| Base-restart 指标 | 预期结果 |
| --- | ---: |
| L1–L3 恢复成功率 | 22.2% |
| L4–L5 恢复成功率 | 7.6% |
| 常规起点，1,200 步内 | 43.9%（192/437） |
| 常规起点，各任务的 1.1T 时限内 | 33.6%（147/437） |

示例包含 1,152 次恢复和 500 个常规起点的归档评分字段。程序输出 JSON 格式的单检查点评分。执行 `python3 -m unittest discover -s tests -v` 可离线检查评分器和启动器。

## 评测自己的策略

### 配置仿真客户端

在支持 EGL 的 Linux 主机上进入项目根目录，为仿真客户端创建独立的 Python 3.10 环境。启动器从指定的 LIBERO-X 目录加载仿真代码和配套的 OpenPI 客户端。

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

首次配置 LIBERO 数据集目录时，输入 `N` 可使用默认路径。仿真环境使用 MuJoCo 2.3.0 和 robosuite 1.4.0。启动策略服务前，可先检查客户端、任务文件和全部五组 L5 提示。

```bash
python -m failpoint_x run --track nominal --liberox LIBERO-X \
  --output results/my_policy --tag my_policy --check
```

`--check` 只执行文件校验，`--dry-run` 只打印将要调用的命令。

### 连接策略服务并运行常规评测

在独立环境中启动策略服务。默认连接地址为 `127.0.0.1:8000`。建立连接时，服务端应返回稳定的模型身份元数据，建议用 `ckpt_digest` 或 `params_digest` 提供检查点内容摘要。每次请求包含两张 224 × 224 的 RGB 图像（`observation/image` 和 `observation/wrist_image`）、八维 `observation/state`、语言指令 `prompt` 和确定性的 `fpx_seed`。服务端返回的 `actions` 数组至少要有十条数值有限的七维环境动作，客户端执行前十条。

```bash
python -m failpoint_x run --track nominal --liberox LIBERO-X \
  --output results/my_policy --tag my_policy --host 127.0.0.1 --port 8000
python -m failpoint_x score --nominal results/my_policy/norm.shard*[0-9].jsonl
```

每个检查点使用独立输出目录。并行执行时，给每个工作进程添加 `--shard I --num-shards N`，所有进程使用相同的 N，分片编号从 0 到 N−1。中断后用相同命令续跑，收齐所有分片后统一评分。

### 用原版评测包运行恢复和常规评测

[原版评测包](https://huggingface.co/Adam-YAN/fpx-posttrain-code)需要授权的 Hugging Face 账号。恢复所需的仿真状态文件位于 `eval/test_bundle/rollouts/`。用已登录的 Hugging Face CLI 下载固定版本，按原包说明补齐 PyTorch 和 imageio 等依赖，并在新输出目录中使用同一版本的客户端运行两类评测。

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

单独评测恢复能力时，使用 `--track recovery` 和 `score --recovery`。如使用内置恢复客户端，请按[冻结清单](failpoint_x/eval/test_bundle/test_manifest.json)中的相对路径将状态文件放入源码目录下的 `failpoint_x/eval/test_bundle/rollouts/`。联合评分需要两类评测使用相同版本的客户端。

要启动 Base-restart 策略，请按原包的 `README.md` 和 `eval/RUN_EVAL.md` 在独立环境中安装带补丁的 OpenPI。将 `FPX_EVAL_DIR` 设为 `hf-kit/eval` 的绝对路径，将 `FPX_BASE_CKPT` 设为含 `params/` 和 `assets/` 的[基础检查点](https://huggingface.co/Adam-YAN/pi05-liberox-base)目录。

```bash
python "$FPX_EVAL_DIR/fpx_policy_server.py" --config pi05_liberox \
  --ckpt "$FPX_BASE_CKPT" --mode single --port 8000
```

[后训练代码及策略服务说明](https://github.com/yujieyan81/failpoint-x/tree/399e952d21aecf3a15416c8d188ec9dd1fc11b64/training) · [恢复训练数据](https://huggingface.co/datasets/Adam-YAN/fpx_takeover_success_v1)

## 评分协议

- **恢复评测**覆盖 384 个测试点，每个点重复三次，编号为 0、1、2。仿真最多运行 1,800 步，主指标按 1,200 步内是否成功判定。依次对同一点的重复、同一任务族同一等级的测试点、同一任务族覆盖的等级和各任务族取平均。L1–L3 和 L4–L5 分别覆盖十个和九个任务族。报告还给出所有等级合计的成功次数。
- **常规评测**需要全部 500 个预定的（等级、任务、回合）组合。冻结的有效性掩码选出 437 个起点，两项成功率分别按对应时限在这 437 个起点上汇总。已记录的故障计作失败。
- **输入文件**需要保留原生结果分片旁的 `.jsonl.identity.json` 身份文件。示例命令中的文件名模式会排除 `.attempts.jsonl` 尝试日志。评分器核对覆盖范围、结果字段、策略身份、评测器版本、协议摘要和运行步数。缺少分片、身份文件不全或字段冲突时会停止评分。
- **身份核验**由 JSON 中的 `identity_check` 表明。有检查点摘要时显示 `checkpoint_digest_present`，只有服务端元数据时显示 `server_metadata_only`。本仓库示例和未附身份文件的历史合并导出显示 `tag_only`，只能按策略标签核对，无法从这些文件独立确认检查点和运行配置。

[协议文件](failpoint_x/protocol/)包含任务清单和固定摘要。命令行工具只计算点估计，配对任务族 bootstrap 区间需要另行分析。

## 许可与引用

本仓库的原创代码采用 [MIT 许可](LICENSE)。常规评测客户端中来自 LIBERO-X 的代码见[第三方许可声明](THIRD_PARTY_NOTICES.md)。外部数据集、检查点和依赖遵循各自的许可条款。

引用 [FailPoint-X 论文](https://arxiv.org/abs/2611.33769)时，请使用 [CITATION.bib](CITATION.bib) 中的 BibTeX 条目。
