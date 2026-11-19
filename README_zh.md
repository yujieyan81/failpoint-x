# FailPoint-X Benchmark 中文使用说明

用同一套协议测试策略从失败状态恢复的能力，以及从常规起点完成任务的能力。可直接用归档的 Base-restart 完整记录试算，也可以连接自己的策略服务进行仿真。

[English guide](README.md) · [项目网站](https://failpoint-x-benchmark.yujieyan81.chatgpt.site) · [GitHub](https://github.com/yujieyan81/failpoint-x) · [Hugging Face 评测包](https://huggingface.co/Adam-YAN/fpx-posttrain-code) · [Hugging Face 恢复数据](https://huggingface.co/datasets/Adam-YAN/fpx_takeover_success_v1) · [BibTeX 引用](CITATION.bib)

## 先跑一次评分

进入解压后的 benchmark 目录，用 Python 3.9 或更高版本执行：

```bash
python3 -m failpoint_x score \
  --recovery examples/base_restart/rec.jsonl \
  --nominal examples/base_restart/norm.jsonl
python3 -m unittest discover -s tests
```

示例保留真实 Base-restart 策略全部 1,152 次恢复和 500 个常规起点的评分字段。评分只需要 Python 标准库，可以离线运行。预期结果按百分比保留一位小数为 L1–L3 恢复 **22.2**、L4–L5 恢复 **7.6**、1,200 步常规成功率 **43.9**、各任务 1.1T 时限内常规成功率 **33.6**。

## 测试自己的策略

Hugging Face 上的原版评测器与恢复状态需要授权账号访问。离线示例已包含在压缩包中。仿真复用原包 `README.md` 和 `eval/RUN_EVAL.md` 指定的两套环境。

1. 用已授权的 HF CLI 获取固定版本的客户端、部署说明和恢复状态。仿真环境使用 LIBERO-X 版本 `f528726`、MuJoCo 2.3.0 和 robosuite 1.4.0。安装该环境使用的 OpenPI 客户端，设置 EGL 和指向本机 LIBERO 配置的 `LIBERO_CONFIG_PATH`。

   ```bash
   hf download Adam-YAN/fpx-posttrain-code \
     --revision 6a76c4952974112969a069471e17e149e6c664c9 \
     --include 'eval/*' README.md openpi_fpx.diff --local-dir hf-kit
   ```

2. 启动兼容 OpenPI WebSocket 协议的策略服务。客户端输入为两张 224 × 224 RGB 图像、8 维机器人状态、语言指令和确定性的 `fpx_seed`。服务端为每次查询返回至少 10 条连续的 7 维环境动作，数值必须有限，客户端执行前 10 条。服务端应提供稳定的模型身份元数据，供中断重跑时核对。复测 Base-restart 时，按原包说明安装带指定补丁的 OpenPI 环境，下载[基础检查点](https://huggingface.co/Adam-YAN/pi05-liberox-base)，在**服务端**环境运行：

   ```bash
   python "$FPX_EVAL_DIR/fpx_policy_server.py" --config pi05_liberox \
     --ckpt "$FPX_BASE_CKPT" --mode single --port 8000
   ```

   `FPX_EVAL_DIR` 是所下载 `hf-kit/eval` 目录的路径。`FPX_BASE_CKPT` 指向含 `params/` 和 `assets/` 的本地检查点目录。其他环境变量以及候选动作重排序选项见原包说明。

3. 回到 benchmark 目录，使用**仿真客户端**环境的 Python 运行下面两条命令。将 LIBERO-X 路径替换为本机路径，每个检查点使用独立的输出目录。默认依次运行两类评测，可根据原客户端保存的身份校验文件恢复中断的作业。

   ```bash
   python -m failpoint_x run --harness hf-kit/eval --liberox /path/to/LIBERO-X \
     --output results/my_policy --tag my_policy --host 127.0.0.1 --port 8000
   python -m failpoint_x score \
     --recovery results/my_policy/rec.shard*.jsonl \
     --nominal results/my_policy/norm.shard*.jsonl
   ```

   加 `--dry-run` 可检查实际调用命令。用 `--track recovery` 或 `--track nominal` 可只运行其中一类；用 `--shard I --num-shards N` 可启动独立分片，依次取 `I=0,…,N−1`。所有工作进程使用相同的分片数，收齐所有分片后统一评分。标准输出是可保存、可比较的 JSON 报告。

## 如何理解结果

- 恢复评测按冻结清单覆盖 384 个测试点，每个点的三次重复编号是 0、1、2。按 1,200 步时限判定成功，依次对同一点的重复、同一任务族与等级内的测试点、同一任务族覆盖的等级、以及各任务族取均值。L1–L3 和 L4–L5 分开计算，分别覆盖 10 个和 9 个任务族。JSON 中也列出跨等级汇总的成功次数。
- 常规评测必须提交 500 个预定的（等级、任务、回合）组合。冻结的有效性掩码选出 437 个起点；在这些起点上分别计算 1,200 步和 1.1T 时限内的成功率。已记录的故障计作失败。程序会检查重复行、缺行、混用策略标签和修改起点有效性的情况。
- 此工具报告单个检查点的点估计；支持原版客户端的 JSONL 以及示例目录展示的精简字段格式。离线评分不触发新策略推理，也不计算论文对比中使用的配对 bootstrap 区间。
- `failpoint_x/protocol/` 提供评分所需的测试点、任务、时限及原版运行入口的 SHA-256 摘要。真实恢复状态与模型权重通过上述仓库另行获取。

## 引用

可直接导入 [CITATION.bib](CITATION.bib)，其中包含作者顺序、稿件题名和年份。
