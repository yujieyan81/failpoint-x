# FailPoint-X benchmark 使用说明

评测分两部分：策略能否从记录的失败状态恢复，以及能否从常规起点完成任务。

[English guide](README.md) · [匿名项目网站](https://anonymous.4open.science/w/failpoint-x-website-68EB/index.html) · [匿名 BibTeX](CITATION.bib)

## 复现 Base-restart 评分

从匿名代码页下载仓库，在这份说明所在目录运行以下命令。需要 Python 3.9 或更高版本，离线评分只依赖标准库。

```bash
python3 -m failpoint_x score \
  --recovery examples/base_restart/rec.jsonl \
  --nominal examples/base_restart/norm.jsonl
python3 -m unittest discover -s tests
```

示例包含 Base-restart 全部 1,152 次失败恢复回放和 500 次常规起点评测的真实评分记录。保留一位小数后，四项成功率如下。

| 评测项 | 成功率 |
|---|---:|
| L1–L3 失败恢复 | 22.2% |
| L4–L5 失败恢复 | 7.6% |
| 常规起点，1,200 步时限 | 43.9% |
| 常规起点，任务各自的 1.1T 时限 | 33.6% |

恢复评测先对每个失败点的三次重复取均值，再依次按任务族内同等级的点、各族覆盖的等级和任务族取均值。常规评测按冻结清单选出 437 个有效起点计算成功率。评分器会校验清单完整性、重复编号、重复记录、有效性标记和策略标签。

## 接入自己的策略

`eval/` 包含两类仿真客户端、物理检查、策略服务端和冻结清单。仿真客户端使用 LIBERO-X 版本 `f528726`、MuJoCo 2.3.0、robosuite 1.4.0 和 OpenPI 客户端，需设置 EGL 和 `LIBERO_CONFIG_PATH`。策略通过 OpenPI WebSocket 接收两张 224 × 224 RGB 图、八维机器人状态、任务指令和确定性种子。每次返回至少十个有限数值的七维动作，客户端执行前十步。

仿真环境使用 Python 3.10.16。安装 LIBERO-X 依赖时，可用 pip 的 `-c` 选项指定[已测试的版本约束](eval/constraints.txt)。

常规评测需要 LIBERO-X 的 BDDL 任务和 `libero/libero_x/LEVEL5/L5-*.jsonl` 指令文件。

```bash
python3 -m failpoint_x run --track nominal --liberox /path/to/LIBERO-X \
  --output results/my_policy --tag my_policy --host 127.0.0.1 --port 8000
```

加上 `--dry-run` 可以先预览命令。该评测使用代码包自带的常规起点清单。

## 从记录的失败状态测试恢复能力

匿名仓库提供恢复评测客户端和清单，运行所需的模拟器状态文件尚未通过审稿链接提供。如已取得文件，按 `eval/test_bundle/test_manifest.json` 中的路径将其放入 `eval/test_bundle/rollouts/`。完成上面的常规评测后，使用相同的策略检查点和服务设置运行恢复评测，再汇总两条轨道的成绩。

```bash
python3 -m failpoint_x run --track recovery --liberox /path/to/LIBERO-X \
  --output results/my_policy --tag my_policy --host 127.0.0.1 --port 8000
python3 -m failpoint_x score \
  --recovery results/my_policy/rec.shard*.jsonl \
  --nominal results/my_policy/norm.shard*.jsonl
```

请将生成的 `.identity.json` 文件和对应的结果分片保存在一起，以便评分器核对策略身份。

使用 `--shard I --num-shards N` 分片运行，每种策略使用独立的输出目录。

## 后训练代码

[后训练说明](training/README.md) 给出了 OpenPI 策略训练补丁、特征提取与 critic 训练脚本，以及策略服务入口。[冻结评分协议](failpoint_x/protocol/) · [真实评分记录](examples/base_restart/) · [自检测试](tests/)。
