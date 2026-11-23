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

在仓库根目录预览启动命令：

```bash
python3 -m failpoint_x run --liberox /path/to/LIBERO-X \
  --output results/my_policy --tag my_policy --port 8000 --dry-run
```

只运行常规评测时，将 `--dry-run` 换为 `--track nominal`。运行失败恢复还需要将记录的模拟器状态放入 `eval/test_bundle/rollouts/`，文件名见 `eval/test_bundle/test_manifest.json`。本匿名仓库附带协议、评分记录和离线示例。模拟器状态、LeRobot 训练轨迹及模型权重单独分发，当前审稿链接没有提供这些数据和权重。

用 `--shard I --num-shards N` 分片运行，每个检查点使用独立的输出目录。全部分片完成后，将 `rec.shard*.jsonl` 和 `norm.shard*.jsonl` 传给上面的评分器。

## 后训练代码

[后训练说明](training/README.md) 给出了 OpenPI 策略训练补丁、特征提取与 critic 训练脚本，以及策略服务入口。[冻结评分协议](failpoint_x/protocol/) · [真实评分记录](examples/base_restart/) · [自检测试](tests/)。
