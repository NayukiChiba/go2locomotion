# Go2 速度跟踪与足端摩擦辨识

给机器人下达平均 0.620 m/s 的前进指令，早期基线能完成整个回合，实际平均前进速度却只有 0.103 m/s。本项目研究怎样缩小这一差距，以及加快前进后，转向和侧推恢复是否仍然可靠。

![入选策略在侧推后 0.3 秒的原生 MuJoCo 回放](../../outputs/figures/go2study-m3-20261213-01/viewer/mujoco_push_02.png)

*主实验训练种子 42，测试种子 86000，叠加陀螺仪漂移。第 5 秒受到侧推，画面对应第 5.3 秒。*

## 主要发现

- 同一测试协议下，组合策略的水平速度 RMSE 从 0.548 降至 0.154 m/s，三个训练种子均有改善。偏航角速度 RMSE 从 0.120 升至 0.231 rad/s，转向仍是短板。
- 单独加速度奖励能把水平误差进一步压到 0.131 m/s，但侧推后有 7 次恢复超时。组合策略在两种噪声下的 60 次侧推均按时恢复。最终导出组合策略的种子 42。
- 一秒本体感知历史可以提高离线摩擦估计精度。固定摩擦闭环测试中，估计器未通过预定控制条件，最终策略保留 47 维输入。

## 从哪里开始

| 目的 | 直接前往 | 读完能做什么 |
| --- | --- | --- |
| 第一次运行 | [安装与复现](./reproduction.md) | 在本地下载 218 个文件并复算指标，或安装 GPU 依赖 |
| 看懂一条命令 | [命令速查](./commands.md) · [批量实验](./batch-commands.md) | 查选项、默认值、权重选择、输出路径和重复运行行为 |
| 调整奖励或观测 | [控制任务与 PPO](./control.md) · [策略接口](./policy.md) | 查 15 项奖励、零偏递推、动作顺序和归一化 |
| 修改实现 | [代码结构与配置](./architecture.md) | 从命令追到用例、领域规则和仿真适配 |
| 理解对照组 | [基线与实验协议](./protocol.md) | 区分训练种子、开发与正式回合，核对预算及恢复判据 |
| 看定量结论 | [六组消融](./results.md) · [摩擦辨识](./adaptation.md) | 衡量水平速度、转向、恢复和在线估计的取舍 |
| 核查一个数字 | [文件索引与代码示例](./evidence.md) | 从轨迹算出 4.22 秒恢复耗时，核对原始截图 |
| 查方法来源 | [研究依据与软件版本](./references.md) | 区分上游提供的任务和项目自行实现的部分 |

## 一个最小的本地验证

在仓库根目录按顺序执行。以下示例适用于 macOS 或 Linux，Windows 激活命令见[安装说明](./reproduction.md#在-cpu-上核对实验结果)。

```bash
uv sync
source .venv/bin/activate
python main.py download
python main.py verify
python main.py play --scene push --at 5.3
```

最后一行打开本页截图对应的时刻。按空格继续。没有图形桌面时跳过最后一行，直接查看[平地、侧推和上坡的 12 张原始截图](./evidence.md#viewer)。

## 按实验问题阅读

1. **为什么能跑满回合却跟不上指令？** 从[早期基线](./protocol.md#history)的支撑比例和平均速度出发，对照[速度奖励的逐步计算](./control.md#progress)。
2. **哪项改动带来了速度收益？** 在[二因素比较](./results.md#interaction)中固定另一因素，再看[超时回合](./results.md#recovery)为何改变模型选择。
3. **能否靠估计摩擦进一步改善控制？** 对照[独立窗口验证](./adaptation.md#gate)和[固定摩擦闭环](./adaptation.md#friction)，了解策略改变后观测分布如何变化。

[源代码](https://github.com/NayukiChiba/go2locomotion) · [Colab](../deployment/colab.md) · [本地 NVIDIA GPU](../deployment/local-gpu.md)
