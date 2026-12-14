# M1 进展说明

2026 年 12 月 3 日 · 赛道 A · Unitree Go2 平地速度跟踪

使用 Unitree Go2、MuJoCo/mjlab 和 PPO 复现平地速度跟踪。后续以同一基线比较固定陀螺仪零偏和时变零偏。本阶段验证仿真、训练、模型加载与恢复。 [项目路线图](./index.md)

## 环境与版本

Colab Tesla T4，Python 3.13.16，PyTorch 2.9.1+cu128，CUDA 12.8，mjlab 1.6.0，MuJoCo 与 MuJoCo-Warp 3.11.0，Warp 1.19.0，RSL-RL 5.4.2。冷启动测量使用项目提交 `c4b8bfd`，接入 SwanLab 0.10.6 后使用 `40c3b95` 复测。Unitree 基线提交 `f954f6e28d214153a340e43e475853cbcc16df88`，许可证 Apache-2.0。 [Unitree 基线](https://github.com/unitreerobotics/unitree_rl_mjlab/tree/f954f6e28d214153a340e43e475853cbcc16df88) · [上游许可证](https://raw.githubusercontent.com/unitreerobotics/unitree_rl_mjlab/f954f6e28d214153a340e43e475853cbcc16df88/LICENSE)

## 实测结果

| 验收项 | 结果 |
| --- | --- |
| Go2 无界面仿真 | `Unitree-GO2-Flat` 在 `cuda:0` 上重置 2 个环境并执行 5 步。Actor 观测为 `[2, 47]`，Critic 为 `[2, 74]`，动作为 `[2, 12]`。 |
| PPO 短训 | 种子 42，64 环境，每环境每次更新 24 步。完成 10 次更新，共 15,360 步，生成 `model_9.pt`。 |
| 检查点推理与恢复 | Actor 从 `model_9.pt` 加载并输出 5 步有限动作。新进程继续 3 次更新，累计步数增至 19,968，Adam 更新数从 200 增至 260，生成 `model_12.pt`。仿真环境重新创建。 |
| 训练稳定性 | 两段原始 TensorBoard 日志可读，所有标量均有限。短训最后一次记录的平均奖励为 −4.27，平均回合长度为 74.26 步，PPO surrogate loss 为 −0.0245。这些数值用于确认日志和更新链路。 |
| T4 开销 | 冷缓存初始化 72.25 秒，Warp 报告的 47 个模块编译时间合计 69.24 秒。短训训练循环 10.85 秒，末 5 次更新吞吐中位数为 2,216 环境步/秒，`nvidia-smi` 每 200 毫秒采样峰值为 255 MiB。 |
| SwanLab | 复测确认两段训练都保留原始 TensorBoard，并将实际奖励、回合长度、策略损失和吞吐同步到 [SwanLab 项目](https://swanlab.cn/@NayukiChiba/WHU-Embodied-Intelligence)。 |

## 产物与待验收项

本地归档 `m1-go2-c4b8bfd.tar.gz` 和 `m1-go2-40c3b95-swanlab.tar.gz` 含检查点、参数快照、原始日志、依赖清单、仿真与推理报告，以及 `acceptance.json`。本轮在同一个 Colab 运行时通过独立进程恢复。当时尚未完成 Google Drive 授权。后续批次已使用 Drive 归档，但现有记录未证实曾在新运行时从 Drive 恢复这份 M1 检查点。 [复现命令](../../deployment/colab/robot-training.md#go2-ppo-smoke) · [M1 验收 Issue](https://github.com/NayukiChiba/go2locomotion/issues/4)

M2 在同一基线版本上先核对观测、动作及奖励，再通过更长试跑选择并行环境数和训练预算。 [M2 阶段计划](./m2-baseline.md)
