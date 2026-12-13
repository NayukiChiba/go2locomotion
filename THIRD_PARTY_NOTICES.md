# 第三方来源与许可

| 项目 | 版本与许可 | 使用范围 |
| --- | --- | --- |
| [Unitree Robotics](https://github.com/unitreerobotics/unitree_rl_mjlab/tree/f954f6e28d214153a340e43e475853cbcc16df88) | f954f6e，Apache-2.0 | Go2 模型、任务配置与基线奖励 |
| [mjlab](https://github.com/mujocolab/mjlab/tree/v1.6.0) | 1.6.0，Apache-2.0 | 环境、物理随机化、评估接口 |
| [MuJoCo](https://github.com/google-deepmind/mujoco) 与 [MuJoCo Warp](https://github.com/google-deepmind/mujoco_warp) | 3.11.0，Apache-2.0 | 仿真和原生回放 |
| [Warp](https://github.com/NVIDIA/warp) | 1.19.0，Apache-2.0 | 并行接触求解 |
| [RSL-RL](https://github.com/leggedrobotics/rsl_rl) | 5.4.2，BSD-3-Clause | PPO 与策略标准化 |
| [PyTorch](https://github.com/pytorch/pytorch) | 2.9.1，BSD 风格 | 训练、推理与 TorchScript |
| [SwanLab](https://github.com/SwanHubX/SwanLab) | 0.10.7，Apache-2.0 | 离线训练日志 |
| [WHU-Thesis](https://github.com/NayukiChiba/whu-thesis/tree/4f116f00128ea19243052d9329696927a7723277) | LPPL 1.3c | 报告排版，模板随 [go2locomotion-reports](go2locomotion-reports/) 分发，见 [许可证](go2locomotion-reports/LICENSE) |

WHU-Thesis 源自 [whutug/whu-thesis](https://github.com/whutug/whu-thesis)，保留原文件内容，原说明改名为 README.upstream.md。GitHub Release 的复核数据包包含上述 Unitree 版本中未经修改的 Go2 XML 和网格，随附的 Apache-2.0 许可证安装到 `.cache/unitree_go2/LICENSE`。原始权重由本项目在 Go2 仿真中训练。漂移、奖励增量、辨识、评估与复核工具由项目实现。文献见最终报告，AI 辅助范围见报告末页。
