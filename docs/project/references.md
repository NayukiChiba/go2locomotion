# 研究依据与软件来源

本项目在 Unitree 的 Go2 平地任务上复现 PPO 训练，并自行实现奖励、零偏、消融协议和摩擦辨识。本页区分哪些来自上游仓库，哪些由本项目新增，并给出正式实验使用的版本。逐条论文引用与课程讲义来源见[参考论文](../course/requirements/references.md)。

## 上游任务与框架

正式实验固定在下列版本。安装方式见[环境部署](../deployment/go2study.md)，`pyproject.toml` 的 `[tool.go2locomotion.setup]` 保存训练依赖的精确版本。

| 来源 | 版本或提交 | 本项目使用范围 |
| --- | --- | --- |
| [Unitree RL mjlab](https://github.com/unitreerobotics/unitree_rl_mjlab/tree/f954f6e28d214153a340e43e475853cbcc16df88) | `f954f6e` | `Unitree-GO2-Flat` 任务、Go2 模型资产、基线奖励与训练配置 |
| [mjlab](https://github.com/mujocolab/mjlab/tree/v1.6.0) | 1.6.0 | 并行环境与任务注册 |
| [RSL-RL](https://github.com/leggedrobotics/rsl_rl/tree/v5.4.2) | 5.4.2 | PPO、Actor-Critic 网络与 rollout |
| [MuJoCo](https://github.com/google-deepmind/mujoco) | 3.11.0 | CPU 回放、姿态恢复与闭环验证 |
| [MuJoCo Warp](https://github.com/google-deepmind/mujoco_warp) | 3.11.0，Warp 1.19.0 | GPU 并行物理与训练仿真 |
| [PyTorch](https://pytorch.org/) | 2.9.1，CUDA 12.8 | 网络定义、推理与导出 |
| [SwanLab](https://github.com/SwanHubX/SwanLab) | 0.10.7 | 训练与评估记录 |

Go2 的 XML、网格和随附许可证在 `.cache/unitree_go2/`，下载命令会一并安装。上游代码按其仓库许可证使用，本项目自身代码采用 MIT 许可证。

## 本项目新增的部分

下表列出与上游任务的主要差异。上游提供控制接口、基础奖励和 PPO 训练循环；下列内容由本仓库实现并测试。

| 模块 | 内容 | 与上游的关系 |
| --- | --- | --- |
| 速度误差减少量奖励 | 在 15 项原始奖励上增加 `progress` 项，权重 4 | 新增，见[奖励计算](./control.md#progress) |
| 陀螺仪零偏训练 | 每回合固定或时变的零偏注入，保留原始白噪声 | 新增，见[零偏注入位置](./control.md#noise) |
| 六组消融与配对评估 | 六种方法、三种场景、两种噪声、三个训练种子 | 新增，见[实验协议](./protocol.md) |
| 摩擦辨识与模型选择 | 单帧与一秒历史估计器、独立门槛和闭环比较 | 新增，见[摩擦辨识](./adaptation.md) |
| 导出与复核 | 确定性策略导出、逐步动作比对、数据包校验 | 新增，见[策略接口](./policy.md) 和[逐帧复算](./evidence.md) |
| 命令与配置 | `main.py` 的分组命令、YAML 覆盖和安装器 | 新增，见[命令速查](./commands.md) |

## 方法依据

| 方法 | 依据 |
| --- | --- |
| PPO 的目标函数、优势估计与裁剪 | [Schulman 等，2017](https://arxiv.org/abs/1707.06347) |
| 大规模并行环境与 RSL-RL 的训练流程 | [Rudin 等，2021](https://arxiv.org/abs/2109.11978) |
| 用运动历史推断环境参数 | [Kumar 等，2021](https://arxiv.org/abs/2107.04034) |
| 一阶高斯马尔可夫陀螺仪零偏 | [Hemerly，2017](https://doi.org/10.1080/21642583.2016.1262801) |

历史的慢更新与快速适应结构启发了 50 帧卷积估计器，但本项目没有部署完整的 RMA 教师—学生流程。零偏的相关时间、稳态标准差和噪声半宽是本项目选定的仿真参数，不是上游默认值。

## 核对来源与版本

1. `outputs/runs/reproduction.json` 记录发布包中每个文件的 SHA-256。`python main.py verify` 会重算指标并核对清单。
2. `outputs/runs/identification/freeze.json` 保存最初冻结的文件列表，`source-revision.json` 记录入口、模块源码和依赖差异。
3. 训练依赖的版本以 `pyproject.toml` 为准；环境覆盖和镜像回退见[安装说明](./reproduction.md#自动安装与平台限制)。
4. 历史批次的参数快照在 `configs/snapshots/`，修改当前配置不会改变已发布记录。

若需要判断某项行为来自上游还是本项目，先查上表的模块位置，再用 `git log` 和冻结清单核对。上游任务在 `f954f6e` 之后可能变化，本项目不跟随上游更新。
