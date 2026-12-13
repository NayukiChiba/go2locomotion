# M2 Go2 基线结果与改进方案

**截至 2026 年 12 月 12 日，三种子正式基线已完成。** 在 Colab T4 上复现了 Unitree Go2 平地速度跟踪任务，三个模型各训练 614.4 万环境步。主评估的 **180 个基线回合全部跑满 20 秒**，但在叠加陀螺仪漂移的平地上，平均前进指令为 0.620 m/s，实测仅 0.103 m/s。机器人能维持平衡和交替支撑，前进速度却明显偏低。

[课程 M2](../requirements/schedule.md) 要求 12 月 18 日前提交基线结果和 1–2 页改进方案书。下文汇总[基线结果](#m2-4)和[改进方案](#proposal)，另列已经做完的[后续对照](#comparison)。正式基线与后续对照均使用 Colab，见[续训记录](#m2-2)。

## 三种子正式基线 {#m2-4}

12 月 7 日启动的首批平地测试使用 Unitree 提交 `2d393b4`。12 月 12 日在 Colab T4 上使用 Unitree 提交 `f954f6e`、Python 3.13.18、PyTorch 2.9.1+cu128 与 mjlab 1.6.0，按相同预算从头重训三个基线。为统一指令序列和评估条件，下表及后续对照均取自 12 月 12 日批次 `go2study-20261212-121328`，统一使用最后一次更新的 `model_499.pt`。

| 训练种子 | 末次训练回报 | 平地水平速度 RMSE，原始噪声（m/s） | 平地水平速度 RMSE，附加漂移（m/s） | SwanLab 运行 ID |
| --- | ---: | ---: | ---: | --- |
| 42 | 34.10 | 0.580 | 0.579 | [vwqd5xfs](https://swanlab.cn/@NayukiChiba/WHU-Embodied-Intelligence/runs/vwqd5xfs) |
| 43 | 34.52 | 0.534 | 0.535 | [v34saynj](https://swanlab.cn/@NayukiChiba/WHU-Embodied-Intelligence/runs/v34saynj) |
| 44 | 35.18 | 0.514 | 0.516 | [watxlysw](https://swanlab.cn/@NayukiChiba/WHU-Embodied-Intelligence/runs/watxlysw) |

三种子末次训练回报均值为 34.60，样本方差为 0.296。下表只看附加漂移条件。每行有 30 个回合，水平速度误差括号内为三个种子均值之间的样本方差，单位为 m²/s²。

| 场景 | 水平速度 RMSE（m/s） | 偏航角速度 RMSE（rad/s） | 机身倾角 RMS | 完成回合 |
| --- | ---: | ---: | ---: | ---: |
| 平地 | 0.543（0.001041） | 0.118 | 2.24° | 30/30 |
| 侧推 | 0.547（0.001039） | 0.118 | 2.30° | 30/30 |
| 4° 上坡 | 0.626（0.001108） | 0.116 | 4.48° | 30/30 |

平地上有 73.0% 的控制帧恰好由一对对角足支撑，两对对角足平均每秒切换 3.3 次。侧推后 30 个回合都在时限内恢复，平均用时 0.813 秒。上坡时平均前进速度仅 0.020 m/s。**完成率只能说明没有提前终止**，要判断速度跟踪质量，还得看实际速度与指令的差距。

## 改进方案书 {#proposal}

### 为什么要改

原任务用指数函数奖励速度跟踪。当水平速度误差为 0.8 m/s、垂向速度为零时，线速度项的原始值仅为 `exp(−2.56) ≈ 0.077`。机器人起步慢、误差大时，向指令速度靠近一点得到的奖励有限。同时，原始角速度噪声逐步独立采样，无法模拟持续数秒的传感器偏差。这两个问题需要分别验证。

### 如何改、预期改善什么

1. **检验陀螺仪零偏的影响。** 保留上游白噪声，只改 Actor 的三维角速度输入。对照原始基线、每回合固定零偏和随时间变化的零偏。后两组标准差同为 0.10 rad/s，时变组用相关时间 3 秒的一阶 Gauss–Markov 过程。保持 Critic、奖励真值、动作和训练预算一致，检验慢漂移下的速度误差和姿态波动能否下降。[零偏建模参考](https://doi.org/10.1080/21642583.2016.1262801)
2. **增强追赶速度指令的奖励。** 在时变零偏组上保留原奖励，每步增加 `0.02 × 4 × clip(‖c_xy‖₂ − ‖c_xy − v_xy‖₂, −1, 1)`。其中 `c_xy` 为水平指令，`v_xy` 为机身实际水平速度。静止时增量为零，越接近目标，增量越大，超调后回落。预期降低水平速度 RMSE，同时检查转向误差、倾角、动作变化和侧推恢复，防止只顾前进。
3. **验证收益来自哪项改动。** 先在同一噪声序列上比较三种观测设置，再将新增奖励组与时变零偏组配对比较。各组均取同一训练终点。奖励改变了回报尺度，比较时以仿真测得的速度、姿态和恢复表现为准。

每组用三个训练种子，共 1,843.2 万环境步。四组共 7,372.8 万步、720 个评估回合。[训练预算](#m2-3)和[评估协议](#m2-5)见下文。

## 后续对照实际改进了什么 {#comparison}

主评估使用相同的附加漂移序列，下面比较平地结果。方法名指训练时的改动。

| 训练方法 | 水平速度 RMSE（m/s） | 偏航角速度 RMSE（rad/s） | 倾角 RMS |
| --- | ---: | ---: | ---: |
| 原始基线 | 0.543 | 0.118 | 2.24° |
| 固定零偏 | 0.494 | 0.114 | 1.91° |
| 时变零偏 | 0.527 | 0.112 | 1.87° |
| 时变零偏 + 速度奖励 | **0.156** | 0.230 | 4.32° |

**主要收益来自速度奖励。** 固定零偏组的平均水平误差小于时变组，三个种子的结果未能证明时变建模更优。在时变组上单独加速度奖励后，三个种子的误差分别减少 0.393、0.371、0.347 m/s。与原始基线相比，组合方法将水平误差降低约 **71.2%**，实际均速升至 0.714 m/s，超过了 0.620 m/s 的平均指令。偏航误差也随之增大，侧推恢复时间延长至 1.243 秒。

![平地附加漂移时，四组策略的前进速度与偏航角速度实测曲线](../../../outputs/figures/go2study-20261212-121328/results/tracking.png)

图中黑色虚线是目标指令。上图看起步和超调，下图看转向。每条实线汇总三个训练种子各 10 个回合，采用 0.22 秒滑动平均。

**补充试验改善了转向，也暴露出恢复能力的代价。** 针对上述偏航误差，将原角速度奖励权重从 1 调到 2.5。在另一组噪声序列 85000–85009 上重新比较，平地偏航 RMSE 从 0.238 降至 0.141 rad/s，水平 RMSE 从 0.153 增至 0.162 m/s，侧推恢复由 30/30 降至 28/30。另一次中期断点消融将动作变化惩罚减半，动作变化增大，三个种子的速度收益方向不一致，因此保留原权重 −0.05。[逐组结果、失败案例与消融](./go2study.md)

## 评估协议 {#m2-5}

- **样本。** 固定起始位姿，关闭训练时的物理随机化，使用冻结的 Actor 观测归一化。三个训练种子分别在平地、侧推和 4° 上坡测试原始白噪声与白噪声叠加漂移两种条件。每种组合用相同的 10 个评估种子 84000–84009。单组共 `3 × 3 × 2 × 10 = 180` 回合。
- **指令。** 每回合 20 秒，每 4 秒切换一次。前进指令依次为 0.4、0.8、0.5、0.6、0.8 m/s。第 3、4 段分别给出 +0.45、−0.40 rad/s 的偏航指令，其他时段偏航为零，全程横移指令为零。
- **侧推。** 第 5 秒叠加 ±0.5 m/s 横向速度。3 秒内横向速度绝对值低于 0.15 m/s 且倾角低于 8°，连续保持 0.5 秒并完成回合，才算恢复。开发时另测过 ±0.9 m/s，基线种子 42 的 20 个回合全部失败，强扰动数据单独保留。
- **统计。** 水平 RMSE 对机身系 x、y 速度误差平方和取时间均值再开方。分别计算偏航角速度 RMSE、倾角 RMS、完成率和侧推恢复率。提前终止的回合保留到终止步，排除重置后的帧。先在每个训练种子内平均 10 个回合，再计算三种子均值和样本方差。[完整统计定义](../../deployment/go2study.md#设计与统计)

## 算力实测与训练预算 {#m2-3}

12 月 7 日在 Colab T4 上逐档试跑，每档 8 次更新。512 个环境的平均吞吐最高，正式训练采用这一档。另用调试种子训练 320 轮，确认第 300 轮的速度课程扩展生效。短跑测量见 `outputs/figures/go2-colab-throughput-20261207-172103/throughput.csv`。

| 并行环境数 | 平均环境步/秒 | 末 5 轮中位环境步/秒 | 峰值显存（MiB） |
| ---: | ---: | ---: | ---: |
| 64 | 1,211 | 2,035 | 255 |
| 128 | 2,555 | 3,706 | 277 |
| 256 | 4,622 | 5,834 | 297 |
| 512 | 9,194 | 10,890 | 371 |

每个环境每轮采集 24 步，每个种子训练 500 轮，共 `512 × 24 × 500 = 6,144,000` 环境步。每 50 轮保存检查点，课程门槛设在 300 轮，对应累计 3,686,400 环境步，随后在重置时扩展指令范围。按短跑平均吞吐粗估，单轮约 1.34 秒，原三组九次训练串行约需 100 分钟，另计初始化、评估、渲染和重启。

PPO 沿用上游 Actor 和 Critic 的三层网络（512、256、128），启用观测归一化。每次更新训练 5 个 epoch，分 4 个小批次，初始学习率 0.001，采用自适应调度。折扣因子 0.99，GAE 参数 0.95，裁剪系数 0.2。正式预算由 `configs/experiments/go2_baseline_formal.yaml` 指定。

![三种子训练曲线与速度指令课程扩展点](../../../outputs/figures/go2study-20261212-121328/results/training.png)

## 分段运行与归档 {#m2-2}

**Colab 已验证续训。** 12 月 7 日批次的种子 43 从 `model_400.pt` 恢复，补完余下 99 次更新。12 月 12 日固定零偏和时变零偏两次先导实验分别从第 6 次更新恢复到第 10 次，累计环境步从 9,216 接至 15,360。正式对照的三个基线均从头训练。

[Colab 续训步骤](../../deployment/colab/robot-training.md#go2-ppo-smoke)

### 如何复核基线

在[已配置的训练环境](../../deployment/go2study.md)中，以下命令分别训练一个正式基线种子和评估最近完成的标准训练。只执行第一条即可训练。正式三种子实验需分别选用 42、43、44，默认种子为 42。直接运行 `python main.py train` 且 `default_experiment` 为空时，仅使用模块默认的 10 次更新。

```bash
python main.py train --experiment go2_baseline_formal
python main.py eval
```

三个终点权重文件的 SHA-256 均与归档清单及对应的 180 条逐回合记录一致。要复核已有结果，可按以下位置查找。

| 要核对的内容 | 批次 `go2study-20261212-121328` 下的文件 |
| --- | --- |
| 运行编号、检查点哈希 | `outputs/runs/<批次>/swanlab.csv`、`SHA256SUMS` |
| 训练曲线与逐回合指标 | `outputs/figures/<批次>/results/` 下的 `training.csv`、`episodes.csv`、`per_seed.csv`、`summary.csv` |
| 训练日志、权重、回放 | Drive 的 `MyDrive/go2locomotion/outputs/<批次>/` 下的 `baseline42.tar.gz`、`baseline42/model_499.pt` 等，视频为 `results/replay.mp4` |

[完整归档与校验命令](./go2study.md#archive) · [M1 验收](./m1-progress.md) · [M3 对照与消融](./m3-experiments.md)

## 基线技术核对与配置快照 {#m2-1}

基线任务为 `Unitree-GO2-Flat`。本页从 M1 在 Colab T4 实际使用的配置出发，记录 Go2 平地速度跟踪任务和逐步仿真核对结果。 [Issue #6](https://github.com/NayukiChiba/go2locomotion/issues/6)

### 版本与配置快照

原始快照来自 M1 归档 `m1-go2-f9be858-swanlab.tar.gz` 的首次训练。项目提交为 `f9be858e0b59d703cf5dc7015cd7bbae19b95a17`，Unitree 基线提交为 `f954f6e28d214153a340e43e475853cbcc16df88`。导出环境为 Tesla T4、Python 3.13.16、PyTorch 2.9.1+cu128、CUDA 12.8、mjlab 1.6.0、MuJoCo 和 MuJoCo-Warp 3.11.0、Warp 1.19.0 以及 RSL-RL 5.4.2。 [Unitree 基线](https://github.com/unitreerobotics/unitree_rl_mjlab/tree/f954f6e28d214153a340e43e475853cbcc16df88) · [M1 进展](./m1-progress.md)

M2.1 在新 T4 上用项目提交 `3b5509ffc2f3e4e6f53300ca6e2ac1ffab3c98cc` 再导出一次。种子 42、64 个环境、每轮每环境 24 步，共完成 1 次 PPO 更新和 1,536 个环境步。新 `env.yaml` 与 M1 逐字节一致，`agent.yaml` 仅将 `max_iterations` 从 10 改为 1。

历史快照保存在 `configs/snapshots/go2_baseline_audit/`，其中 `env.yaml` 记录仿真环境，`agent.yaml` 记录 PPO 参数。两份文件随 Git 保留，训练入口不会读取它们。

复跑时，`configs/experiments/go2_baseline_audit.yaml` 只将更新次数设为 1，其余训练参数继承 `configs/go2_training.yaml`。

```bash
python main.py train --experiment go2_baseline_audit \
  --swanlab-mode offline --output outputs/runs/m2-1-baseline
```

### 观测、动作与终止

下表的索引从 0 开始，区间两端均包含。2 个环境实例化后，Actor 与 Critic 的观测形状分别为 `[2, 47]` 和 `[2, 74]`。两组均拼接当前帧，各项未配置额外缩放或裁剪。PPO 的 Actor 与 Critic 分别启用运行观测归一化。Actor 仅在表中标出的项添加均匀噪声，Critic 关闭观测扰动。 [任务观测配置](https://github.com/unitreerobotics/unitree_rl_mjlab/blob/f954f6e28d214153a340e43e475853cbcc16df88/src/tasks/velocity/velocity_env_cfg.py#L86-L181) · [观测函数](https://github.com/unitreerobotics/unitree_rl_mjlab/blob/f954f6e28d214153a340e43e475853cbcc16df88/src/tasks/velocity/mdp/observations.py)

| 观测项 | Actor 索引 | Critic 索引 | 含义与处理 | Actor 加性噪声 |
| --- | --- | --- | --- | --- |
| `base_lin_vel` | — | 0–2 | IMU 局部坐标系线速度，m/s | — |
| `base_ang_vel` | 0–2 | 3–5 | IMU 局部坐标系角速度，rad/s | ±0.2 rad/s |
| `projected_gravity` | 3–5 | 6–8 | 投影到机身坐标系的单位重力方向 | ±0.05 |
| `command` | 6–8 | 9–11 | `twist` 的机身 x、y 目标速度和偏航角速度，m/s、m/s、rad/s | — |
| `phase` | 9–10 | 12–13 | 0.6 s 周期的正弦、余弦。指令幅值不超过 0.1 时置零 | — |
| `joint_pos` | 11–22 | 14–25 | 相对默认角度，rad。Actor 使用含编码器零偏的角度 | ±0.01 rad |
| `joint_vel` | 23–34 | 26–37 | 相对默认速度，rad/s | ±1.5 rad/s |
| `actions` | 35–46 | 38–49 | 上一步应用的 12 维策略输出，无量纲 | — |
| `foot_height` | — | 50–53 | `FR, FL, RR, RL` 足端相对仿真环境地面高度，m | — |
| `foot_air_time` | — | 54–57 | `FL, FR, RL, RR` 当前离地时长，s | — |
| `foot_contact` | — | 58–61 | 同一接触传感器顺序的二值接触标志 | — |
| `foot_contact_forces` | — | 62–73 | 按接触传感器顺序展平世界坐标系三轴力。以 N 计，输入使用 `sign(f) × log(1 + abs(f))` 压缩 | — |

位置动作实际解析为 `FL, FR, RL, RR`，每条腿依次控制 `hip_joint, thigh_joint, calf_joint`。有效位置目标为默认角度加 `0.25 × 策略动作` 再减编码器零偏。左腿默认髋角为 −0.1 rad，右腿为 0.1 rad，四腿默认大腿角、膝角分别为 0.9 rad 和 −1.8 rad。动作项的 `clip` 和 RSL 包装器的 `clip_actions` 均为空，关节仍受 MuJoCo 模型限位。 [位置动作实现](https://github.com/mujocolab/mjlab/blob/v1.6.0/src/mjlab/envs/mdp/actions/actions.py#L139-L205)

物理步长为 0.005 s，每 4 个物理步更新一次控制，控制周期为 0.020 s。单回合上限为 20 s，即 1,000 个控制步。机身倾斜超过 70° 或非足部非法接触超过 10 N 会提前终止。重置时机身 x、y 位置各在 ±0.5 m 内均匀采样，偏航在 ±3.14 rad 内均匀采样，关节从默认状态重置。 [基础任务配置](https://github.com/unitreerobotics/unitree_rl_mjlab/blob/f954f6e28d214153a340e43e475853cbcc16df88/src/tasks/velocity/velocity_env_cfg.py) · [Go2 接触与终止配置](https://github.com/unitreerobotics/unitree_rl_mjlab/blob/f954f6e28d214153a340e43e475853cbcc16df88/src/tasks/velocity/config/go2/env_cfgs.py)

### 奖励

逐步总奖励为各项原始值乘配置权重和 0.020 s 后的和。以下 `c` 为本步速度指令，`v`、`ω` 为机身坐标系实际线速度和角速度，`a` 为传给动作管理器的策略输出。依赖移动状态的项采用 `‖c_xy‖ + abs(c_yaw)` 判定。 [Unitree 奖励函数](https://github.com/unitreerobotics/unitree_rl_mjlab/blob/f954f6e28d214153a340e43e475853cbcc16df88/src/tasks/velocity/mdp/rewards.py) · [mjlab 通用奖励函数](https://github.com/mujocolab/mjlab/blob/v1.6.0/src/mjlab/envs/mdp/rewards.py) · [奖励步长缩放](https://github.com/mujocolab/mjlab/blob/v1.6.0/src/mjlab/managers/reward_manager.py)

| 奖励项 | 权重 | 原始值及参数 |
| --- | ---: | --- |
| `track_linear_velocity` | 1.0 | `exp(−(‖c_xy − v_xy‖² + 2 v_z²) / 0.5²)`。线速度误差以 m/s 计。 |
| `track_angular_velocity` | 1.0 | `exp(−((c_yaw − ω_z)² + 0.05 ‖ω_xy‖²) / 0.70710678²)`。角速度误差以 rad/s 计。 |
| `body_orientation_l2` | −1.0 | `base_link` 局部重力方向的水平分量平方和。 |
| `pose` | 1.0 | `exp(−mean((q − q_default)² / σ²))`。以 0.1、1.5 切换指令幅值区间。髋、大腿、膝的静止标准差为 0.05、0.10、0.15 rad，行走与跑动均为 0.15、0.35、0.50 rad。 |
| `body_ang_vel` | −0.05 | `base_link` 世界坐标角速度 x、y 分量平方和。 |
| `angular_momentum` | −0.025 | `root_angmom` 传感器给出的整机角动量平方范数。 |
| `is_terminated` | −200.0 | 提前终止指示值，达到回合时限的截断单独记录。 |
| `joint_acc_l2` | −2.5e−7 | 关节角加速度平方和。 |
| `joint_pos_limits` | −10.0 | 各关节超出软限位的角度之和，rad。 |
| `action_rate_l2` | −0.05 | `‖a[t] − a[t−1]‖²`，使用动作仿射变换前的差值。 |
| `foot_gait` | 0.5 | 接触与预期支撑相匹配的足端比例。周期 0.6 s，支撑占比 0.56，按接触顺序使用相位偏移 `[0, 0.5, 0.5, 0]`，移动门槛 0.1。 |
| `foot_clearance` | −1.0 | 各足端 `abs(实际高度 − 0.1 m) × 水平速度范数` 之和，移动门槛 0.1。 |
| `foot_slip` | −0.25 | 接触掩码与足端水平速度平方逐项相乘后求和，移动门槛 0.1。 |
| `soft_landing` | −0.001 | 首次着地足端的接触力范数之和，移动门槛 0.1。 |
| `stand_still` | −1.0 | 指令幅值不超过 0.1 时惩罚各关节偏离默认角度的平方和。 |

运行时解析出的 `foot_slip` 足端速度和接触掩码均为 `FL, FR, RL, RR`，逐项相乘时足端对应。读取 Critic 观测时，需单独按表中的 `foot_height` 顺序解释高度。 [足端滑移实现](https://github.com/unitreerobotics/unitree_rl_mjlab/blob/f954f6e28d214153a340e43e475853cbcc16df88/src/tasks/velocity/mdp/rewards.py#L195-L222)

### 域随机化与速度课程

| 事件 | 时机 | 实际采样 |
| --- | --- | --- |
| 足端摩擦 | 环境初始化 | 摩擦系数在 `[0.3, 1.6]` 均匀采样，同一环境内四个足端共享样本。 |
| 机身质心 | 环境初始化 | 给 `base_link` 的 x、y、z 质心位置各加 `[-0.05, 0.05]` m 的均匀偏移。 |
| 编码器零偏 | 环境初始化 | 关节零偏均匀采样于 `[-0.015, 0.015]` rad。 |
| 机身扰动 | 每个环境独立计时，间隔 5–6 s | 将均匀采样的速度扰动加到当前根速度。线速度 x、y、z 的幅度为 0.5、0.5、0.4 m/s，角速度 roll、pitch、yaw 的幅度为 0.52、0.52、0.78 rad/s。 |

上游平地任务关闭地形课程，保留速度指令课程。开始时 x、y、yaw 范围分别为 `[-0.5, 1.0]` m/s、`[-0.5, 0.5]` m/s、`[-1, 1]` rad/s。扩展阶段将 x、y 改为 `[-1, 2]` 和 `[-1, 1]` m/s，yaw 仍为 `[-1, 1]` rad/s。重置时按 `common_step_counter` 检查阶段，新的范围用于之后的指令采样。 [基线任务与事件配置](https://github.com/unitreerobotics/unitree_rl_mjlab/blob/f954f6e28d214153a340e43e475853cbcc16df88/src/tasks/velocity/velocity_env_cfg.py) · [课程触发实现](https://github.com/unitreerobotics/unitree_rl_mjlab/blob/f954f6e28d214153a340e43e475853cbcc16df88/src/tasks/velocity/mdp/curriculums.py#L62-L80)

上游的扩展门槛为 120,000 个单环境控制步，即 5,000 次更新乘每轮 24 步。项目默认将门槛设为 300 次更新，即 7,200 个单环境控制步。在 64 个并行环境下，等价的累计环境步为 460,800。上游 PPO 的更新上限和保存间隔为 10,001 和 100，M1 分别设为 10 和 5。M2.1 取证时将更新上限设为 1。基线模式保留 Actor 原有观测噪声，动作变化奖励的倍率 1.0 对应上游权重 −0.05。 [上游 PPO 默认参数](https://github.com/unitreerobotics/unitree_rl_mjlab/blob/f954f6e28d214153a340e43e475853cbcc16df88/src/tasks/velocity/config/go2/rl_cfg.py)

### Colab T4 短仿真验收

使用项目提交 `a175a51`，在种子 42、2 个并行环境上分别执行 5 步零动作和 5 步 M1 策略推理。供复核的原始 `layout.json`、`zero-action.json` 和 `checkpoint-policy.json` 保存在本机的 `outputs/runs/m2-1-go2-audit/` 和 Colab 对应运行目录。复现时可从 M1 归档提取 `first/model_9.pt` 到下面的模型目录。 [M1 归档说明](./m1-progress.md#产物与待验收项)

```bash
mkdir -p outputs/runs/m2-1-recheck
python main.py go2 --device cuda:0 --audit \
  --output outputs/runs/m2-1-recheck/zero-action.json
python main.py go2 --device cuda:0 --audit \
  --checkpoint outputs/model/m1-go2-f9be858/first/model_9.pt \
  --output outputs/runs/m2-1-recheck/checkpoint-policy.json
```

记录的 `step` 来自仿真的 `common_step_counter`。零动作组从 1 到 5，M1 检查点加载后恢复到 240，因此策略组记录 241 到 245。速度指令、机身速度、相邻动作差及奖励来自同一次奖励计算，采集发生在重置和指令更新之前。表中线速度误差为水平分量差的 L2 范数，偏航误差为偏航角速度差的绝对值。 [mjlab 控制步实现](https://github.com/mujocolab/mjlab/blob/v1.6.0/src/mjlab/envs/manager_based_rl_env.py#L394-L458)

| 样本 | 水平速度误差 m/s | 偏航误差 rad/s | 动作差 L2 范数 | 线速度奖励 | 偏航奖励 | 动作变化惩罚 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 零动作，步 1，环境 0 | 0.28591 | 0.73945 | 0 | 0.0121540 | 0.00669916 | 0 |
| M1 策略，步 241，环境 0 | 0.29097 | 0.76313 | 0.95867 | 0.0120476 | 0.00622565 | −0.00091904 |

两组共 20 个环境步样本，Actor、Critic 与动作形状分别为 `[2, 47]`、`[2, 74]`、`[2, 12]`。所有样本为有限值。以上表三项按实测输入复算，并核对 15 个奖励分项之和与仿真返回的总奖励，容差为绝对 `1e-6` 和相对 `1e-5`。总奖励的最大绝对差为 `3.41e-9`。普通 `go2` 报告维持原结构，零动作奖励与审计模式一致。
