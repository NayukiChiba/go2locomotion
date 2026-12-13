# M1 环境跑通

**2026 年 12 月 4 日交付 1 页进展说明。** 优先完成从连接 GPU 到保存并恢复 Go2 训练的最短流程。GPU、Drive 和 SwanLab 现有 notebook 可用于验证环境，Go2 短训负责验证仿真和 PPO。 [环境部署入口](../../deployment/colab.md)

[M1 进展说明与 T4 实测记录](./m1-progress.md)

## 验证 Colab T4 与存储 {#m1-1}

- 在 VS Code 将 notebook 连到 Colab GPU 运行时。用仓库中 `tests/colab/test_gpu.ipynb` 验证 GPU 型号、当前 Python、PyTorch CUDA 以及在 GPU 上执行计算。
- 跑 `tests/colab/test_drive_mount.ipynb`，确定实际挂载后的保存目录。写入一个测试文件，再读回确认权限。决定日志、检查点和评估结果各自的归档位置，工作文件和依赖放在运行时本地。
- 跑 `tests/swanlab/test_swanlab.ipynb` 验证私有项目可接收指标。训练同时留存 TensorBoard 原始日志或 CSV，方便训练与在线记录分别检查。 [GPU 连接](../../deployment/colab/connect-gpu.md) · [Drive 挂载](../../deployment/colab/mount-drive.md) · [SwanLab 设置](../../deployment/colab/swanlab.md)

**验收产物**　GPU 与 CUDA 检查输出、一份跨会话可读的 Drive 测试记录和 SwanLab 测试实验编号。

## 安装 Go2 基线 {#m1-2}

- 在 Colab 本地检出并安装 Unitree 的 `unitree_rl_mjlab`，记录实际使用的上游提交与 Python、PyTorch、CUDA、mjlab、MuJoCo/Warp 和 RSL-RL 版本。 [安装与运行](../../deployment/colab/robot-training.md#go2-baseline)
- 确认注册的任务是 `Unitree-GO2-Flat`，使用已安装训练依赖的 Python 解释器。先用少量并行环境进行一次重置和若干控制步，确认观测与关节动作的形状，检查有无 NaN。
- 保存环境信息、上游链接和许可证。基线任务的观测、动作和奖励配置留到 M2 系统核对。 [Unitree 安装说明](https://github.com/unitreerobotics/unitree_rl_mjlab/blob/main/doc/setup_en.md) · [Go2 任务注册](https://github.com/unitreerobotics/unitree_rl_mjlab/blob/main/src/tasks/velocity/config/go2/__init__.py)

**验收产物**　可核对的上游 commit、依赖版本记录和一次成功的 Go2 仿真输出。

## 完成第一次 PPO 短训 {#m1-3}

- 依赖 [Go2 基线安装](#m1-2)。参照上游训练入口，用无界面模式跑一次小规模 PPO。起点是 64 个并行环境和 10 次更新，显存或初始化有问题时以更小规模确认能否更新。
- 检查奖励、回合长度、策略损失是否为有限值。记录 GPU 峰值显存，分别记录初次编译耗时与稳定阶段每秒环境步数。
- 验证原始训练日志可读取，再用保存的检查点做一次短回放或无界面推理，确认模型能输出合法动作。短训阶段以训练链路为验收目标。 [Unitree 训练入口](https://github.com/unitreerobotics/unitree_rl_mjlab/blob/main/scripts/train.py)

**验收产物**　一个可读的检查点、一个原始日志、训练配置快照和一份 T4 试跑记录。

## 验证续训并整理进展 {#m1-4}

- 把短训产物复制到 Drive，确认文件已完整写入。记录实验编号、检查点对应更新数与累计环境步数。
- 换一个 Colab 运行时，重新挂载 Drive、按记录准备运行环境、加载最近已写完整的检查点，再继续几次更新。核对策略、优化器及框架支持的训练状态，确认恢复后的累计步数向前推进。仿真状态若以重新 reset 恢复，在记录里注明。
- 整理 1 页进展，写明选题、上游版本、短训规模、实际产物和仍待处理的问题。附日志与断点恢复前后的证据。 [正式训练续训说明](../../deployment/colab/robot-training.md)

**阶段出口**　M2 可以使用同一基线版本继续训练，并用这一轮的显存与吞吐记录选择候选并行规模。 [下一阶段 M2](./m2-baseline.md)
