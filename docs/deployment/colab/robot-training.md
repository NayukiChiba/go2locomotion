# 接入正式机器人训练

先跑通[检查点与续训示例](./resume-training.md)，再把同样的流程接入选定的机器人仿真框架。

## 验证 Go2 基线 {#go2-baseline}

在 Colab 网页或 VS Code 打开 `notebooks/colab/main.ipynb`，选择 T4 GPU。首次使用时在 Colab Secrets 中添加 `WHU_SWANLAB_WORKSPACE` 和 `SWANLAB_API_KEY`，授予 Notebook 访问权限，再按顺序运行「准备工作」并授权 Drive。准备工作会读取 Secrets 并检查 CUDA。 [GPU 连接](./connect-gpu.md) · [Drive 挂载](./mount-drive.md) · [SwanLab 配置](./swanlab.md#go2-ppo-swanlab)

准备工作默认将源码放在 `/content/code/WHUEmbodiedIntelligence`。可以修改 `project_dir` 指定已有源码，或在首次克隆前修改 `project_ref`。uv 将项目、Unitree 基线和 SwanLab 安装到 `/content/py-env/WHUEmbodiedIntelligence`，在该环境中使用 protobuf 6.33.6 处理 Unitree 和 SwanLab 的依赖冲突。运行单元格从 `configs/paths.yaml` 读取产物目录，在 Colab 调用 `main.py go2`，结束后把 `report.json`、`simulation.log` 和依赖清单同步到 Drive。环境已装好时，直接重跑运行单元格。 [Unitree 安装说明](https://github.com/unitreerobotics/unitree_rl_mjlab/blob/main/doc/setup_en.md)

默认在 CUDA 上启动两个仿真环境，重置后执行五步零动作。查看报告中的 GPU 型号、控制步数和张量形状。

## PPO 训练与续训 {#go2-ppo-smoke}

执行 `notebooks/colab/main.ipynb` 的「准备工作」，然后在「PPO 训练与续训」中设置本次参数。默认选择 `go2_baseline_audit`，在 T4 上执行一次基线 PPO 更新。设 `experiment` 为 `None` 时使用与命令行相同的默认训练配置。`iterations` 留空时沿用 YAML 的更新次数。在线日志目标与运行模式来自 `configs/swanlab.yaml`。 [配置 PPO 训练日志](./swanlab.md#go2-ppo-swanlab)

从头训练时将 `resume_checkpoint` 留为 `None`。恢复训练时带上同一实验配置，把它设为 Notebook 上一次打印的 Drive 检查点路径。切换 Colab 会话后，重新执行准备单元格并挂载 Drive，再运行同一个训练单元格。每段执行完都会显示起止环境步数、Drive 检查点和 SwanLab 实验信息。

也可从仓库根目录执行下面的命令，复跑 10 次更新、无界面推理和 3 次续训。

```bash
run_dir=outputs/runs/go2-ppo
model_dir=outputs/model/go2-ppo
python main.py train --output "$run_dir/first"
python main.py go2 --checkpoint "$model_dir/first/model_9.pt" \
  --output "$run_dir/inference.json"
python main.py train --iterations 3 --resume "$model_dir/first/model_9.pt" \
  --output "$run_dir/resume"
```

这三条命令依次执行 10 次更新、5 步无界面推理和 3 次续训更新。每段训练使用新目录。恢复时使用自己的完整检查点、相同配置和并行环境数。Go2 会重新创建仿真环境，恢复策略、价值网络、优化器、更新计数和指令范围调度步数。默认规模下，累计环境步从 15,360 增至 19,968。

## 实验参数 {#experiment-configs}

在准备好的训练环境中运行 `python main.py train`，会按 `configs/go2_training.yaml` 训练，并为日志和模型生成同名的新目录。`default_experiment` 留空时使用模块默认值（64 个并行环境、10 次更新）。改为 `go2_baseline_audit` 后，同一命令只更新一次。也可以用环境变量 `WHU_GO2_TRAINING_DEFAULT_EXPERIMENT` 选择实验，命令行 `--experiment` 优先。

训练完成后可单独运行 `python main.py eval`。[权重选择与评估输出](../go2study.md#single-eval)

以 `go2_baseline_audit` 为例，训练入口读取 `configs/experiments/go2_baseline_audit.yaml`。这份文件只指定更新次数。上次基线运行时实际使用的完整配置保存在 `configs/snapshots/go2_baseline_audit/`，其中 `env.yaml` 记录仿真环境，`agent.yaml` 记录 PPO 参数。两份快照用于核对历史基线。调整下次训练参数时，编辑实验输入文件即可。

按实验手工设定的训练参数放在 `configs/experiments/`。新建一个 YAML，沿用 `configs/go2_training.yaml` 的字段，只填写本次实验要调整的值。文件名使用小写字母、数字和下划线，以字母或数字开头。通过 `--experiment` 传入文件名，省略 `.yaml` 后缀。以下示例使用 GPU、2 个并行环境和 1 次 PPO 更新。

```bash
python main.py train --experiment go2_gpu_smoke
```

覆盖顺序从低到高为模块默认 YAML、实验 YAML、`.env`、进程环境变量、显式命令行参数。实验 YAML 中省略的字段沿用模块配置，嵌套字段也可以单独覆盖。实际生效的环境与 PPO 参数随该次实验记录到 SwanLab。日志模式来自其模块配置或 `--swanlab-mode`。 [SwanLab 训练记录](./swanlab.md#go2-ppo-swanlab)

## 训练产物与本地副本 {#training-outputs}

产物目录统一由仓库根目录的 `configs/paths.yaml` 配置。默认 Colab 根目录为 `/content/outputs`，Drive 使用项目目录下的 `outputs/`，本机使用仓库下的 `outputs/`。三个位置采用相同的相对结构。

| 目录 | 内容 |
| --- | --- |
| `outputs/runs/<run-id>/` | 仿真报告、TensorBoard 事件、SwanLab 日志、运行状态和控制台日志。 |
| `outputs/figures/<run-id>/` | 选定的实验图和报告用图。 |
| `outputs/model/<run-id>/` | 模型权重及用于恢复训练的完整检查点。 |

本地 `train --output` 设在配置的日志目录下时，检查点自动保存到配置的模型目录，沿用相同的相对路径。使用独立日志目录时，可以通过 `--model-output` 显式指定新模型目录。早期与日志放在同一目录的检查点仍可通过 `--resume` 恢复。

Colab Notebook 在分段结束时把日志和检查点分别同步到 Drive，并显示本次归档路径。用 Colab 文件面板下载，或在本机终端用 `colab download -s whu` 下载该归档，然后从仓库根目录解包到 `outputs/`。本机可从 `outputs/runs/` 用 TensorBoard 打开对应 run，在线指标仍可从 SwanLab 项目查看。 [SwanLab 日志](./swanlab.md#go2-ppo-swanlab)

在 Git 中按需提交验收用 JSON、CSV、`summary.log` 和成图。模型目录、原始归档、TensorBoard 事件、SwanLab 本地记录、控制台日志及运行状态清单由忽略规则留在本地。

## 接入完整训练

- **安装与环境验证**。确定机器人、仿真器和训练框架后，按所选版本支持的 Python、PyTorch、CUDA 环境安装。先在 Colab 用少量并行环境跑无界面仿真（headless），完成一次 reset、若干步 rollout，以及一次策略更新，再扩大训练规模。
- **保存完整训练状态**。优先使用训练框架原生 checkpoint。在完整更新结束后保存策略与价值网络、优化器、学习率调度器、迭代数与环境步数、观测归一化状态、指令范围调度进度和随机数状态。启用混合精度时保存 scaler，SAC 等用经验回放的算法还需保存 replay buffer。保存实际配置、依赖版本、代码提交及 SwanLab 实验 信息。如果框架无法保存仿真环境内部状态，恢复后应 reset 并重新采集 rollout。
- **定期落盘**。调试时可以先每 5 分钟保存一次，在正常停止前再保存一次。采用带步数的新文件名，先写到临时文件，复制完成后再改为正式名。保留上一个已验证可读的检查点，恢复时跳过 `.partial` 文件。突然断开时，最多能恢复到最近一份已完整写入 Drive 的检查点。
- **验证正式续训**。在新运行时安装相同依赖，加载最近可读的 checkpoint，确认计数器、学习率、归一化统计和 SwanLab 实验 都与断点一致。若 SwanLab 已记录的训练步数领先于可用 checkpoint，建议从该 checkpoint 创建一个新实验，把原实验 ID 和断点步数写进配置，避免在旧曲线上混入重复的训练步。每个实验同一时间只启动一个训练进程。
- **保存交付物**。Drive 留存原始日志和完整 checkpoint，用于复核与继续训练。最终另存供加载推理的策略权重及对应说明。
