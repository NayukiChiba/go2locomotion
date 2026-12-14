# go2locomotion

基于 MuJoCo、mjlab 和 PPO 的 Unitree Go2 四足机器人速度跟踪项目。可训练单个策略，批量比较奖励和传感器噪声设置，回放轨迹并导出 TorchScript 模型。

## 安装

安装 [uv](https://docs.astral.sh/uv/) 和 Git，进入仓库根目录。

```bash
git clone https://github.com/NayukiChiba/go2locomotion.git
cd go2locomotion
```

**只想复核、绘图和回放**，运行一条命令即可安装依赖。

```bash
uv sync
```

**准备训练或不确定机器支持什么**，直接运行下面的自动安装命令。无需提前创建虚拟环境或运行 `uv sync`。

```bash
uv run --no-project main.py setup
```

程序会检测系统、架构与驱动，安装后检查 PyTorch 和 MuJoCo，说明本机可用的功能。已安装 Python 3.9 或更新版本时也可用 `python main.py setup`。两种方式均使用项目下的 `.venv`。

| 环境 | 可用功能 |
| --- | --- |
| macOS Apple Silicon、Windows x64、无 CUDA 的 Linux x64 | 下载、复核、绘图、模型导出与桌面回放 |
| [本地 Linux x64 NVIDIA GPU](docs/deployment/local-gpu.md) 或 [Google Colab GPU](docs/deployment/colab.md) | 驱动报告支持 CUDA 12.8 或更新版本时，自动安装训练和评估依赖。无图形桌面时不能直接开回放窗口 |

安装后，macOS 和 Linux 运行 `source .venv/bin/activate`，Windows PowerShell 运行 `.\.venv\Scripts\Activate.ps1`。新终端只需重新激活环境。GPU 环境中直接用 `python main.py` 运行命令，普通 `uv sync` 会切回本地复核环境。

## 本地复核与回放

```bash
python main.py download
python main.py verify
python main.py play
```

`download` 从 [GitHub Release](https://github.com/NayukiChiba/go2locomotion/releases/tag/reproduction-v1) 下载约 448 MiB 的权重、日志、轨迹和 Go2 模型，校验后放入 `outputs/` 和 `.cache/unitree_go2/`。文件齐全时跳过下载，内容冲突时保留本地文件。重复复核或回放只需运行最后两条命令。

`verify` 从原始记录复算指标。`play` 在 MuJoCo 中打开侧推场景，空格暂停或继续，关闭窗口退出。也可以指定场景和方法。

```bash
python main.py play --scene flat
python main.py play --scene push --at 5.3
python main.py play --scene slope --method baseline --seed 42
```

模型位于 `outputs/course/model/actor.jit`，用法见[加载策略](docs/project/policy.md)。[离线安装与复核结果](docs/project/reproduction.md#在-cpu-上核对实验结果)。

## GPU 快速启动

使用自动安装命令准备好训练环境后，以下命令依次检查仿真、短训 10 轮并评估最近完成的策略。

```bash
python main.py go2
python main.py train
python main.py eval
```

Linux 上的仿真默认使用 EGL 和两个 OpenMP 线程。程序启动时会提示当前设置。训练日志默认保存在本地，无需登录 SwanLab。

只想确认 GPU 能否完成一次更新，可运行 `python main.py train --experiment go2_gpu_smoke`。该配置仅用两个并行环境。更多选项见 `python main.py --help`。

## 基线与改进实验

在已配置的 GPU 环境中执行。只想跑一次基线时，运行第一行和 `python main.py eval` 即可。要比较两种方法，按顺序执行三行。

```bash
python main.py train baseline
python main.py train improved
python main.py eval baseline improved
```

两组默认都用种子 42、512 个并行环境、500 轮 PPO 更新。`improved` 在基线上增加陀螺仪漂移和速度奖励，对应结果表中的 `progress`。`eval` 按名称选择各自最近完成的标准训练，在相同场景、噪声和种子下比较。终端会打印所选权重和结果目录。训练日志在 `outputs/runs/`，权重在 `outputs/model/`。

## 六组消融实验

从新克隆的 Git 工作树独立运行，无需先完成上面的单模型训练或下载历史权重。共训练六种方法，每种使用 42、43、44 三个种子。算力有限时先用上面的单种子对照。

```bash
python main.py ablation train
python main.py ablation eval
python main.py ablation verify
python main.py ablation figures
```

前两步需要 GPU。评估完成后，在 `outputs/runs/ablation/raw/results/` 查看 `summary.csv` 和 `effects.csv`。后两步从轨迹复算指标并绘图。重复训练会校验并跳过完整的训练记录。要复用旧权重或将检查点备份到 Drive，见[归档与续训](docs/deployment/go2study.md#ablation)。

## 摩擦辨识与自适应实验

完成六组消融后按顺序运行。程序自动读取消融目录中的策略，辨识器通过验证后才能训练自适应策略。

```bash
python main.py adaptive collect
python main.py adaptive identify
python main.py adaptive train
python main.py adaptive eval
python main.py adaptive export
python main.py adaptive smoke
```

`outputs/runs/adaptive/selection.json` 记录入选策略，`exported/` 保存模型与独立仿真结果。自定义目录、指定权重和断点恢复见[运行与复现](docs/project/reproduction.md)。

## 复测归档策略

下载完成后，`export` 在 CPU 上重新导出入选模型，`smoke` 使用 GPU 运行独立仿真回合。复测结果写入 `outputs/course/recheck/model/`，保留冻结文件。新训练的自适应实验使用上面的 `adaptive export` 和 `adaptive smoke`。

```bash
python main.py export
python main.py smoke
```

[运行与复现](docs/project/reproduction.md) · [模型输入输出](docs/project/policy.md) · [完整项目文档](docs/project/index.md) · [第三方来源与许可](docs/project/references.md#第三方来源与许可)
