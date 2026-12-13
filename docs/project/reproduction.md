# 运行与复现

以下命令从项目根目录执行。Mac 可以复核数据、加载策略和回放轨迹。正式仿真、策略重训和独立控制回合使用 Linux、CUDA 与 EGL。已完成的正式实验使用 Google Colab T4。

[单次命令和参数](./commands.md) · [批处理阶段与选项](./batch-commands.md) · [数据文件和独立复算](./evidence.md)

## 在 CPU 上核对实验结果

新克隆的仓库在 macOS 或 Linux 运行以下命令即可复现已有实验的指标。下载和回放都无需登录 Google Drive 或 SwanLab。

```bash
uv sync
source .venv/bin/activate
python main.py download
python main.py verify
```

Windows PowerShell 将激活命令改为 `.\.venv\Scripts\Activate.ps1`，其余命令相同。

数据包约 448 MiB，请为下载和解压预留至少 1.1 GiB 空间。程序从固定版本 [reproduction-v1](https://github.com/NayukiChiba/go2locomotion/releases/tag/reproduction-v1) 获取压缩包。它依据 `outputs/runs/reproduction.json` 核对压缩包和每个文件的 SHA-256。缺失的文件会补齐，已存在且内容不同的文件会保留并提示处理。全部 218 个文件通过检查后，再次执行无需联网。

| 位置 | 文件用途 |
| --- | --- |
| `outputs/runs/` | 训练权重、日志、仿真轨迹、摩擦辨识数据与闭环记录 |
| `outputs/course/model/` | 入选策略、归一化参数和独立回合记录 |
| `.cache/unitree_go2/` | MuJoCo 回放所需 XML、网格与许可证 |

如需离线安装，先在联网机器下载 [go2-reproduction-v1.zip](https://github.com/NayukiChiba/go2locomotion/releases/download/reproduction-v1/go2-reproduction-v1.zip)，将文件复制到已安装依赖的项目目录，再运行以下命令。

```bash
python main.py download --file go2-reproduction-v1.zip
python main.py verify
```

预期逐回合复核显示历史批次 1,620、主批次 1,440，其中后者含 360 个开发回合和 1,080 个正式回合。之后应显示辨识验证窗口 256,770 个、闭环复核 1,260 回合及入选策略 `progress`。如果提示冻结文件变化，先检查解压目录是否完整、代码版本与索引是否匹配。保留原始清单，重新取回缺失文件。

## 在 Mac 上查看侧推

下载完成后即可回放。用以下命令从侧推后 0.3 秒暂停开始，空格控制播放。

```bash
python main.py play --scene push --at 5.3
```

`play` 按时间还原 10 Hz 的姿态记录，适合观察动作。`smoke` 在独立环境逐控制步推理，适合核对导出策略。两者用途不同。

## 自动安装与平台限制

安装 uv 和 Git 后，在仓库根目录运行下列命令。它也适用于没有预装 Python 3.13 的系统。

```bash
uv run --no-project main.py setup
```

- 安装器先读取 `pyproject.toml` 中的依赖和下载源。默认先用 PyPI，失败后尝试清华镜像。已有 uv 默认索引设置时优先使用该设置。PyTorch 使用官方 CPU 或 CUDA 源，Unitree 使用固定的 Git 提交。更换 PyPI 镜像不能解决 GitHub 或 PyTorch 下载站不可达的问题。
- macOS Apple Silicon 和 Windows x64 使用本地复核环境。当前锁定的 PyTorch 版本不提供 Intel Mac 构建。项目的训练后端依赖 CUDA，不能用 Apple MPS 代替。Windows 用户训练时请使用 Linux 或 Colab。
- Linux x64 的自动安装器读取 `nvidia-smi` 报告的 CUDA 支持上限。达到 12.8 时选择 cu128 并实际分配 CUDA 张量，驱动缺失或版本偏低时只安装复核依赖。仅需本地复核可用 `setup --cpu`。驱动、EGL 和视频导出所需的 FFmpeg 需由操作系统提供。
- GPU 安装后请使用激活环境中的 Python。普通 `uv sync` 和自动同步项目的 `uv run` 会恢复基础依赖。需要重新安装训练依赖时再执行自动安装命令。

## 在 GPU 上训练和评估

选择 [Google Colab](../deployment/colab.md) 或[本地 NVIDIA GPU](../deployment/local-gpu.md)，按对应步骤准备 Python 3.13、Unitree、mjlab、PyTorch 和 RSL-RL。确认 GPU 可用。若使用免费 GPU 且暂时无额度，可先在本地完成数据复核，待 GPU 可用再继续。

```bash
python main.py go2
python main.py train
python main.py eval
```

Linux 仿真自动使用 EGL，单次任务默认分配两个 OpenMP 线程，已有的渲染和线程设置优先。命令行训练默认离线记录。需要在线同步时，按 [SwanLab 登录说明](../deployment/colab/swanlab.md) 配置个人凭据后使用 `train improved --swanlab-mode online`。

默认短训只更新 10 轮。`eval` 不带参数时读取最近一次已完成且保留权重的标准训练。下面是正式的单种子对照。

```bash
python main.py train baseline
python main.py train improved
python main.py eval baseline improved
```

| 简称 | 对应配置 | 训练条件 |
| --- | --- | --- |
| `baseline` | `go2_baseline_formal` | 原始基线 |
| `improved` | `go2_progress` | 基线加陀螺仪漂移与速度奖励 |

两种配置默认使用种子 42、512 个环境、每轮 24 步、500 轮，共 6,144,000 个环境步。每 50 轮和结束时保存检查点，最终编号为 `model_499.pt`。可用 `--seed` 改种子。`eval baseline improved` 取各自最近完成的标准目录，在同一批回合评估。比较前核对打印的路径，确认两次训练的种子和预算一致。

### 手动指定目录与续训

以下是可选示例。自定义输出目录时，评估直接传入权重路径。`--iterations` 表示新增轮数，编号 250 的检查点已完成 251 轮。

```bash
python main.py train improved --output outputs/runs/progress42
python main.py eval outputs/model/progress42/model_499.pt
python main.py train improved --iterations 249 --resume outputs/model/progress42/model_250.pt --output outputs/runs/resumed42
```

## 六组配对实验

从 Git 工作树直接运行。无需历史权重。两次短先导分段验证训练与恢复，正式对照覆盖下列六组的三个种子。

| 结果表中的方法 | 对照条件 |
| --- | --- |
| `baseline` | 原始奖励与传感器 |
| `fixed` | 固定陀螺仪零偏 |
| `drift` | 时变漂移 |
| `reward_only` | 只增加速度奖励 |
| `progress` | 时变漂移与速度奖励 |
| `balance` | 在改进策略上调整角速度奖励 |

```bash
python main.py ablation train
python main.py ablation eval
python main.py ablation verify
python main.py ablation figures
```

默认目录为 `outputs/runs/ablation/raw/`。训练会跳过已通过校验的完整终点，遇到不完整记录会退出。`eval` 使用 86000–86009 评估并汇总 1,080 个回合。检查 `results/summary.csv` 的组别统计和 `effects.csv` 的交互作用。`verify` 从轨迹复算分段误差和恢复时间，`figures` 读取这些表格绘图。已有全部回合时可用 `ablation summarize` 单独重建统计表。

使用新的工作目录时，每条命令追加相同的 `--study <目录>`。已有原始 Drive 日志包时，可先[导入历史终点](../deployment/go2study.md#ablation)。完整复现旧的先导、平滑分支和补充对照见[旧批次运行入口](../deployment/go2study.md#旧批次运行入口)。

## 摩擦辨识与自适应策略 {#adaptive}

默认从消融目录读取 `balance` 与 `progress` 的三种子终点。在同一工作树中接着运行。

```bash
python main.py adaptive collect
python main.py adaptive identify
python main.py adaptive train
python main.py adaptive eval
python main.py adaptive export
python main.py adaptive smoke
```

实验保存在 `outputs/runs/adaptive/`。检查 `gate.json`，历史估计器必须在每个验证种子上优于单帧和常数模型。闭环比较写入 `selection.json`，入选模型与独立验证结果写入 `exported/`。自定义消融目录时，为 `collect`、`eval` 和 `export` 传入相同的 `--source <消融目录>`。自定义辨识目录时，六步都加 `--study <辨识目录>`。

## 已冻结实验的导出与复核

以下命令使用下载后的归档。默认从 `outputs/runs/identification/selection.json` 读取入选策略。`export` 可在 CPU 上执行，`smoke` 需要 GPU 仿真环境。顶部的 `verify` 命令复核整套冻结数据，`ablation verify` 只复算当前消融实验。

```bash
python main.py export
python main.py smoke
python main.py verify
```

冻结后复测只写入 `outputs/course/recheck/model/`。未重新导出时，`smoke` 从 `outputs/course/model/` 读取原模型。核对[独立回合的参考数值](./policy.md#smoke)。`freeze` 面向包含全部历史数据、轨迹和模型的原始归档布局，日常训练无需执行。

## 旧命令迁移

原来在 `study` 后通过协议参数切换的六组实验，现在直接使用 `ablation`。批量评估的子命令从 `batch` 改为 `eval`，同时完成汇总。摩擦辨识、训练和评估统一使用 `adaptive`。旧的五组历史实验仍使用 `study`。原始归档目录和校验清单保持不变。
