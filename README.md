# go2locomotion

《强化学习与机器人控制》课程四足机器人赛道项目。使用 Unitree Go2 在仿真中训练和评估速度跟踪策略。

## 课程交付与复核

完整匿名包解压后在根目录操作。先打开 `reports/final.pdf`，附录列出每张图与实验的对应关系。独立 PNG 在 `figures/`，入选模型和验证记录在 `model/`。`outputs/` 保留原始相对路径，供程序直接复算。公开 Git 仓库仅保留源码、配置、汇总、图表和哈希，大模型及原始轨迹从课程包或 Drive 取得。

### Mac 或 CPU 复核

```bash
uv sync --extra course --extra play
source .venv/bin/activate
python main.py verify
python main.py play --at 5.3
```

`verify` 逐列复算原始回合并检查冻结清单。解压后还可执行 `shasum -a 256 -c SHA256SUMS` 核对整个交付包。回放使用项目文档中的 Unitree 模型资产，桌面窗口只用于回放。下列示例在项目根目录直接加载导出的策略，零向量只检查接口，不用于控制机器人。

```python
import json
from pathlib import Path

import torch

model = Path("outputs/course/model")
policy = torch.jit.load(str(model / "actor.jit"), map_location="cpu").eval()
width = json.loads((model / "policy.json").read_text())["input"]
with torch.no_grad():
    print(policy(torch.zeros(1, width)).shape)
```

Actor 输入是标准化前的 float32。0–2 为三轴角速度，3–5 为机身系重力方向，6–8 为前进、横移与偏航指令，9–10 为相位正弦与余弦，11–22 为相对关节角，23–34 为相对关节速度，35–46 为前一步动作。JIT 内含训练时均值和标准差，分母增加 0.01。自适应消融模型额外读取索引 47 的摩擦预测，代码见 `infrastructure/study/history.py`。12 维输出按左前、右前、左后、右后各髋、大腿、膝排列。目标为默认角加 0.25 倍输出再减编码器偏差，保留物理限位，不额外裁剪。详细默认角和噪声见终稿表 1。

### Colab T4 训练和独立回合

在空目录检出项目或解压交付包，安装 uv 后从根目录运行。使用离线 SwanLab，无需 API Key。Unitree 与日志工具的 protobuf 约束按已验证环境统一。

```bash
uv venv --python 3.13
source .venv/bin/activate
printf 'protobuf==6.33.6\n' > /tmp/go2-constraints.txt
uv --no-config pip install --torch-backend cu128 --overrides /tmp/go2-constraints.txt -e . \
  'unitree-rl-mjlab @ git+https://github.com/unitreerobotics/unitree_rl_mjlab.git@f954f6e28d214153a340e43e475853cbcc16df88' \
  mjlab==1.6.0 torch==2.9.1 rsl-rl-lib==5.4.2 mujoco==3.11.0 mujoco-warp==3.11.0 warp-lang==1.19.0 matplotlib==3.11.2 swanlab==0.10.7
export MUJOCO_GL=egl OMP_NUM_THREADS=2 WHU_SWANLAB_WORKSPACE=local WHU_SWANLAB_TRAINING_MODE=offline
python main.py smoke
```

`smoke` 使用包内权重，在独立平地白噪声回合 89000 逐步比较 RSL-RL 与导出动作，容差 1e-5。输出保存在 `outputs/course/model/`。重新实测和导出请在解压副本中运行，保留冻结原件。

### 独立重训

单份正式基线使用 `python main.py train --experiment go2_baseline_formal`，单份组合策略使用 `python main.py train --experiment go2_progress`，评估使用 `python main.py eval`。完整批次复现见 [批量协议](docs/deployment/go2study.md)。已提供六组终点时，以下命令从同一组 balance 策略重新采集。请在新工作树中运行，保留 `outputs/runs/go2study-m3-20261213-01/raw/` 中的 balance 与 progress 三种子目录。默认独立目录为 `outputs/runs/identification`，已有批次时各步传相同的 `--study` 新路径。

```bash
python main.py study collect
python main.py study identify
python main.py study train --protocol adaptive
python main.py study batch --protocol adaptive
python main.py export
python main.py smoke
```

辨识不通过时训练会拒绝继续。训练阶段可用 `--archive` 指向 Drive，保存每 50 轮和末次检查点。训练预算、辨识超参数和种子分别在 `configs/experiments/go2_balance.yaml` 与 `configs/go2_study.yaml`。训练试验的中断与恢复记录、离线日志和回合表分目录保存。跨设备重训可能产生数值差异。用 `python main.py freeze` 首次冻结实验，`python main.py verify` 只读复核。原始清单保存在 `outputs/runs/identification/freeze.json`，其同目录的 `source-revision.json` 仅记录后续源码和依赖变更。论文独立编译，见 [课程报告](go2locomotion-reports/README.md)。

## 开发环境

项目使用 Python 3.13。在仓库根目录运行 `uv run -m main --help`，uv 会安装项目并启动命令行。在配置好 Unitree/mjlab 和 PyTorch 的训练环境中，运行 `uv run -m main go2` 验证 Go2 基线。 [版本与依赖配置](pyproject.toml) · [环境安装与验收](docs/deployment/colab/robot-training.md)

## 训练和评估

在已配置仿真依赖、CUDA 和 SwanLab 的环境中，按需单独运行以下命令。

```bash
python main.py train  # 按配置训练，自动创建日志和模型目录
python main.py eval   # 评估最近一次已完成且保留权重的标准训练
```

VS Code 安装 Python Debugger 后，在“运行和调试”中选择“Go2 训练”或“Go2 评估”，按 F5 执行所选任务。使用当前 Python 解释器，不会自动连接 Colab。

默认训练 10 次 PPO 更新。要固定使用某个实验，在 [go2_training.yaml](configs/go2_training.yaml) 中设置 `default_experiment`，例如 `go2_baseline_audit` 只更新一次。[切换实验](docs/deployment/colab/robot-training.md#experiment-configs) · [指定评估权重](docs/deployment/go2study.md)

每次执行 `python main.py train` 都会先验证设备、输出和 SwanLab 配置。部署时也可单独运行 `uv run --no-sync tests/server/check_train_environment.py`，额外执行几步 Go2 仿真。

## 本地可视化

在已准备好回放素材的环境运行 `python main.py play`，或在 VS Code 中启动“Go2 可视化 (play)”。默认循环播放主方案 `progress42` 的侧推回合。空格暂停或继续，关闭窗口结束。Mac 只需 MuJoCo 和已有姿态记录，无需 CUDA 或重新训练。

[首次配置与场景切换](docs/deployment/go2study.md#play) · [原生窗口截图](outputs/figures/go2study-m3-20261213-01/viewer/) · [截图与权重索引](outputs/figures/go2study-m3-20261213-01/viewer/frames.csv)

## Go2 对照实验

[训练、评估和回放命令](docs/deployment/go2study.md) · [三种子实验记录](docs/plan/go2study.md) · [结果和图表](outputs/figures/go2study-20261212-121328/)

在已安装仿真依赖的 T4 环境下运行 `python main.py study run`，可复现基线、传感器零偏、速度奖励、角速度调权和动作惩罚消融。单独训练可选择 `go2_baseline_formal`、`go2_reward_only`、`go2_progress` 或 `go2_balance`。

[M3 主实验结论](docs/plan/m3-experiments.md#next) · [六组图表](outputs/figures/go2study-m3-20261213-01/results/) · [运行索引](outputs/runs/go2study-m3-20261213-01/swanlab.csv)

[M3 六组复核](docs/deployment/go2study.md#m3) 使用独立协议。`python main.py study train --protocol m3` 执行速度奖励单项的先导、恢复和三种子训练。准备好另外五组的历史终点后，用 `python main.py study batch --protocol m3` 进行配对评估。

[实验时间线和归档说明](docs/plan/go2study.md#archive) · [运行与模型索引](outputs/runs/go2study-20261212-121328/swanlab.csv)。在普通开发环境中运行 `uv run pytest -q tests/test_study.py tests/test_study_archive.py tests/test_m3.py`，无需 GPU 或云端凭据。

## 云端算力安排

机器人仿真和强化学习训练的算力需求较高，因此本项目使用云端 GPU。

- **Google Colab** 用于日常调试，包括验证环境、排查代码问题和短时试跑。
- **Kaggle Notebooks** 用于提交耗时较长的后台训练任务。本地电脑关机后，训练仍由 Kaggle 运行，训练时间受平台会话时长和 GPU 配额限制。

## 项目文档

[阅读课程文档](docs/requirements/index.md)

文档源码位于 `docs/`，使用 VitePress。安装 Node.js 22 或更高版本后，从仓库根目录运行以下命令启动本地预览。

```bash
cd docs
npm ci
npm run docs:dev
```

在 `docs/` 下运行 `npm run docs:build` 构建文档，运行 `npm run docs:preview` 预览构建结果。
