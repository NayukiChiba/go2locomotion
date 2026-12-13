# go2locomotion

基于 MuJoCo、mjlab 和 PPO 的 Unitree Go2 四足机器人速度跟踪项目。可训练单个策略，批量比较奖励和传感器噪声设置，回放轨迹并导出 TorchScript 模型。

## 快速启动

从仓库根目录用 Bash 运行。训练环境已准备好时，以下命令依次检查仿真、短训 10 轮并评估最近完成的策略。

```bash
export MUJOCO_GL=egl OMP_NUM_THREADS=2
export WHU_SWANLAB_WORKSPACE=local WHU_SWANLAB_TRAINING_MODE=offline
python main.py go2
python main.py train
python main.py eval
```

首次使用请先[安装训练环境](#安装训练环境)。已有权重和轨迹可直接[加载模型与回放](#本地复核与回放)。运行 `python main.py --help` 或 `python main.py ablation --help` 查看参数。

## 安装训练环境

| 环境 | 开始前 | 保存方式 |
| --- | --- | --- |
| [Google Colab](docs/deployment/colab.md) | 选择 GPU 运行时，在远端终端进入 `/content` | 长训前挂载 Drive，按[分段归档说明](docs/deployment/go2study.md#ablation)备份 |
| [本地 NVIDIA GPU](docs/deployment/local-gpu.md) | 在 Linux 上配置 NVIDIA 驱动和 EGL，运行 `nvidia-smi` | 日志和检查点保存在本地 `outputs/` |

两种环境共用下面的安装命令。需要 Git 和 uv，使用 Python 3.13 新建虚拟环境。已有仓库时跳过克隆并进入项目目录。

```bash
git clone https://github.com/NayukiChiba/go2locomotion.git
cd go2locomotion
uv venv --python 3.13
source .venv/bin/activate
printf 'protobuf==6.33.6\n' > /tmp/go2-constraints.txt
uv --no-config pip install --torch-backend cu128 --overrides /tmp/go2-constraints.txt -e . \
  'unitree-rl-mjlab @ git+https://github.com/unitreerobotics/unitree_rl_mjlab.git@f954f6e28d214153a340e43e475853cbcc16df88' \
  mjlab==1.6.0 torch==2.9.1 rsl-rl-lib==5.4.2 mujoco==3.11.0 \
  mujoco-warp==3.11.0 warp-lang==1.19.0 matplotlib==3.11.2 swanlab==0.10.7
export MUJOCO_GL=egl OMP_NUM_THREADS=2
export WHU_SWANLAB_WORKSPACE=local WHU_SWANLAB_TRAINING_MODE=offline
python main.py go2
python main.py train --experiment go2_gpu_smoke
```

最后一条命令只用两个环境做一轮 GPU 检查。新终端需重新激活虚拟环境并设置上述环境变量。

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

## 本地复核与回放

在完整实验归档的解压目录执行。Git 仓库只含代码、配置、图表和汇总，缺少原始轨迹与权重时无法执行完整复核。

```bash
shasum -a 256 -c SHA256SUMS
uv sync --extra course --extra play
source .venv/bin/activate
python main.py --help
python main.py verify
```

读取导出的策略，检查 47 维输入和 12 维输出。

```bash
python - <<'PY'
import torch
actor = torch.jit.load("model/actor.jit", map_location="cpu").eval()
with torch.inference_mode():
    print(actor(torch.zeros(1, 47)).shape)
PY
```

首次回放先[安装 Go2 模型资产](docs/deployment/go2study.md#新环境准备)。Mac 可直接播放已有姿态，空格暂停或继续，关闭窗口退出。

```bash
python main.py play
python main.py play --scene flat
python main.py play --scene push --at 5.3
python main.py play --scene slope --method baseline --seed 42
```

### 复测归档策略

在完整实验归档中，`export` 在 CPU 上重新导出入选模型，`smoke` 使用 GPU 运行独立仿真回合。复测结果写入 `outputs/course/recheck/model/`，保留冻结文件。新训练的自适应实验使用上面的 `adaptive export` 和 `adaptive smoke`。

```bash
python main.py export
python main.py smoke
```

[运行与复现](docs/project/reproduction.md) · [模型输入输出](docs/project/policy.md) · [完整项目文档](docs/project/index.md) · [第三方来源与许可](THIRD_PARTY_NOTICES.md)
