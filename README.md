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

首次使用请先[安装训练环境](#安装训练环境)。已有权重和轨迹可直接[加载模型与回放](#本地复核与回放)。运行 `python main.py --help` 或 `python main.py study --help` 查看参数。

## 安装训练环境

| 环境 | 开始前 | 保存方式 |
| --- | --- | --- |
| [Google Colab](docs/deployment/colab.md) | 选择 GPU 运行时，在远端终端进入 `/content` | 长训前挂载 Drive，按[分段归档说明](docs/deployment/go2study.md#m3)备份 |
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

## 训练与评估

默认先短训 10 轮，`eval` 自动选择最近完成并保留权重的标准训练。

```bash
python main.py train
python main.py eval
```

正式对照使用相同种子和预算。指定日志目录后，标准权重写入 `outputs/model/` 下的同名目录。重复运行请换用新的目录名。

```bash
python main.py train --experiment go2_baseline_formal --seed 42 --output outputs/runs/base42
python main.py train --experiment go2_progress --seed 42 --output outputs/runs/progress42
python main.py eval outputs/model/base42/model_499.pt outputs/model/progress42/model_499.pt \
  --seed 86000 --output outputs/runs/eval42
```

从第 250 号检查点继续训练至 500 轮，`--iterations` 表示新增轮数。

```bash
python main.py train --experiment go2_progress --seed 42 --iterations 249 \
  --resume outputs/model/progress42/model_250.pt --output outputs/runs/resumed42
```

## 批量复现实验

`train` 运行一个训练任务。`study train` 按协议调度多次训练。批量训练需要在 Git 工作树中记录版本。复跑历史协议可单独运行 `python main.py study run --protocol legacy`，渲染视频需要 FFmpeg。

### 六组对照与消融

使用完整实验归档已解压的五组终点与日志，在 GPU 工作树中另建批次。将 `src` 改为实验归档内主批次的实际目录。若权重和日志已在当前工作树对应位置，直接使用下列命令。刚完成旧协议训练时也可将 `src` 设为 `outputs/runs/go2study/raw`。

```bash
src=outputs/runs/go2study-m3-20261213-01/raw
root=outputs/runs/reproduction-m3/raw
mkdir -p "$root"
for run in {baseline,fixed,drift,progress,balance}{42,43,44}; do
  cp -R "$src/$run" "$src/$run.log" "$root/"
done
python main.py study train --protocol m3 --study "$root"
python main.py study batch --protocol m3 --study "$root"
python main.py study summarize --protocol m3 --study "$root"
python main.py study verify --protocol m3 --study "$root"
python main.py study figures --protocol m3 --study "$root"
```

只有原始 Drive 归档时，按[导入步骤](docs/deployment/go2study.md#m3)使用 `study prepare` 代替复制。该命令需要原始 `.tar.gz` 日志包。

### 摩擦辨识与闭环验证

接续上一节的新批次运行。若直接使用实验归档自带的主批次，跳过第一行并确保未设置 `WHU_GO2_STUDY_PLAY_BATCH`。四步必须使用同一个新目录。

```bash
export WHU_GO2_STUDY_PLAY_BATCH=reproduction-m3
study=outputs/runs/reproduction-identification
python main.py study collect --study "$study"
python main.py study identify --study "$study"
python main.py study train --protocol adaptive --study "$study"
python main.py study batch --protocol adaptive --study "$study"
unset WHU_GO2_STUDY_PLAY_BATCH
```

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

## 导出与独立推理

在完整实验归档的工作副本中运行。`export` 固定读取 `outputs/runs/identification/selection.json` 和入选权重，不会自动读取上面的新实验目录。`smoke` 在独立仿真回合中逐步比较原策略和导出策略。两步都会写入 `outputs/course/model/`，请保留原始包。

```bash
python main.py export
python main.py smoke
```

首次冻结完整实验使用 `python main.py freeze`。已有冻结索引时，用 `python main.py verify` 复核。

[运行与复现](docs/project/reproduction.md) · [模型输入输出](docs/project/policy.md) · [完整项目文档](docs/project/index.md) · [第三方来源与许可](THIRD_PARTY_NOTICES.md)
