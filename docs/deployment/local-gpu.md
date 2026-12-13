# 本地 NVIDIA GPU

以下步骤适用于有 NVIDIA GPU 的 Linux 工作站。环境与项目的 Colab 训练配置使用相同的 Python 和 CUDA 版 PyTorch。无需 Google Drive 或云端日志账号。正式数据来自 Colab T4，本地复跑的数值可能受显卡、驱动和浮点运算顺序影响。

## 1　检查显卡并取得源码

先准备 Git、uv 和可用的 NVIDIA 驱动。无显示器的仿真使用 EGL，导出回放视频需要 FFmpeg。已有仓库时直接进入根目录。

```bash
nvidia-smi
git clone https://github.com/NayukiChiba/go2locomotion.git
cd go2locomotion
uv venv --python 3.13
source .venv/bin/activate
```

## 2　安装训练依赖

```bash
printf 'protobuf==6.33.6\n' > /tmp/go2-constraints.txt
uv --no-config pip install --torch-backend cu128 --overrides /tmp/go2-constraints.txt -e . \
  'unitree-rl-mjlab @ git+https://github.com/unitreerobotics/unitree_rl_mjlab.git@f954f6e28d214153a340e43e475853cbcc16df88' \
  mjlab==1.6.0 torch==2.9.1 rsl-rl-lib==5.4.2 mujoco==3.11.0 \
  mujoco-warp==3.11.0 warp-lang==1.19.0 matplotlib==3.11.2 swanlab==0.10.7
```

## 3　验证 CUDA 与仿真

每次打开新终端，重新激活环境并设置环境变量。多卡机器可在启动前设置 `CUDA_VISIBLE_DEVICES` 选择显卡。只暴露一张卡时，进程内使用 `cuda:0`。

```bash
source .venv/bin/activate
export MUJOCO_GL=egl OMP_NUM_THREADS=2
export WHU_SWANLAB_WORKSPACE=local WHU_SWANLAB_TRAINING_MODE=offline
python -c 'import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))'
python main.py go2
python main.py train --experiment go2_gpu_smoke
```

第一条项目命令验证环境重置与动作执行，第二条用两个并行环境更新一轮 PPO。若显存不足，先关闭占用显存的其他任务，再用 `--num-envs` 调低并行数试跑。改变并行数会改变训练预算，不能把小规模试跑混入正式对照。

## 4　训练、评估和恢复

```bash
python main.py train --experiment go2_progress --seed 42 --output outputs/runs/local42
python main.py eval outputs/model/local42/model_499.pt --seed 86000 --output outputs/runs/local42-eval
```

日志在 `outputs/runs/local42/`，检查点在 `outputs/model/local42/`。若在第 250 号检查点后中断，从这个检查点恢复还需 249 轮。使用新目录保留原始记录。

```bash
python main.py train --experiment go2_progress --seed 42 --iterations 249 \
  --resume outputs/model/local42/model_250.pt --output outputs/runs/local42-resume
```

继续阅读[批量复现](../project/reproduction.md)或[推理接口](../project/policy.md)。
