# Colab 环境部署

在本地 VS Code 编辑代码，用 Colab 的 GPU 进行调试和正式训练。SwanLab 用来查看训练曲线和比较实验，Google Drive 用来保存原始日志、训练检查点和导出的权重。Colab 的运行时可能回收，新的会话需要重新挂载 Drive、准备代码和安装依赖。 [Colab 资源与存储说明](https://research.google.com/colaboratory/faq.html)

下面可以先跑一个很小的 PyTorch 实验，验证从 VS Code 到云端、再从 Drive 恢复的完整流程。正式运行使用 MuJoCo、mjlab 和 RSL-RL，按[固定版本安装步骤](./go2study.md)准备环境。

## 直接启动 Go2

进入已连接 GPU 的 Colab 终端。源码已在远端时可跳过克隆。确认 `nvidia-smi` 能列出显卡，再安装[固定的训练依赖](./go2study.md)。使用离线日志可跳过账号登录。

```bash
nvidia-smi
cd /content
git clone https://github.com/NayukiChiba/go2locomotion.git
cd go2locomotion
```

完成依赖安装后，在同一终端运行以下命令。

```bash
source /content/env/bin/activate
export MUJOCO_GL=egl OMP_NUM_THREADS=2
export WHU_SWANLAB_WORKSPACE=local WHU_SWANLAB_TRAINING_MODE=offline
python main.py go2
python main.py train --experiment go2_gpu_smoke
python main.py train --experiment go2_progress --seed 42
python main.py eval
```

`/content` 随运行时回收。正式长训前先挂载 Drive，按[批量归档示例](./go2study.md#m3)保存检查点，或用下方 Notebook 的分段训练流程。

## Notebook 与持久化

1. [在 VS Code 连接 Colab GPU](./colab/connect-gpu.md)，选择 GPU 并验证 notebook 在远端执行。
2. [挂载 Google Drive](./colab/mount-drive.md)，设置日志、检查点和权重的保存位置。
3. [用 SwanLab 记录实验](./colab/swanlab.md)，配置凭据并验证日志上传。
4. [跑通保存和断点续训](./colab/resume-training.md)，先训练 5 步，再换一个运行时恢复到第 10 步。
5. [接入正式机器人训练](./colab/robot-training.md)，把检查点与续训流程接到选定的仿真框架。
