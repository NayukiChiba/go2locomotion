# Go2 速度跟踪实验

在仓库根目录运行。训练、评估和渲染需要 Linux、CUDA、EGL、FFmpeg 与 Python 3.13。使用全新的虚拟环境，沿用[项目的 Colab 配置](./colab/robot-training.md)。本次 T4 的安装命令如下。

```bash
uv venv --python 3.13 /content/env
source /content/env/bin/activate
echo protobuf==6.33.6 > /content/go2-constraints.txt
uv --no-config pip install --python /content/env/bin/python --torch-backend cu128 \
  --overrides /content/go2-constraints.txt -e . \
  'unitree-rl-mjlab @ git+https://github.com/unitreerobotics/unitree_rl_mjlab.git@f954f6e28d214153a340e43e475853cbcc16df88' \
  mjlab==1.6.0 torch==2.9.1 rsl-rl-lib==5.4.2 mujoco==3.11.0 \
  mujoco-warp==3.11.0 warp-lang==1.19.0 matplotlib==3.11.2 swanlab==0.10.7
```

要复现 12 月 12 日的旧批次，运行 `python main.py study run`，依次执行传感器审计、训练、评估、统计、绘图和回放。默认工作目录为 `outputs/runs/go2study/raw/`，主实验与补充试验分别写入 `results/` 和 `holdout/`。使用独立空目录复跑。训练阶段会跳过有完整清单和权重的训练，遇到不完整记录则退出。批量评估复用已通过检查的回合表，单次评估要求新目录。重跑前请保留原始目录以免混合不同版本。实验默认写入离线 SwanLab 和 TensorBoard，项目密钥无需上传到 Colab。

## 在 Mac 上回放主批次轨迹 {#play}

在已经准备好模型和轨迹的项目目录运行 `uv run --extra play python main.py play`。已激活带 `play` 依赖的虚拟环境时，可直接运行 `python main.py play`。macOS 启动器会自动切换到同一环境的 `mjpython`。默认播放侧推测试，20 秒后循环。按空格暂停或继续，鼠标拖动旋转视角，滚轮缩放，关闭窗口结束。

```bash
python main.py play --scene flat
python main.py play --scene push --at 5.3
python main.py play --scene slope --method baseline --seed 42 --sensor drift
```

`--at` 以秒为单位，从最接近的已存帧暂停开始。默认参数见 `configs/go2_study.yaml` 的 `play`。每种工况只保存首个评估种子 86000 的姿态，间隔 0.1 秒。回放直接加载 MuJoCo 的 `qpos`，按记录时间更新模型。画面中的地面材质、光照、视角是本地展示设置。这里不执行策略推理，重新运行策略请使用 [eval](#single-eval)。

### 新环境准备

本机已有的模型和归档可以直接复用。新环境在仓库根目录执行以下命令，准备 [Unitree 的 Go2 XML 和网格](https://github.com/unitreerobotics/unitree_rl_mjlab/tree/f954f6e28d214153a340e43e475853cbcc16df88/src/assets/robots/unitree_go2)，来源仓库采用 Apache-2.0 许可。

```bash
uv sync --extra play
git init .cache/unitree
git -C .cache/unitree sparse-checkout set src/assets/robots/unitree_go2
git -C .cache/unitree fetch --depth=1 --filter=blob:none https://github.com/unitreerobotics/unitree_rl_mjlab.git f954f6e28d214153a340e43e475853cbcc16df88
git -C .cache/unitree checkout --detach FETCH_HEAD
mkdir -p .cache/unitree_go2
cp -R .cache/unitree/src/assets/robots/unitree_go2/xmls .cache/unitree_go2/
cp .cache/unitree/LICENSE .cache/unitree_go2/
```

从 Drive 的 `MyDrive/go2locomotion/outputs/go2study-m3-20261213-01/main42/` 取回 `episodes.csv`、`level.npz`、`slope.npz`，放入 `outputs/runs/go2study-m3-20261213-01/raw/main42/`。种子 43、44 分别使用 `main43`、`main44`。原始轨迹和模型资产在本地保留，Git 中的 `SHA256SUMS` 用于校验归档。程序按清单核验所选文件并检查回合与关节顺序。

## 六组配对复核 {#ablation}

在 Colab 先[挂载 Drive](./colab/mount-drive.md)。本地 GPU 直接按[六组配对实验](../project/reproduction.md#六组配对实验)操作。以下命令在同一 Bash 会话执行。

```bash
export MUJOCO_GL=egl WHU_SWANLAB_WORKSPACE=local WHU_SWANLAB_TRAINING_MODE=offline
base=/content/drive/MyDrive/go2locomotion/outputs
archive="$base/ablation-$(date +%Y%m%d-%H%M%S)"
```

如有原始 Drive 归档，可在训练前执行下面这一步。它使用仓库中的校验清单核对五组共 15 份终点、清单和压缩日志并提取日志。没有归档就跳过。

```bash
python main.py ablation prepare --reference "$base/go2study-20261212-121328"
```

训练时仅补齐缺失组。新工作树从头训练六组，导入后仅新增速度奖励单项组和先导分段。

```bash
python main.py ablation train --archive "$archive"
python main.py ablation eval --archive "$archive"
python main.py ablation verify
python main.py ablation figures
python main.py ablation replay
```

默认工作目录为 `outputs/runs/ablation/raw/`。换目录时为每一步传入相同的 `--study <目录>`。

- `eval` 为三个种子写入 `main42`、`main43`、`main44`，每组 360 个回合。它核对训练环境、权重哈希和回合矩阵并生成 `results/` 统计表。只重建表格可用 `ablation summarize`。
- `verify` 复算分段误差与恢复时间。`figures` 使用 Matplotlib 绘图。`replay` 在 GPU 环境重建关键帧。
- `--archive` 分别备份训练和评估文件。离开运行时前另存并核验 `results/`、版本和源码记录。

### 中断恢复

检查 Drive 的模型文件与同名校验记录。以种子 42 最后完整的 `model_250.pt` 为例，零基编号 250 表示已完成 251 轮，余下 249 轮。恢复到新目录，保留原始分段和父模型。未通过校验的检查点不可用。

```bash
( cd "$archive/reward_only42" && sha256sum -c model_250.pt.sha256 ) &&
python main.py train --experiment go2_reward_only --seed 42 --iterations 249 \
  --resume "$archive/reward_only42/model_250.pt" --swanlab-mode offline
```

独立续训会保留父模型关系。正式协议要求从头训练的完整清单，无法直接用续训片段代替完整种子。中断后重跑正式对照时使用新的本地和 Drive 目录，复用已核对的完整种子，单独补跑中断的种子。

## 旧批次运行入口

旧版归档中的独立脚本已迁入 `src/go2locomotion/`。当前版本都从仓库根目录启动。下表中的阶段可以独立运行，也可由 `python main.py study run` 串行执行。

| 命令 | 操作 |
| --- | --- |
| `python main.py study audit` | 用恒定传感器输入验证零偏和重置 |
| `python main.py study train` | 训练先导与恢复、主对照、动作平滑分支 |
| `python main.py study batch` | 按训练种子配对评估主对照与平滑分支 |
| `python main.py study balance` | 训练角速度调权组 |
| `python main.py study holdout` | 用新噪声序列评估并汇总补充实验 |
| `python main.py study summarize` | 从已有日志、权重和回合表重新汇总，无需 GPU。补充实验加 `--holdout` |
| `python main.py study figures` | 用 NumPy、Matplotlib 和已归档的逐步轨迹绘图 |
| `python main.py study replay --video` | 用 MuJoCo 渲染关键帧与视频。补充实验加 `--holdout`，可用 `--folder holdout/43` 选择种子 |

用 `--study <目录>` 覆盖 `configs/paths.yaml` 中的 `study_dir`。批量评估和补充评估可传 `--wait` 等待训练完成，传 `--archive <目录>` 将各组评估文件复制到已挂载的 Drive 并校验。训练阶段也可用 `--archive` 备份检查点和日志。`study run` 本身不上传文件，不会自动配置 Drive 或同步 SwanLab。选择全新目录，归档成功后再清理原始数据。

训练预算和正式种子取自 `configs/experiments/go2_baseline_formal.yaml`。评估种子、先导规模、断点编号与轮询间隔在 `configs/go2_study.yaml`。例如 `WHU_GO2_STUDY_POLL_SECONDS` 可覆盖等待秒数。单独评估的 `--seed` 优先。套件按固定的 50 Hz、20 秒、三种子和十回合协议检查旧数据。实验配置改变时应新建批次，避免混合旧记录。

## 单独训练或复核权重 {#single-eval}

`python main.py train` 只训练，`python main.py eval` 只评估。默认评估按 `outputs/runs/<运行名>/run.json` 的修改时间从新到旧查找，选取已完成且在 `outputs/model/<运行名>/` 保留最终权重的第一条记录。评估结果写入新的 `outputs/runs/eval_<时间戳>/`。也可以在 `eval` 后直接列出一份或多份权重，旧命令 `evaluate` 仍可用。

下例显式指定训练和评估目录。

```bash
export MUJOCO_GL=egl WHU_SWANLAB_WORKSPACE=local
python main.py train improved \
  --swanlab-mode offline --output outputs/verify-progress
python main.py eval outputs/verify-progress/model_499.pt \
  --output outputs/verify-progress-evaluation
```

已有权重时只运行第二个命令，替换权重路径即可。需保留训练时的 `run.json`，可与权重同目录，也可放在标准模型目录对应的日志目录下。每个模型共跑 60 个回合。使用官方 Actor 前向与随检查点保存的观测归一化。输入为 47 维，输出为 12 个关节的位置偏移指令，控制频率 50 Hz。[逐维定义和关节顺序](../project/policy.md#observations)。

## 补充对照

首次正式评估的种子 42 显示速度误差下降但转向误差上升，因此补充 `go2_balance`。它只在 `go2_progress` 上将上游 `track_angular_velocity` 权重由 1 提高到 2.5。该项包含偏航跟踪与横滚、俯仰角速度正则。训练预算和种子不变。使用独立的 85000–85009 噪声序列重新比较 baseline、progress 和 balance，单独输出到 `holdout/`，不并入主评估。训练种子、指令与场景相同，因此该试验只检验更换噪声序列后的结果，不能推断未见任务的表现。

## 设计与统计

- 三种原始设置共用 `go2_baseline_formal`，分别选择 `baseline`、`fixed`、`drift`。第四组 `go2_progress` 在 drift 上增加权重 4 的速度项。训练种子 42、43、44，512 环境 × 24 步 × 500 次 PPO 更新，取零基索引 499 的权重。指令范围在第 300 轮后随重置扩展。
- 固定、漂移组均采用 0.10 rad/s 的平稳标准差，漂移相关时间 3 s。仅修改 Actor 角速度。种子 103 供先导训练和断点恢复，102 供传感器审计。每个基线的 `model_250.pt` 分出两支，各续训 50 次，动作变化项分别为 −0.05、−0.025。
- 评估关闭训练时的随机物理扰动和随机初始位姿，保留 Actor 原始均匀白噪声。clean 表示只有白噪声，drift 额外叠加时变角速度零偏。评估种子 84000–84009 确定白噪声、零偏和侧推方向，各组配对。20 秒内每 4 秒切换一次前向指令，依次为 0.4、0.8、0.5、0.6、0.8 m/s。第三、四段偏航指令为 +0.45、−0.40 rad/s，其余为零。横移指令始终为零。
- 三个场景为平地、平地第 5 秒给机身横向速度叠加 ±0.5 m/s、世界正 x 方向上升 4° 的平面。20 秒未提前终止算完成。侧推后 3 秒内满足横向速度绝对值 <0.15 m/s 和倾角 <8° 持续 0.5 秒且完成回合算恢复。恢复时间记至首次满足持续条件的末步，只在成功样本中计算。
- 水平速度 RMSE 用机身系 x、y 速度误差平方和的时间均值开方。偏航角速度与倾角分别计算 RMSE 和 RMS。动作变化为相邻 12 维输出差的 L2 范数均值。对角支撑率只统计恰好一对对角足接地的帧，切换频率为忽略其他接触帧后两对对角支撑之间的切换次数除以有效秒数。失败回合计到终止步，不能单凭误差判优。
- `episodes.csv` 保存逐回合数据，`per_seed.csv` 对同一格内 10 个回合求均值，`summary.csv` 再报告种子均值与样本方差，`paired.csv` 保留逐种子配对差值。成功恢复时间缺失时不填零。训练日志指标和测试 RMSE 定义不同，新增奖励也改变了回报尺度。
- 每个评估目录的 `level.npz` 和 `slope.npz` 按模型、场景、传感器、评估种子顺序保存。trace 末维依次为水平速度平方误差、偏航平方误差、倾角、动作变化、机身 vx、vy、偏航角速度、提前终止、非法接触和四足接触 FL/FR/RL/RR。终止后的自动重置数据排除在统计之外。qpos 每 5 步保留每格首个回合的状态。回放图和视频固定取第一个训练种子、首个漂移回合。

代码基于 [Unitree RL mjlab](https://github.com/unitreerobotics/unitree_rl_mjlab/tree/f954f6e28d214153a340e43e475853cbcc16df88)、[mjlab](https://github.com/mujocolab/mjlab/tree/v1.6.0) 与 [RSL-RL](https://github.com/leggedrobotics/rsl_rl)。完整安装清单与源码版本随实验归档。
