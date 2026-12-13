# 批量实验命令

要看已有实验的最终结果，请从 [download 和 verify](./commands.md#download) 开始。需要重新生成训练与评估结果时，再选择下表中的实验。三个入口各有自己的工作目录。

| 入口 | 研究问题 | 默认工作目录 |
| --- | --- | --- |
| [ablation](#ablation) | 奖励、漂移、角速度调权各起什么作用 | `outputs/runs/ablation/raw/` |
| [adaptive](#adaptive) | 估计足端摩擦能否改善闭环控制 | `outputs/runs/adaptive/` |
| [study](#study) | 如何复现早期主对照、平滑分支和补充对照 | `outputs/runs/go2study/raw/` |

## 参数放在哪里 {#options}

批量命令格式为 `python main.py 组名 阶段 [该阶段选项]`。例如 `python main.py ablation eval --help`。每一阶段单独调用，不记忆上一次终端参数。除下表标出的用法外，其余阶段不接受该选项。

| 选项 | 可用阶段 | 语义与默认行为 |
| --- | --- | --- |
| `--study <目录>` | 全部 | 替换当前实验工作目录。直接指向包含各运行子目录的根，程序不会再自动追加 `raw`。后续各步要传入同一路径 |
| `--reference <目录>` | `ablation prepare` | 五组历史归档的原始文件所在目录。省略时查找配置指定的历史批次 `raw/` |
| `--source <目录>` | `adaptive collect`、`adaptive eval`、`adaptive export` | 消融实验的模型来源。默认 `outputs/runs/ablation/raw/`。与当前辨识结果的 `--study` 分开 |
| `--wait` | `ablation eval`、`study batch`、`study holdout` | 默认不等。启用后每 30 秒检查下一份训练清单是否完成，无固定超时。只等待训练记录，不会代替你启动训练 |
| `--archive <目录>` | `ablation train/eval`、`adaptive train`、`study train/batch/holdout` | 默认只写本地。指定后额外备份该阶段的训练或评估文件。按[挂载指南](../deployment/colab/mount-drive.md)先准备好 Drive，归档目录与工作目录不能互相包含 |
| `--holdout` | `study summarize/verify/replay` | 切换到早期的独立补充序列。默认处理早期主对照。`study holdout` 自己就使用补充序列 |
| `--folder <分组>` | `ablation replay`、`study replay` | 指定 `main42`、`main43`、`main44` 等分组，默认首组。补充对照配合 `--holdout` 使用 `holdout/42` 等名称 |
| `--video` | 两个 `replay` | 默认只生成关键帧，加此开关还输出 MP4，需要 FFmpeg |

`--study` 是整个批次的位置，`train --output` 是单次训练分段的位置。批量训练会把同一次运行的清单和模型放在一起，例如 `raw/progress42/run.json`、`raw/progress42/model_499.pt`，同级另有 `raw/progress42.log`。单次训练默认将日志与模型分开。

## ablation · 六组消融 {#ablation}

从空目录开始时，按下面四步执行。需要有 Git 工作树来记录提交版本。安装器完成后先运行 [go2](./commands.md#go2) 检查仿真器。

```bash
python main.py ablation train
python main.py ablation eval
python main.py ablation verify
python main.py ablation figures
```

### ablation prepare · 可选的五组导入 {#ablation-prepare}

```bash
python main.py ablation prepare --reference /content/drive/MyDrive/go2locomotion/outputs/go2study-20261212-121328
```

只在已有**原始历史归档**时执行。以 `baseline42` 为例，源目录应有 `baseline42/run.json`、`baseline42/model_499.pt` 和 `baseline42.tar.gz`，压缩包内需有 `baseline42.log`。使用仓库保存的历史批次 `SHA256SUMS` 核对文件，提取日志，再检查预算、恢复来源和逐轮记录。

导入 baseline、fixed、drift、progress、balance 各三个种子。不能把工作目录设成源目录或其父子目录。公开下载包提供的是复核所需的已解压记录，缺少导入所需的原始压缩日志。重训可以直接跳过这一步。

### ablation train · 生成训练终点 {#ablation-train}

```bash
python main.py ablation train
```

先用种子 103、64 个环境完成 `pilot-reward_only` 的 6 轮训练和 `resume-reward_only` 的 4 轮恢复，再按种子 42、43、44 遍历[六组矩阵](./protocol.md#groups)。导入成功时只需增加三个 `reward_only` 正式终点。空目录将训练全部 18 个终点。每份正式权重独立训练 500 轮，先导和恢复不计入这一预算。

有清单时校验训练配置、累计步数、预期检查点等，合格则复用。已有不完整目录会报错，不自动续训部分完成的正式组。遇到失败先读同名 `.log`。运行中断时请保留原始目录并按[断点说明](../deployment/go2study.md#中断恢复)处理。`--archive` 备份已写完的检查点、摘要、清单和日志。

### ablation eval · 模拟并汇总 {#ablation-eval}

```bash
python main.py ablation eval
```

每个训练种子把六份权重放在相同场景下比较，分别写到 `main42/`、`main43/`、`main44/`。每个目录 360 回合，包含 `episodes.csv`、`level.npz`、`slope.npz`。缺少回合表时触发仿真，已有表时先检查权重摘要、种子、回合完整性以及指标合法性。更换模型或测试设置请另建批次。

同时生成 `results/` 下的训练索引、逐轮数据、回合表、各训练种子均值、组间配对差和交互效应。`--wait` 可让评估进程等训练，`--archive` 备份各评估组。汇总和图表另行保留。

### ablation summarize · 从已有记录重建统计表 {#ablation-summarize}

```bash
python main.py ablation summarize
```

需要完整的训练清单、权重、逐轮日志和三组回合表。无需 GPU，不会补跑缺失回合。检查训练环境版本、预算、权重唯一性及记录配对后，重写 `results/` 中的 `runs.csv`、`training.csv`、`episodes.csv`、`per_seed.csv`、`summary.csv`、`paired.csv` 和 `effects.csv`。在 `ablation eval` 已通过时可省略此步。

### ablation verify · 从原始轨迹复算 {#ablation-verify}

```bash
python main.py ablation verify
```

从 `.npz` 取回 50 Hz 仿真记录，按权重、场景、观测条件和评估种子与回合表对齐，核对有效步数、终止类型与各指标。数值比较使用绝对容差 5×10⁻⁷、相对容差 10⁻⁶。完整六组会写出 5,400 条 `results/segments.csv` 和 360 条 `results/recoveries.csv`。与只读的顶层 `verify` 不同，这一步会写表。

### ablation figures · 生成对照图 {#ablation-figures}

```bash
python main.py ablation figures
```

使用 Matplotlib 非交互后端。需要上述汇总表、分段复算表和原始轨迹。输出 `training.png`、`comparison.png`、`tracking.png`、`paired.png`、`segments.png`、`recovery.png`。没有训练 GPU 也可执行。缺少 `segments.csv` 时先跑 `ablation verify`。图表解读见[六组结果](./results.md#comparison)。

### ablation replay · 批量渲染 {#ablation-replay}

```bash
python main.py ablation replay --folder main43 --video
```

需要完整仿真与渲染环境。读取分组中的姿态，比较第一种和最后一种方法在漂移条件下的运动。六组矩阵的首尾是 baseline 和 balance。输出 `results/frames.png`，选配 `results/replay.mp4`。同一目录多次渲染会用同名文件，切换种子前保存需要的版本。只想看某一个方法的本地动画时用 [play](./commands.md#play)。

## adaptive · 摩擦辨识与闭环 {#adaptive}

以下步骤默认使用刚训练好的六组实验。`--study` 改变辨识目录时要在六步中保持一致。除导出外，下面的执行路径都需要 CUDA。已有 `freeze.json` 的辨识目录拒绝重新采集、辨识、训练或评估。

### adaptive collect · 采集配对轨迹 {#adaptive-collect}

```bash
python main.py adaptive collect
```

从消融目录读取 `balance42` 到 `balance44` 的终点。在平地上改变摩擦，固定侧推时刻和随机流。生成 `samples.npz` 与 `collection.json`，共 540 条轨迹。后者记录来源权重、接触抽查和采集元数据。已有采样文件时请使用新的辨识目录。

### adaptive identify · 拟合与独立验证 {#adaptive-identify}

```bash
python main.py adaptive identify
```

读取采集文件，按完整轨迹划分拟合、早停与独立验证数据。比较常数、单帧模型和一秒历史模型，保存 `epochs.csv`、`errors.csv`、`validation.npz`、`estimator.pt` 和 `gate.json`。检查 `passed`。每个独立验证种子的历史模型 MAE 必须严格低于两个对照。已有门槛文件时不会重新拟合。

### adaptive train · 冻结估计器并训练策略 {#adaptive-train}

```bash
python main.py adaptive train
```

核验估计器、误差表摘要并重新检查门槛。先完成 6 轮先导与 4 轮恢复，再训练 `adaptive42`、`adaptive43`、`adaptive44`。正式策略从头训练，Actor 改为 48 维，Critic 保持 74 维。检查每段轮数、种子、终点与估计器摘要。`--archive` 可备份该阶段的文件。

### adaptive eval · 比较并选型 {#adaptive-eval}

```bash
python main.py adaptive eval
```

读取消融目录中的 `balance`、`progress` 和当前目录中的三份自适应权重。先做 540 个固定摩擦回合，再做 720 个多场景回合。输出 `friction.npz`、`level.npz`、`slope.npz`、`comparison.csv`、`statistics.csv`、`selection.json`。已有选择记录时不重复写入。参见[入选条件与实际决策](./adaptation.md#decision)。

### adaptive export 与 adaptive smoke · 核对新策略 {#adaptive-export}

```bash
python main.py adaptive export
python main.py adaptive smoke
```

导出阶段读取当前辨识实验的 `selection.json`。入选 `progress` 时回到 `--source` 读取 `progress42`，入选 `adaptive` 时读取同一辨识目录的 `adaptive42`。新实验写入 `exported/`，然后用独立控制回合对比 JIT 与原策略。顶层 `export` 和 `smoke` 则默认处理发布归档。

### 自定义目录示例 {#custom}

下例从已经完成的消融目录 `outputs/runs/trial-a/raw` 开始。请将它替换为实际数据路径。这里的 `--source` 始终指向旧策略，`--study` 始终指向新实验。

```bash
python main.py adaptive collect --source outputs/runs/trial-a/raw --study outputs/runs/id-a
python main.py adaptive identify --study outputs/runs/id-a
python main.py adaptive train --study outputs/runs/id-a
python main.py adaptive eval --source outputs/runs/trial-a/raw --study outputs/runs/id-a
python main.py adaptive export --source outputs/runs/trial-a/raw --study outputs/runs/id-a
python main.py adaptive smoke --study outputs/runs/id-a
```

## study · 早期对照与补充实验 {#study}

早期协议包含固定零偏、时变零偏、动作变化惩罚和角速度调权实验。只复现主论文的六组矩阵时可直接使用 [ablation](#ablation)。下表列出该组全部十个命令。每一行前面加 `python main.py`。

| 命令 | 输入、动作与结果 |
| --- | --- |
| `study run` | 顺序执行 audit、train、batch、balance、holdout、summarize、figures，再分别生成主对照和补充组的视频。需要完整训练、渲染环境与 FFmpeg，不包含逐步 verify |
| `study audit` | 以种子 102 检查固定零偏、时变过程、局部重置以及 Actor 与 Critic 的隔离，生成 `noise.csv`、`noise.json` |
| `study train` | 训练四组主对照、fixed 和 drift 的先导与续训、三种子各两条平滑分支。每对分支从同一个基线 250 号检查点继续 50 轮，比较倍率 1 和 0.5。可用 `--archive` |
| `study batch` | 以 84000–84009 评估 `main42/43/44` 各 4 份终点，以及 `smooth` 下的 6 份分支。共 1,080 回合。先写各组回合表，用 summarize 另行汇总。可用 `--wait` 和 `--archive` |
| `study balance` | 额外训练三个角速度奖励倍率 2.5 的策略。该命令自身没有 `--archive` 选项 |
| `study holdout` | 使用 85000–85009 的新序列重新测试 baseline、progress、balance。写入 `holdout/42` 等分组并汇总 540 回合。可用 `--wait` 和 `--archive` |
| `study summarize` | 从日志和回合表重建 `results/`，使用 `--holdout` 切换至 `holdout/`。不会新开仿真 |
| `study verify` | 从原始轨迹重建分段和恢复记录。`--holdout` 复查补充对照 |
| `study figures` | 从主对照、噪声审计文件与已有补充表生成图。需要补充恢复图时先做 `study verify --holdout` |
| `study replay` | 将首个漂移回合渲染为对照图。支持 `--folder`、`--holdout`、`--video`，输出到 `results/` 或 `holdout/` |

已有早期批次的工作副本时，可分别核查两套回合。没有这些数据时，不要将新六组目录当作早期目录。

```bash
python main.py study summarize
python main.py study verify
python main.py study summarize --holdout
python main.py study verify --holdout
python main.py study figures
python main.py study replay --holdout --folder holdout/42 --video
```

训练的 22 个主分段加 3 个调权分段共 25 段，含先导、恢复和平滑分支合计 95,877,120 个环境步。历史评估共 1,620 回合。不可把它们与[独立六组实验](./protocol.md#cohorts)直接相加作为同一个测试集。
