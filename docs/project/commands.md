# 命令速查与单次运行

以下命令从仓库根目录运行。除了首次安装，示例均假设已经激活 `.venv`。不知道一个选项放在哪里时，把 `--help` 放到对应的**最后一级命令**后面。`-h` 等效。

```bash
python main.py --help
python main.py train --help
python main.py ablation --help
python main.py ablation eval --help
```

不带命令的 `python main.py` 只显示帮助。参数解析失败退出码为 2。常见的依赖缺失、文件缺失和配置错误退出码为 1。训练时看终端和日志里的实际路径，避免复用了另一批实验的结果。

## 按目标找命令 {#map}

表中省略公共前缀 `python main.py`。点击命令可以查看前置条件、默认值、示例与写入位置。

| 我想做什么 | 命令 | 最低条件 |
| --- | --- | --- |
| 安装依赖，判断能否训练 | [setup](#setup) | uv，GPU 安装还需要 Git |
| 补齐论文实验的数据 | [download](#download) | 首次联网或本地 ZIP |
| 检查仿真器能否重置和执行动作 | [go2](#go2) | 完整仿真环境 |
| 短训、训练基线、训练改进策略、续训 | [train](#train) | 训练环境 |
| 对指定的一个或多个终点重新仿真 | [eval / evaluate](#eval) | CUDA 与检查点 |
| 在窗口中观察已记录的运动 | [play](#play) | 桌面、模型资产和轨迹 |
| 逐步复算已发布的实验 | [verify](#verify) | CPU 与完整数据 |
| 导出或在独立回合上比对入选策略 | [export / smoke](#export) | 导出用 CPU，仿真比对用 GPU |
| 首次生成完整实验的冻结清单 | [freeze](#freeze) | 完整原始实验布局 |
| 批量训练并比较六种方法 | [ablation 的 7 个阶段](./batch-commands.md#ablation) | 训练、仿真需 GPU |
| 采集摩擦数据、辨识、训练和比较 | [adaptive 的 6 个阶段](./batch-commands.md#adaptive) | 消融终点与 GPU |
| 复查早期实验、平滑分支和补充对照 | [study 的 10 个阶段](./batch-commands.md#study) | 视阶段而定 |

**容易混淆的三个动作**。`eval` 会让策略重新做动作，生成一批测试回合。`verify` 读取已完成的记录重新算分。`play` 在本地按保存的姿态播放，不重新调用策略。刚下载数据时通常只需要后两项。

## setup · 安装与检查 {#setup}

```bash
uv run --no-project main.py setup
```

`--no-project` 属于 uv，让安装器在项目依赖尚未就绪时先运行。已有 Python 3.9 或更新版本时也可以执行 `python main.py setup`。程序读取 `pyproject.toml`，准备 Python 3.13 和项目的 `.venv`，检查平台、驱动、依赖导入和可用设备。

- **默认**根据平台和 NVIDIA 驱动选择本地复核或 CUDA 训练依赖。只有 Linux x64 满足驱动条件时才选择训练组合。已通过安装检查仍需用 [go2](#go2) 测试真实仿真。
- **`--cpu`** 强制选择本地复核环境，适合没有 GPU 或暂时只读数据的机器。直接 `uv sync` 也能安装复核、回放和开发依赖。两者都可能将已有训练环境切回 CPU 依赖。
- **激活环境**。macOS、Linux 用 `source .venv/bin/activate`，Windows PowerShell 用 `.\.venv\Scripts\Activate.ps1`。GPU 环境激活后用 `python main.py …`，避免运行时自动同步回基础依赖。

[平台、软件源与限制](./reproduction.md#自动安装与平台限制)说明驱动检查、镜像回退以及无桌面环境的处理方式。

## download · 安装实验文件 {#download}

```bash
python main.py download
```

从 [reproduction-v1](https://github.com/NayukiChiba/go2locomotion/releases/tag/reproduction-v1) 下载约 448 MiB 的压缩包，安装 200 个实验文件和 18 个回放资产。清单为 `outputs/runs/reproduction.json`。临时目录位于仓库内，请预留至少 1.1 GiB。

唯一选项 `--file <ZIP 路径>` 从手动下载的同版本 ZIP 安装。例如在断网机器的项目根目录放好原包后运行下面的命令。

```bash
python main.py download --file go2-reproduction-v1.zip
```

先检查本地同名文件。相同则保留，缺失才补齐，有差异会报出冲突路径并停止。只差一个文件也需要完整 ZIP，已有全部文件时无需联网。下载完成后先核对包大小、SHA-256、文件列表和待安装文件摘要。缺少模型时可重跑本命令。若文件冲突，先备份并移走冲突文件，或使用独立检出。**下载成功只代表清单文件就绪**，下一步运行 [verify](#verify) 核对实验。

## go2 · 检查仿真接口 {#go2}

```bash
python main.py go2
python main.py go2 --audit --output go2-check.json
python main.py go2 --checkpoint outputs/course/model/model_499.pt
```

默认用 `Unitree-GO2-Flat`、`cuda:0`、种子 42，重置两个环境并执行五个零动作控制步。检查 Actor 观测形状 `[2, 47]`、Critic 观测 `[2, 74]`、动作 `[2, 12]`。用权重时还应检查动作是否有限。这里没有 PPO 参数更新。

| 选项 | 含义与限制 |
| --- | --- |
| `--device <设备>` | 覆盖 `configs/go2_baseline.yaml` 的仿真设备，如 `cuda:1`。指定设备不会安装对应驱动 |
| `--checkpoint <文件>` | 用本项目的标准策略检查点执行控制步，省略时输入零动作。示例的文件来自 `download` |
| `--audit` | 在 JSON 中加入速度指令、相邻动作差及奖励分项，适合检查符号和步长缩放 |
| `--output <文件>` | 同时把终端 JSON 保存到指定文件。父目录必须存在，同名文件会被改写 |

## train · 训练一个策略 {#train}

```bash
python main.py train
python main.py train baseline
python main.py train improved
```

这三行是**三个独立任务**。第一行默认短训 10 轮，使用 64 个并行环境。后两行默认各训练 500 轮，512 个环境，种子 42。`baseline` 对应 `go2_baseline_formal`，`improved` 对应 `go2_progress`，在基线上同时引入时变零偏和速度奖励。按目的选择一行。仅需验证一次更新可用 `python main.py train --experiment go2_gpu_smoke`。

### 参数和覆盖顺序 {#train-options}

| 参数 | 默认或来源 | 作用 |
| --- | --- | --- |
| `baseline` 或 `improved` | 可选的位置参数 | 两种正式配置的简称。与 `--experiment` 互斥 |
| `--experiment <名称>` | `default_experiment` 默认空 | 读取 `configs/experiments/<名称>.yaml`。不带路径和扩展名，允许小写字母、数字、下划线，首位不能为下划线 |
| `--device <设备>` | `cuda:0` | 选择仿真和训练的设备 |
| `--num-envs <整数>` | 短训 64，正式 512 | 同时仿真的环境数，必须大于零。减小它会减少每轮交互步数 |
| `--iterations <整数>` | 短训 10，正式 500 | 本段新增 PPO 更新轮数，必须大于零。续训时从上次进度累加 |
| `--seed <整数>` | 42 | 控制单次训练的随机种子。与评估噪声种子分开 |
| `--mode baseline / fixed / drift` | 取实验配置 | 分别表示保留原白噪声、叠加回合固定零偏、叠加时变零偏。只改变陀螺仪设置，奖励配置保持原值 |
| `--action-rate-factor <浮点数>` | 1.0 | 对动作变化惩罚乘以正的有限倍率。0.5 会把权重从 −0.05 调到 −0.025 |
| `--output <目录>` | `outputs/runs/<配置名或train>_<UTC时间>` | 新建这一段的运行目录，用于 `run.json` 与日志。每次都用新目录 |
| `--model-output <目录>` | 根据运行目录推导 | 单独指定模型目录。默认在 `outputs/runs/` 下的相对路径会映射到 `outputs/model/`。运行目录在标准根目录外且未指定时模型随运行保存 |
| `--resume <文件>` | 默认从头训练 | 加载本项目检查点、优化器和累计进度。使用相同的策略结构与训练条件 |
| `--swanlab-mode offline / online` | 命令行默认 offline | 在线模式先核验工作空间与密钥。离线日志保存在运行目录的 `swanlab/`。显式选项优先于 `WHU_SWANLAB_TRAINING_MODE` |

模块默认值、实验配置、`.env`、进程环境和命令行的优先级依次增加。详见[全部配置文件](./architecture.md#配置来源)。Linux 仿真通常使用 EGL，单次任务默认 2 个 OpenMP 线程，已有设置优先，启动提示会打印实际值。

### 完整训练和断点恢复 {#resume}

下面是两种替代路径。完整训练可直接跑完第一条。只有需要从中间检查点另开分段时才用第二条。

```bash
python main.py train improved --seed 42 --output outputs/runs/progress42
python main.py train improved --resume outputs/model/progress42/model_250.pt --iterations 249 --output outputs/runs/resumed42
```

编号从 0 开始，`model_250.pt` 已完成 251 轮，恢复后再做 249 轮达到第 500 轮。用 `run.json` 核对 `completed`、`completed_iterations`、`cumulative_env_steps`、`resume` 与 `checkpoint`。理论步数为累计轮数 × 并行环境数 × 24。重新创建仿真器后，不保证采样序列与从未中断的训练相同。

## eval · 单次或配对评估 {#eval}

`evaluate` 是同一命令的别名。需要完整仿真环境和 47 维策略对应的 `.pt`、`run.json`。自适应策略有额外输入和历史更新逻辑，请用 [adaptive eval](./batch-commands.md#adaptive-eval)。

```bash
python main.py eval
python main.py eval baseline improved
python main.py eval outputs/model/progress42/model_499.pt --seed 86000 --output outputs/runs/eval42
```

| 输入 | 选取规则 |
| --- | --- |
| 不传检查点 | 按 `outputs/runs/*/run.json` 的修改时间从新到旧，取首个已完成且能在对应标准模型目录找到终点的运行，可能是短训 |
| `baseline`、`improved` | 按标准配置名称和自动生成的时间戳筛选，各取最近完成的一份。不会主动替你对齐训练种子和预算 |
| 一个或多个 `.pt` 路径 | 逐个解析权重。优先读取同目录 `run.json`，其次从标准模型目录映射回日志目录。自定义目录时建议明确指定路径 |
| `--seed <非负整数>` | 首个评估种子，默认 84000。连续使用 10 个编号。与六组正式测试对齐时使用 86000 |
| `--output <新目录>` | 默认 `outputs/runs/eval_<UTC时间>`。即使已有目录为空也会拒绝写入 |

每份权重跑 3 个场景 × 2 种传感器条件 × 10 个回合，共 60 回合。终端打印选中的模型和目录，输出 `episodes.csv`、`level.npz` 与 `slope.npz`。对比前核对训练种子、终点编号与 SHA-256。单次 `eval` 不会在六组消融目录生成统计表。

## play · 原生窗口回放 {#play}

```bash
python main.py play
python main.py play --scene slope --method baseline --seed 43 --sensor clean
python main.py play --scene push --method reward_only --seed 44 --at 7.9
```

默认播放已发布六组实验中的 `progress42`、侧推场景、附加漂移条件。**空格**暂停或继续，拖动旋转视角，滚轮缩放，关闭窗口退出。macOS 自动切换到同一虚拟环境的 `mjpython`。无桌面的远程终端不能直接打开窗口。

| 参数 | 可选值与含义 |
| --- | --- |
| `--method` | `baseline`、`fixed`、`drift`、`reward_only`、`progress`、`balance`。这里用结果表方法名，训练简称 `improved` 对应 `progress` |
| `--seed` | 训练种子。已发布数据有 42、43、44。每组只保留首个测试种子 86000 的姿态 |
| `--scene` | `flat` 平地、`push` 侧推、`slope` 上坡 |
| `--sensor` | `clean` 保留原白噪声，`drift` 在其上叠加时变零偏 |
| `--at <秒>` | 取最接近的 0.1 秒采样帧并暂停。范围为 0 ≤ t < 20。不传时从头循环 |

查看[逐帧图解](./evidence.md#viewer)了解如何从 10 Hz 姿态回到 50 Hz 记录。`play` 只读取配置中指定的、有校验清单的批次，单次训练后不会自动展示新策略。批次关键帧和视频用 [ablation replay](./batch-commands.md#ablation-replay)。

## verify · 只读复核 {#verify}

```bash
python main.py verify
```

没有附加参数。先校验冻结索引与源码修订，再复算历史 1,620 回合、主批次 1,440 回合（其中 360 个开发回合）、256,770 个辨识验证窗口和 1,260 个闭环回合，并复查策略选择、训练记录和导出模型。预期入选方法为 `progress`。无须训练 GPU。

若提示冻结文件变化，先根据路径区分源码修订与实验文件。使用匹配的代码版本和数据包，在独立工作树复核，保留原索引。若只想复算新训练出的轨迹，使用 [ablation verify](./batch-commands.md#ablation-verify)。

## export 与 smoke · 两种一致性检查 {#export}

```bash
python main.py export
python main.py smoke
```

两个命令均不带参数。输入是归档中的 `outputs/runs/identification/selection.json` 和入选种子 42 的 `model_499.pt`。自己完成的辨识批次使用 [adaptive export 和 adaptive smoke](./batch-commands.md#adaptive-export)。

- **`export`** 在 CPU 上导出带归一化器的 TorchScript 策略。用 32 组输入比较原始网络与重新加载的 JIT，绝对容差 10⁻⁵。输出 `actor.jit`、`policy.json`、权重与运行清单。自适应模型另有历史估计器及统计量。
- **`smoke`** 在 GPU 的独立平地仿真中，用导出策略动作驱动环境，每步与 RSL-RL 参考动作比较。输出 `smoke.npy` 和 `smoke.json`，核对最大绝对差和回合是否完成。参见[实测结果](./policy.md#smoke)。

归档首次冻结前写入 `outputs/course/model/`。冻结后复测写入 `outputs/course/recheck/model/`，原件不变。尚未重新导出时，`smoke` 读取原件，结果仍写入复测目录。

## freeze · 首次冻结 {#freeze}

```bash
python main.py freeze
```

无附加参数。仅用于具备全部历史实验、辨识记录、模型和图表的归档布局。只有全部检查通过且索引尚不存在时，才创建 `outputs/runs/identification/freeze.json`。已有索引时只校验，不更新旧摘要。该命令不会把任意训练目录打包、上传或设为默认模型。下载已有实验只需 `verify`。
