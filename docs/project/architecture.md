# 代码结构与配置

项目使用 Python 3.13，命令行入口为 `main.py`。模块按洋葱架构组织。动作和奖励的领域规则可以脱离 GPU 测试，仿真器、文件存储、模型导出和远端日志在外层实现。

## 按职责定位代码

以下路径均相对 `src/go2locomotion/`。

| 层 | 入口文件 | 职责 |
| --- | --- | --- |
| 启动 | `launchers/cli.py`、`launchers/args/` | 解析参数，注册命令，处理 macOS 查看器的主线程启动 |
| 接口 | `api/go2_training.py`、`api/go2_study.py`、`api/go2_play.py` | 读取配置，确定输入输出目录，组装用例与后端 |
| 应用 | `application/use_cases/`、`application/ports/study.py` | 编排单次训练、批量实验和回放，声明用例所需服务 |
| 领域 | `domain/go2.py`、`domain/study.py`、`domain/study_metrics.py`、`domain/adaptation.py` | 定义训练参数、分组、指令、评分和模型选择条件 |
| 基础设施 | `infrastructure/go2_training.py`、`gyroscope.py`、`study/` | 调用 mjlab、RSL-RL 与 MuJoCo，处理零偏、持久化、配对测试与图表 |
| 导出与复核 | `infrastructure/portable.py`、`smoke.py`、`evidence.py`、`verification.py` | 导出确定性策略，核对逐步动作、日志、权重和冻结摘要 |

例如，`train` 经接口层构造单次训练参数，应用用例调度训练后端。`ablation train` 先按协议确定试验序列，再复用同一训练能力。`ablation eval` 在一套测试指令和种子上比较各终点。需要改变恢复判据时，先查 `domain/study_metrics.py`，再更新使用该判据的测试和实验说明。改变判据后的结果应另建批次。

## 配置来源

同一参数按以下顺序覆盖，越靠后优先级越高。

1. `configs/go2_training.yaml` 等模块默认值。
2. `configs/experiments/` 中选定的实验文件。
3. 根目录 `.env`，再到当前进程的环境变量。
4. 命令行显式参数，如 `--seed 43`。

`configs/paths.yaml` 统一定义模型、日志、图表与资产路径，相对路径基于仓库根目录解析。`configs/go2_study.yaml` 保存协议、评估种子、回放批次与摩擦辨识配置。`configs/snapshots/` 用于核对历史运行的实际参数。下次训练修改模块配置或实验文件。凭据只放本地环境。

| 实验名 | 用途 |
| --- | --- |
| 默认空值 | 64 个环境，10 轮短训，检查运行链路 |
| `go2_gpu_smoke` | GPU 快速验证，两个环境、一轮 PPO 更新 |
| `go2_baseline_audit` | 单轮配置审计 |
| `go2_baseline_formal` | 512 个环境、500 轮的正式基线 |
| `go2_reward_only` | 仅增加速度误差减少量奖励 |
| `go2_progress` | 奖励与时变零偏组合 |
| `go2_balance` | 在组合组基础上提高偏航权重 |
| `go2_cpu_smoke` | 在已有完整训练依赖时，用两个 CPU 环境做一轮诊断。基础复核安装不含 mjlab，正式流程仍需 GPU |

单次 `train` 只运行一个种子。`ablation train` 使用正式配置里的种子列表，`adaptive train` 读取辨识设置，`study train` 对应历史实验。

### 从一个选项追到实现

| 修改目标 | 配置或参数 | 实际检查位置 |
| --- | --- | --- |
| 启动时选择依赖组合 | `pyproject.toml` 的项目依赖、uv 源与训练列表 | `main.py` 在导入依赖前分派 setup，`launchers/setup.py` 检查驱动及导入 |
| 下载与本地文件保护 | `outputs/runs/reproduction.json`、`download --file` | `api/download.py` 选择根目录，`infrastructure/reproduction.py` 校验大小、路径与摘要 |
| 切换训练条件 | `configs/go2_training.yaml` 和实验覆盖文件 | `api/go2_training.py` 构造训练计划，`domain/go2.py` 校验倍率、噪声和训练规模 |
| 修改配对矩阵 | `configs/go2_study.yaml`、`domain/study.py` | `api/go2_study.py` 交叉核对预算，`application/use_cases/study.py` 核验清单和配对回合 |
| 查一项指标的来源 | `infrastructure/study/evaluation.py` 写入原始量 | `domain/study_metrics.py` 定义回合评分、分段、恢复和聚合 |
| 检查模型入选原因 | `outputs/runs/identification/selection.json` | `domain/adaptation.py` 的 `identified` 与 `select_policy` 分别决定能否训练和能否入选 |

### 配置问题排查

- **改了 YAML，训练值没有变化**。检查实验覆盖文件、根目录 `.env` 和进程环境。加载器把文件名与嵌套字段大写并用下划线连接，例如 `WHU_GO2_TRAINING_NUM_ENVS` 对应并行数。配置在导入时读取，修改后重开进程。
- **改了快照，下一次运行没有变化**。`configs/snapshots/go2_baseline_audit/` 保留当时框架展开后的环境和算法参数。新实验从模块配置和覆盖文件读取。
- **加了新方法但评估记录不匹配**。方法顺序同时决定评估列、统计配对和回放姿态列。修改分组时一起检查序列化顺序、图例、配对规则与测试。使用新工作目录并保留旧清单。
- **想改发布版本中的数值**。先在独立目录复跑并验证新结果。修改冻结文件后，已发布的哈希和检查点引用将不再匹配。

## 运行产物与版本

标准训练把日志写入 `outputs/runs/<运行名>/`，权重写入 `outputs/model/<运行名>/`。批量研究按协议保存 `raw/<试验名>/` 下的模型和清单。`outputs/figures/<批次>/` 保存由轨迹计算的表格及截图。`outputs/course/model/` 保存入选策略的导出副本。

`outputs/runs/identification/freeze.json` 为最初冻结的文件清单。`source-revision.json` 记录入口、模块源码和项目依赖的差异并绑定原清单摘要。原始轨迹、权重和配置继续按冻结摘要核验。通用 GPU 短训配置仅更改文件名，原始清单可在 `experiments-freeze-20270103` 标签查看。

## 开发验证

在仓库根目录安装依赖后运行以下命令。文档使用 Node.js 22 或更新版本。

```bash
uv sync
source .venv/bin/activate
ruff check .
ruff format --check .
python -m pytest -q
npm --prefix docs ci
npm --prefix docs run docs:build
```

测试覆盖领域规则、命令入口、配置覆盖和实验完整性。涉及真实策略推理的复核步骤见[运行与复现](./reproduction.md)。
