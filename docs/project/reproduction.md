# 运行与复现

以下命令从项目根目录执行。Mac 可以复核数据、加载策略和回放轨迹。正式仿真、策略重训和独立控制回合使用 Linux、CUDA 与 EGL。已完成的正式实验使用 Google Colab T4。

## 先判断手上有哪些文件

| 材料 | 可以做什么 | 还需什么 |
| --- | --- | --- |
| Git 仓库 | 查看图表、检查实现、运行单元测试 | 复算逐帧指标需要完整轨迹，推理需要权重 |
| 解压后的完整实验归档 | 校验文件、复算指标、加载已导出的策略 | 原生回放需安装 Go2 模型资产，运行控制回合需 GPU |
| 新的训练环境 | 从头训练、评估自己的策略 | 安装固定版本依赖，设置独立日志和权重目录 |

## 在 CPU 上核对实验结果

在刚解压的实验归档根目录运行。第一步比对压缩包内清单，后续步骤使用项目的实验校验逻辑。

```bash
shasum -a 256 -c SHA256SUMS
uv sync --extra course --extra play
source .venv/bin/activate
python main.py verify
```

预期逐回合复核显示历史批次 1,620、主批次 1,440，其中后者含 360 个开发回合和 1,080 个正式回合。之后应显示辨识验证窗口 256,770 个、闭环复核 1,260 回合及入选策略 `progress`。如果提示冻结文件变化，先检查解压目录是否完整、代码版本与索引是否匹配。保留原始清单，重新取回缺失文件。

## 在 Mac 上查看侧推

按[首次准备模型资产](../deployment/go2study.md#新环境准备)安装 XML 和网格。完整包已有轨迹，无需再次从 Drive 下载。用以下命令从侧推后 0.3 秒暂停开始，空格控制播放。

```bash
python main.py play --scene push --at 5.3
```

`play` 按时间还原 10 Hz 的姿态记录，适合观察动作。`smoke` 在独立环境逐控制步推理，适合核对导出策略。两者用途不同。

## 在 GPU 上训练和评估

选择 [Google Colab](../deployment/colab.md) 或[本地 NVIDIA GPU](../deployment/local-gpu.md)，按对应步骤准备 Python 3.13、Unitree、mjlab、PyTorch 和 RSL-RL。确认 GPU 可用。若使用免费 GPU 且暂时无额度，可先在本地完成数据复核，待 GPU 可用再继续。

```bash
export MUJOCO_GL=egl OMP_NUM_THREADS=2
export WHU_SWANLAB_WORKSPACE=local WHU_SWANLAB_TRAINING_MODE=offline
python main.py go2
python main.py train
python main.py eval
```

默认训练只更新 10 轮。`eval` 自动取最近一次已完成且保留权重的标准训练。正式对照建议显式指定检查点，避免把短训或另一实验的输出当成目标模型。

```bash
python main.py train --experiment go2_baseline_formal --seed 42
python main.py eval
python main.py train --experiment go2_progress --seed 42
python main.py eval
```

每次使用 512 个环境，每轮 24 步，共 500 轮，即每个正式策略 6,144,000 个环境步。每 50 轮和结束时保存检查点，最终编号为 `model_499.pt`。单次训练只覆盖一个种子。复现完整的三种子消融请继续使用批量协议。

## 六组配对实验

历史协议使用 `python main.py study run`。主批次从历史归档导入五组各三个训练终点，额外训练 `reward_only` 的三个终点，再对全部六组执行新的配对测试。以下命令在 Git 工作树中运行，要求历史目录里有五组原始日志包（`.tar.gz`）、权重和清单。只有解压后的实验归档时，按仓库 README 的六组复现命令复制已提取的日志和权重，跳过 `study prepare`。

```bash
root=outputs/runs/reproduction-m3/raw
python main.py study prepare --protocol m3 --study "$root"
python main.py study train --protocol m3 --study "$root"
python main.py study batch --protocol m3 --study "$root"
python main.py study summarize --protocol m3 --study "$root"
python main.py study verify --protocol m3 --study "$root"
```

缺少历史日志、权重或清单时，先按[归档导入与分段续训](../deployment/go2study.md#m3)提供原始参考目录。`study verify` 复算所选批次，顶层 `verify` 复核完整冻结实验。SwanLab 离线日志与模型应按同一运行名保留。跨会话续训前先[挂载 Drive](../deployment/colab/mount-drive.md)，把归档目录传给训练和评估阶段的 `--archive`。

## 摩擦辨识与自适应策略 {#adaptive}

以下四步需要 `configs/go2_study.yaml` 的 `play.batch` 对应批次中已有 `balance`、`progress` 的三种子终点。默认从 `outputs/runs/go2study-m3-20261213-01/raw/` 取数据。如使用上一节的新批次，运行 `export WHU_GO2_STUDY_PLAY_BATCH=reproduction-m3`，完成后执行 `unset WHU_GO2_STUDY_PLAY_BATCH`。

```bash
study=outputs/runs/reproduction-identification
python main.py study collect --study "$study"
python main.py study identify --study "$study"
python main.py study train --protocol adaptive --study "$study"
python main.py study batch --protocol adaptive --study "$study"
```

先检查 `gate.json`。历史估计器在每个验证种子上均优于单帧和常数模型后，才能开始自适应训练。最终比较结果写入新目录的 `selection.json`。已冻结的 `outputs/runs/identification/` 拒绝重新采集或覆盖。

## 导出与独立推理

`export` 固定读取默认辨识目录中的 `selection.json` 和对应种子 42 的权重。它不会自动读取上面新建的 `--study` 目录。若要复验已导出模型，请在完整包的工作副本中执行。

```bash
python main.py export
python main.py smoke
```

两步均会写入 `outputs/course/model/`。原始包应单独保存，以便比较[独立回合的参考数值](./policy.md#smoke)。
