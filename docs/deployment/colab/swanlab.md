# 用 SwanLab 记录实验

在 Colab 中，把奖励、损失和评估指标上传到 SwanLab，就能在浏览器查看曲线、比较不同实验。用于复现的 CSV 原始日志、检查点和最终权重继续保存到 [Google Drive](./mount-drive.md)。

## 注册并安装 SDK

1. 在 SwanLab 官网注册并登录，在 **设置 → 常规** 复制 API Key。 [SwanLab 官网](https://swanlab.cn/) · [账号设置](https://swanlab.cn/settings)
2. 打开已有的 SwanLab 私有项目，从形如 `/@工作空间/项目名/quick-start` 的地址记下工作空间和项目名，保留原有大小写。 [SwanLab 快速开始](https://docs.swanlab.cn/guide_cloud/general/quick-start.html)
3. 在 VS Code notebook 中选中 Colab kernel，再运行安装单元格。新建运行时后重新安装。

```python
%pip install -U swanlab python-dotenv pyyaml
```

## 在 Colab 登录

项目名由 `configs/swanlab.yaml` 管理。参考 `.env.example`，在本地 `.env` 或进程环境中提供个人工作空间 `WHU_SWANLAB_WORKSPACE` 和密钥 `SWANLAB_API_KEY`。`configs` 加载工作空间，`read_secret()` 读取密钥，dotenv 文件的位置由 `configs/paths.yaml` 指定。临时切换项目或测试实验名称时可分别设置 `WHU_SWANLAB_PROJECT` 和 `WHU_SWANLAB_CHECK_EXPERIMENT_NAME`。

确认 Colab 已读取项目代码，并把当前工作目录切到远端的仓库根目录，例如用 `%cd /content/code/WHUEmbodiedIntelligence`。在远端的 `.env` 中配置工作空间，修改后重启 kernel。运行时没有读到密钥时，登录单元格会打开隐藏输入框。 [SwanLab 登录 API](https://docs.swanlab.cn/api/py-login.html)

```python
from getpass import getpass

import swanlab

from configs import paths, read_secret, swanlab_config

if not (swanlab_config.workspace and swanlab_config.project):
    raise ValueError(
        "请设置 WHU_SWANLAB_WORKSPACE，并在 configs/swanlab.yaml 中配置项目名"
    )

api_key = read_secret("SWANLAB_API_KEY", env_file=paths.env_file)
if not api_key:
    api_key = getpass("SwanLab API Key: ").strip()
if not api_key:
    raise ValueError("请在 .env 中配置 SWANLAB_API_KEY，或在隐藏输入框中提供密钥")

swanlab.login(api_key=api_key, save=False)
```

如果 VS Code 没弹出可用的隐藏输入框，可以改在网页版 Colab 运行。在左侧 **Secrets** 添加 `SWANLAB_API_KEY` 并授予 notebook 访问权限，在登录单元格里导入 `from google.colab import userdata`，再用 `userdata.get("SWANLAB_API_KEY")` 代替 `getpass(...)`。 [Colab VS Code 扩展的 Secrets 说明](https://github.com/googlecolab/colab-vscode/wiki/Known-Issues-and-Workarounds#userdataget)

### 配置读取报 JSONDecodeError

SwanLab 0.10.6 将 `SWANLAB_PROJECT` 解析为项目配置对象。项目名在 `configs/swanlab.yaml` 中维护，临时覆盖用 `WHU_SWANLAB_PROJECT`。如果从旧版配置迁移，更新本地与 Colab 的 `.env`，清除已导出的旧变量，再重启 notebook kernel。

## 记录 Go2 PPO 正式训练 {#go2-ppo-swanlab}

打开 `notebooks/colab/main.ipynb`。在 Colab 的 **Secrets** 中添加 `WHU_SWANLAB_WORKSPACE` 和 `SWANLAB_API_KEY`，并授予当前 Notebook 访问权限。「准备工作」会在独立 Go2 环境安装 SwanLab，用 Colab SDK 读取 Secrets，再由训练进程继承配置。也可以在远端源码目录的 `.env` 中配置两项。默认使用 `configs/swanlab.yaml` 中的 `training_mode: online`。 [Colab Secrets SDK](https://github.com/googlecolab/colabtools/blob/main/google/colab/userdata.py) · [SwanLab 运行模式](https://docs.swanlab.cn/api/py-init.html)

每次 PPO 训练与续训都建立 SwanLab 实验，同时保存原始 TensorBoard 事件。实验记录 `Train/mean_reward`、`Train/mean_episode_length`、`Loss/surrogate`、`Perf/total_fps` 等实际指标。命令行训练默认只写入本地，使用 `--swanlab-mode online` 开启同步。批量实验固定离线记录。在线模式会在训练前验证密钥和连接，认证失败时退出。认证通过后若云端实验初始化失败，SDK 可退回离线记录。可用 `--swanlab-mode offline` 或 `WHU_SWANLAB_TRAINING_MODE=offline` 显式选择离线记录，联网后同步。

实验的配置页包含本次实际生效的环境配置 `env` 和 PPO 配置 `agent`。云端以结构化参数显示这两份配置，函数和类以限定名称记录。离线模式先将配置写入 SwanLab 日志，同步实验时一并上传。 [SwanLab 实验配置](https://docs.swanlab.cn/guide_cloud/experiment_track/set-experiment-config.html)

实验名由实际任务 ID、算法、训练模式、随机种子和训练阶段组成。例如，Go2 基线首次训练名为 `Unitree-GO2-Flat-PPO-baseline-seed42-train`，从完成 10 次更新的检查点续训时名为 `Unitree-GO2-Flat-PPO-baseline-seed42-resume-from-10`。

每段训练的 `run.json` 记录 SwanLab 实验名、ID、运行模式和相对日志目录，在线时附实验链接。续训创建一个新的实验，指标步数接续原 PPO 更新索引，并在配置和运行记录中保留上段实验 ID。离线日志放在本次训练目录的 `swanlab/` 下，可用下方同步方式上传。 [PPO 训练与续训](./robot-training.md#go2-ppo-smoke)

## 发送几条指标做验证

也可以直接打开 `tests/swanlab/test_swanlab.ipynb`，按顺序运行安装、登录和指标上传单元格。

运行后打开所配置的私有项目，找到 `colab-log-check`（或配置中的实验名称），确认 `train/loss` 曲线上显示第 1–3 步。退出 `with` 时，SDK 会结束实验并处理待同步的日志。 [SwanLab 初始化与续跑 API](https://docs.swanlab.cn/api/py-init.html) · [指标记录 API](https://docs.swanlab.cn/api/py-log.html)

```python
with swanlab.init(
    workspace=swanlab_config.workspace,
    project=swanlab_config.project,
    experiment_name=swanlab_config.check_experiment_name,
    mode="online",
    on_online_error="raise",
    public=False,
) as run:
    for step in range(1, 4):
        run.log({"train/loss": 1.0 / step}, step=step)

    print("SwanLab 实验 ID:", run.id)
```

能看到曲线后，就可以运行 [保存检查点和断点续训示例](./resume-training.md)。正式训练时，在同一个指标下沿用全局训练步数，并用不同的实验名或分组区分基线、改进和消融。

## 暂时无法登录时先离线记录

先在当前 notebook 执行 [Drive 挂载](./mount-drive.md)的单元格，确保 `runs_root` 已指向 Drive，再运行下面的离线示例。`mode="offline"` 可以先记录日志，等账号可用后再上传。 [SwanLab 离线数据上传](https://docs.swanlab.cn/api/cli-swanlab-sync.html)

```python
offline_dir = runs_root / "swanlab-offline"
offline_dir.mkdir(parents=True, exist_ok=True)

with swanlab.init(
    project="colab-offline",
    experiment_name="colab-offline-check",
    mode="offline",
    logdir=str(offline_dir),
) as run:
    run.log({"train/loss": 1.0}, step=1)
```

SwanLab 会打印本次实验在 `swanlab-offline` 下的 `run-...` 目录。记下这条完整路径。需要上传时，先挂载 Drive 并登录 SwanLab，再运行下面的代码，将这次离线实验同步到配置的项目。

```python
swanlab.sync(
    "这里填入 run-... 目录的完整路径",
    settings=swanlab.Settings(
        project=swanlab.Settings.Project(
            workspace=swanlab_config.workspace, name=swanlab_config.project
        ),
    ),
)
```

续训时仍需另外加载 Drive 上的模型检查点。 [同步命令与 Python 用法](https://docs.swanlab.cn/api/cli-swanlab-sync.html)
