"""组装 Go2 训练参数并从公开入口运行实验。"""

import json
import re
import sys
from datetime import UTC, datetime
from functools import partial
from pathlib import Path

from configs import (
    go2_baseline_config,
    go2_training_config,
    load_config,
    paths,
    read_secret,
    swanlab_config,
)
from go2locomotion.application.ports.go2 import TrainingRun
from go2locomotion.application.use_cases.go2 import train_go2
from go2locomotion.domain.go2 import GyroscopeNoise, TrainingPlan
from go2locomotion.infrastructure.go2_preflight import (
    check_training_environment,
)

PRESETS = {"baseline": "go2_baseline_formal", "improved": "go2_progress"}


def run_go2_training(
    *,
    output: Path | None = None,
    resume: Path | None = None,
    experiment: str | None = None,
    device: str | None = None,
    num_envs: int | None = None,
    iterations: int | None = None,
    seed: int | None = None,
    mode: str | None = None,
    action_rate_factor: float | None = None,
    swanlab_mode: str | None = None,
    model_output: Path | None = None,
    checkpoint_backup: Path | None = None,
    estimator: Path | None = None,
) -> None:
    """通过公开接口执行一次 PPO 训练或断点恢复。

    未显式指定的训练参数使用模块配置和选定实验的覆盖值。

    Args:
        output: 新建的分段输出目录，默认按实验名和时间生成。
        resume: 上一分段的检查点，新训练时为空。
        experiment: 实验 YAML 的文件名，省略扩展名。默认读取 default_experiment。
        device: 训练设备。
        num_envs: 并行仿真环境数。
        iterations: 本分段新增的 PPO 更新数。
        seed: 训练随机种子。
        mode: 策略观测的陀螺仪噪声模式。
        action_rate_factor: 默认动作变化惩罚的倍率。
        swanlab_mode: 日志模式，未指定时读取 SwanLab 模块配置。
        estimator: 可选的冻结摩擦估计器。
        checkpoint_backup: 批次训练可选的持久化检查点备份目录。
        model_output: 可选的独立检查点目录。标准日志目录可自动匹配模型目录。
    """
    config = go2_training_config
    if experiment is None:
        experiment = (
            None if config.default_experiment == "" else config.default_experiment
        )
    if experiment is not None:
        if not isinstance(experiment, str) or not re.fullmatch(
            r"[a-z0-9][a-z0-9_]*", experiment
        ):
            raise ValueError(
                "实验配置名只能包含小写字母、数字和下划线，且以字母或数字开头"
            )
        config = load_config(
            "go2_training.yaml",
            paths=paths,
            overlay=paths.experiments_dir / f"{experiment}.yaml",
        )

    if output is None:
        stamp = datetime.now(UTC).strftime("%Y%m%d_%H%M%S_%f")
        output = paths.runs_dir / f"{experiment or 'train'}_{stamp}"
    output = output.expanduser().resolve()
    if model_output is None and output.is_relative_to(paths.runs_dir):
        model_output = paths.model_dir / output.relative_to(paths.runs_dir)
    tracking_mode = (
        swanlab_mode if swanlab_mode is not None else swanlab_config.training_mode
    )
    workspace = swanlab_config.workspace
    if tracking_mode == "offline":
        workspace = workspace or "local"
        print(
            "SwanLab 离线记录，日志保存在",
            output / "swanlab",
            file=sys.stderr,
            flush=True,
        )
    elif tracking_mode == "online":
        print("SwanLab 在线记录，训练前将检查登录状态", file=sys.stderr, flush=True)
    else:
        raise ValueError("SwanLab 训练模式需为 online 或 offline")
    run = TrainingRun(
        plan=TrainingPlan(
            task=go2_baseline_config.task,
            num_envs=config.num_envs if num_envs is None else num_envs,
            iterations=config.iterations if iterations is None else iterations,
            seed=config.seed if seed is None else seed,
            save_interval=config.save_interval,
            expand_at_iteration=config.curriculum.expand_at_iteration,
            action_rate_factor=(
                config.action_rate_factor
                if action_rate_factor is None
                else action_rate_factor
            ),
            progress_weight=config.progress_weight,
            angular_tracking_factor=config.angular_tracking_factor,
            gyroscope=GyroscopeNoise(
                mode=config.mode if mode is None else mode,
                std_rad_s=config.gyroscope.std_rad_s,
                tau_seconds=config.gyroscope.tau_seconds,
            ),
        ),
        device=config.device if device is None else device,
        output=output,
        resume=resume,
        model_output=model_output,
        checkpoint_backup=checkpoint_backup,
    )
    api_key = (
        read_secret("SWANLAB_API_KEY", env_file=paths.env_file)
        if tracking_mode == "online"
        else ""
    )

    if tracking_mode == "online" and not (workspace and api_key):
        raise ValueError(
            "在线记录需要在 .env 中填写 WHU_SWANLAB_WORKSPACE 和 SWANLAB_API_KEY。使用 --swanlab-mode offline 可在本地记录"
        )
    print("检查 Go2 训练环境", file=sys.stderr, flush=True)
    from go2locomotion.infrastructure.go2_training import (
        train_mjlab_go2,
    )
    from go2locomotion.infrastructure.swanlab_tracking import (
        SwanLabTracking,
    )

    check_training_environment(
        run,
        workspace=workspace,
        project=swanlab_config.project,
        swanlab_mode=tracking_mode,
        api_key=api_key,
    )
    tracking = SwanLabTracking(
        workspace=workspace,
        project=swanlab_config.project,
        mode=tracking_mode,
    )
    print("Go2 训练环境检查通过", file=sys.stderr, flush=True)
    result = train_go2(
        run, train=partial(train_mjlab_go2, tracking=tracking, estimator=estimator)
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))
