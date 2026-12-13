"""用 Unitree Go2 配置和 mjlab PPO 运行单段训练，保留可续训检查点。"""

import hashlib
import importlib
import json
import sys
import time
from contextlib import suppress
from dataclasses import asdict
from importlib.metadata import distribution, version
from pathlib import Path

import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.managers import RewardTermCfg
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.rl.runner import MjlabOnPolicyRunner
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg
from mjlab.utils.torch import configure_torch_backends

from go2locomotion.application.ports.go2 import TrainingRun

from .gyroscope import configure_gyroscope
from .study.storage import FileStudyStore
from .swanlab_tracking import SwanLabLogWriter, SwanLabTracking


def tracking_progress(env: ManagerBasedRlEnv) -> torch.Tensor:
    """用相对于静止时减少的水平速度误差奖励前进，同时惩罚反向和超调。"""
    command = env.command_manager.get_command("twist")[:, :2]
    velocity = env.scene["robot"].data.root_link_lin_vel_b[:, :2]
    reduction = command.norm(dim=1) - (command - velocity).norm(dim=1)
    return reduction.clamp(-1.0, 1.0)


class CheckpointRunner(MjlabOnPolicyRunner):
    """在同一文件系统上完成检查点写入后再替换正式文件。"""

    swanlab_run_id: str | None = None
    model_output: Path | None = None
    backup: Path | None = None
    adaptation: dict | None = None

    def save(self, path: str, infos: dict | None = None) -> None:
        """以原子替换保存上游模型、优化器和课程进度。"""
        if self.swanlab_run_id is not None:
            infos = {**(infos or {}), "swanlab_run_id": self.swanlab_run_id}
        target = Path(path)
        if self.model_output is not None:
            target = self.model_output / target.name
        temporary = target.with_name(target.name + ".partial")
        if self.adaptation is not None:
            infos = {**(infos or {}), "adaptation": self.adaptation}
        super().save(str(temporary), infos)
        temporary.replace(target)
        if self.backup:
            FileStudyStore.backup_checkpoint(target, self.backup)


def _write_manifest(output: Path, manifest: dict) -> None:
    temporary = output / "run.json.partial"
    temporary.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    temporary.replace(output / "run.json")


def train_mjlab_go2(
    run: TrainingRun, *, tracking: SwanLabTracking, estimator: Path | None = None
) -> dict[str, object]:
    """在 mjlab 上执行分段训练和检查点保存。

    Args:
        run: 已经校验的训练计划与运行资源。
        estimator: 冻结估计器及归一化参数。
        tracking: 每段训练使用的 SwanLab 实验记录配置。

    Returns:
        配置、硬件和实际完成步数。
    """
    plan = run.plan
    device = torch.device(run.device)

    configure_torch_backends()
    importlib.import_module("src.tasks")
    env_cfg = load_env_cfg(plan.task)
    agent_cfg = load_rl_cfg(plan.task)
    env_cfg.scene.num_envs = plan.num_envs
    env_cfg.seed = plan.seed
    agent_cfg.seed = plan.seed
    agent_cfg.max_iterations = plan.iterations
    agent_cfg.save_interval = plan.save_interval
    agent_cfg.logger = "tensorboard"
    agent_cfg.upload_model = False

    course = env_cfg.curriculum["command_vel"].params["velocity_stages"]
    course[-1]["step"] = plan.expand_at_iteration * agent_cfg.num_steps_per_env
    env_cfg.rewards["action_rate_l2"].weight *= plan.action_rate_factor
    env_cfg.rewards["track_angular_velocity"].weight *= plan.angular_tracking_factor
    if plan.progress_weight:
        env_cfg.rewards["tracking_progress"] = RewardTermCfg(
            func=tracking_progress, weight=plan.progress_weight
        )
    configure_gyroscope(env_cfg, plan.gyroscope, noise_seed=plan.seed)

    model_directory = run.model_output or run.output
    run.output.mkdir(parents=True, exist_ok=False)
    if model_directory != run.output:
        try:
            model_directory.mkdir(parents=True, exist_ok=False)
        except OSError:
            with suppress(OSError):
                run.output.rmdir()
            raise
    env_snapshot = asdict(env_cfg)
    agent_snapshot = asdict(agent_cfg)
    direct_url = distribution("unitree-rl-mjlab").read_text("direct_url.json")
    plan_snapshot = asdict(plan)
    noise_snapshot = plan_snapshot.pop("gyroscope")
    manifest = {
        **plan_snapshot,
        **noise_snapshot,
        "device": run.device,
        "output": str(run.output),
        "model_output": str(model_directory),
        "resume": str(run.resume) if run.resume else None,
        "completed": False,
        "steps_per_env": agent_cfg.num_steps_per_env,
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "python": sys.version.split()[0],
        "cuda": torch.version.cuda,
        "packages": {
            name: version(name)
            for name in (
                "unitree-rl-mjlab",
                "mjlab",
                "torch",
                "rsl-rl-lib",
                "mujoco",
                "mujoco-warp",
                "warp-lang",
            )
        },
        "unitree_source": json.loads(direct_url) if direct_url else {},
    }
    _write_manifest(run.output, manifest)

    initializing = time.perf_counter()
    env = ManagerBasedRlEnv(cfg=env_cfg, device=run.device, render_mode=None)
    try:
        adaptation = None
        if estimator is None:
            wrapped = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
        else:
            from .study.adaptive import AdaptiveWrapper

            adaptation = torch.load(estimator, map_location="cpu", weights_only=True)
            adaptation.setdefault(
                "window",
                json.loads((estimator.parent / "gate.json").read_text())["warmup"] + 1,
            )
            adaptation["digest"] = hashlib.sha256(estimator.read_bytes()).hexdigest()
            manifest.update(
                actor_dim=48, critic_dim=74, estimator_sha256=adaptation["digest"]
            )
            wrapped = AdaptiveWrapper(env, agent_cfg.clip_actions, adaptation)
        runner = CheckpointRunner(
            wrapped, asdict(agent_cfg), str(run.output), run.device
        )
        runner.adaptation = adaptation
        runner.model_output = model_directory
        runner.backup = run.checkpoint_backup
        checkpoint_info = None
        if run.resume is not None:
            checkpoint_info = runner.load(str(run.resume), map_location=run.device)
            if (
                adaptation
                and checkpoint_info["adaptation"]["digest"] != adaptation["digest"]
            ):
                raise ValueError("续训估计器不同")
            # RSL-RL saves a zero-based index for the last completed update.
            runner.current_learning_iteration += 1
        start_iteration = runner.current_learning_iteration
        start_steps = env.common_step_counter * plan.num_envs
        parent_run_id = (checkpoint_info or {}).get("swanlab_run_id")
        phase = "train" if run.resume is None else f"resume-from-{start_iteration}"
        experiment_name = (
            f"{plan.task}-PPO-{plan.gyroscope.mode}-seed{plan.seed}-{phase}"
        )
        if plan.progress_weight:
            experiment_name += f"-progress{plan.progress_weight:g}"
        if plan.angular_tracking_factor != 1:
            experiment_name += f"-angular{plan.angular_tracking_factor:g}"
        metrics_config = {
            **plan_snapshot,
            **noise_snapshot,
            "env": env_snapshot,
            "agent": agent_snapshot,
            "start_iteration": start_iteration,
            "start_env_steps": start_steps,
            "parent_run_id": parent_run_id,
        }
        with tracking.start(
            run.output, name=experiment_name, config=metrics_config
        ) as experiment:
            runner.swanlab_run_id = experiment.id
            runner.cfg["logger"] = {
                "class_name": f"{SwanLabLogWriter.__module__}:{SwanLabLogWriter.__name__}",
                "experiment": experiment,
            }
            manifest["swanlab"] = {
                "id": experiment.id,
                "name": experiment.name,
                "mode": experiment.mode,
                "directory": str(Path(experiment.dir).relative_to(run.output)),
                "url": experiment.url if experiment.mode == "online" else None,
                "parent_run_id": parent_run_id,
            }
            _write_manifest(run.output, manifest)
            started = time.perf_counter()
            try:
                runner.learn(plan.iterations, init_at_random_ep_len=True)
            finally:
                if isinstance(runner.logger.writer, SwanLabLogWriter):
                    runner.logger.writer.stop()
            training_seconds = time.perf_counter() - started
        if adaptation:
            error, reference, n = wrapped.stats.tolist()
            if not n:
                raise ValueError("历史窗口无有效样本")
            manifest["estimation"] = dict(
                mae=error / n, mean_mae=reference / n, n=int(n)
            )
        end_steps = env.common_step_counter * plan.num_envs
        checkpoint = model_directory / f"model_{runner.current_learning_iteration}.pt"
        manifest.update(
            completed=True,
            start_iteration=start_iteration,
            completed_iterations=runner.current_learning_iteration + 1,
            start_env_steps=start_steps,
            cumulative_env_steps=end_steps,
            initialization_seconds=started - initializing,
            training_seconds=training_seconds,
            checkpoint=str(checkpoint),
        )
        _write_manifest(run.output, manifest)
    finally:
        env.close()
    return manifest
