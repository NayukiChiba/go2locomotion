"""组合 Go2 对照实验的配置、存储、训练与评估后端。"""

import json
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from time import sleep

from configs import go2_study_config as config
from configs import load_config, paths
from go2locomotion.application.ports.study import StudyServices
from go2locomotion.application.use_cases.study import (
    evaluate_models,
    prepare_reference,
    run_study,
)
from go2locomotion.domain.study import EPISODES, StudyPlan, Trial
from go2locomotion.infrastructure.study.runtime import run_worker
from go2locomotion.infrastructure.study.storage import FileStudyStore, latest_checkpoint

from .go2_training import PRESETS, run_go2_training


def _plan(protocol: str | None = None) -> StudyPlan:
    protocol = protocol or config.protocol
    formal = load_config(
        "go2_training.yaml",
        paths=paths,
        overlay=paths.experiments_dir / "go2_baseline_formal.yaml",
    )
    progress = load_config(
        "go2_training.yaml",
        paths=paths,
        overlay=paths.experiments_dir / "go2_progress.yaml",
    )
    balance = load_config(
        "go2_training.yaml",
        paths=paths,
        overlay=paths.experiments_dir / "go2_balance.yaml",
    )
    if (
        progress.progress_weight != balance.progress_weight
        or progress.angular_tracking_factor != 1
    ):
        raise ValueError("速度与角速度对照组应仅改变角速度奖励倍率")
    if protocol == "ablation":
        reward = load_config(
            "go2_training.yaml",
            paths=paths,
            overlay=paths.experiments_dir / "go2_reward_only.yaml",
        )
        if (
            reward.mode != "baseline"
            or reward.progress_weight != progress.progress_weight
            or reward.angular_tracking_factor != 1
            or reward.action_rate_factor != 1
            or reward.curriculum.expand_at_iteration
            != formal.curriculum.expand_at_iteration
            or any(
                getattr(reward, key) != getattr(formal, key)
                for key in ("iterations", "seeds", "num_envs", "save_interval")
            )
            or abs(config.m3_evaluation_seed - config.evaluation_seed) < EPISODES
        ):
            raise ValueError("请检查消融实验单项奖励、训练预算和独立评估种子")
    return StudyPlan(
        protocol=protocol,
        progress_weight=progress.progress_weight,
        angular_tracking_factor=balance.angular_tracking_factor,
        seeds=formal.seeds,
        num_envs=formal.num_envs,
        iterations=formal.iterations,
        save_interval=formal.save_interval,
        expand_at_iteration=formal.curriculum.expand_at_iteration,
        evaluation_seed=config.m3_evaluation_seed
        if protocol == "ablation"
        else config.evaluation_seed,
        holdout_seed=config.holdout_seed,
        audit_seed=config.audit_seed,
        pilot_seed=config.pilot_seed,
        pilot_envs=config.pilot_envs,
        pilot_iterations=config.pilot_iterations,
        resume_iterations=config.resume_iterations,
        branch_checkpoint=config.branch_checkpoint,
        branch_iterations=config.branch_iterations,
    )


def _evaluate(checkpoints: tuple[Path, ...], output: Path, seed: int) -> None:
    from go2locomotion.infrastructure.study.evaluation import evaluate

    evaluate(
        checkpoints, output, seed, runs_dir=paths.runs_dir, model_dir=paths.model_dir
    )


def _audit(root: Path, seed: int) -> None:
    from go2locomotion.infrastructure.study.noise import audit_noise

    audit_noise(root, seed)


def _render(root: Path, folder: str, video: bool, seed: int) -> None:
    from go2locomotion.infrastructure.study.replay import render

    render(root, folder, video, seed)


def _plot(root: Path, plan: StudyPlan) -> None:
    from go2locomotion.infrastructure.study.figures import plot_study

    plot_study(root, plan)


def _train(root: Path, trial: Trial, *, archive: Path | None = None) -> None:
    output = root / trial.name
    if output.exists():
        raise FileExistsError(f"{output} 缺少完整训练清单，请检查后重试")
    resume = (
        root / trial.parent[0] / f"model_{trial.parent[1]}.pt" if trial.parent else None
    )
    task = partial(
        run_go2_training,
        experiment=trial.experiment,
        mode=trial.mode,
        seed=trial.seed,
        output=output,
        model_output=output,
        checkpoint_backup=archive / trial.name if archive else None,
        num_envs=trial.num_envs,
        iterations=trial.iterations,
        action_rate_factor=trial.action_rate_factor,
        resume=resume,
        swanlab_mode="offline",
    )
    run_worker(
        task,
        root / (trial.name + ".log"),
        threads=1 if trial.method == "balance" else 2,
    )


def _batch_evaluate(checkpoints: tuple[Path, ...], output: Path, seed: int) -> None:
    run_worker(
        partial(_evaluate, checkpoints, output, seed), output.with_suffix(".eval.txt")
    )


def run_go2_evaluation(
    *,
    checkpoints: list[Path] | None = None,
    output: Path | None = None,
    seed: int | None = None,
) -> None:
    """在同一批场景中比较指定权重。

    Args:
        checkpoints: 策略简称或权重文件列表，默认选取最近完成的标准训练的最终权重。
        output: 新的评估输出目录，默认按时间生成。
        seed: 第一回合的种子，默认使用主评估设置。
    """
    if not checkpoints:
        checkpoints = [latest_checkpoint(paths.runs_dir, paths.model_dir)]
    models = tuple(
        latest_checkpoint(paths.runs_dir, paths.model_dir, experiment=PRESETS[str(p)])
        if str(p) in PRESETS
        else p.expanduser().resolve(strict=True)
        for p in checkpoints
    )
    if output is None:
        stamp = datetime.now(UTC).strftime("%Y%m%d_%H%M%S_%f")
        output = paths.runs_dir / f"eval_{stamp}"
    print("评估权重", *models, flush=True)
    print("评估目录", output, flush=True)
    evaluate_models(
        models,
        output.expanduser().resolve(),
        config.evaluation_seed if seed is None else seed,
        _evaluate,
    )


def run_go2_study(
    *,
    stage: str,
    protocol: str | None = None,
    study: Path | None = None,
    reference: Path | None = None,
    source: Path | None = None,
    wait: bool = False,
    archive: Path | None = None,
    holdout: bool = False,
    folder: str | None = None,
    video: bool = False,
) -> None:
    """运行整套实验，或读取同一布局的已归档数据执行单个阶段。

    Args:
        stage: 要执行的阶段。
        protocol: 实验协议，默认取 go2_study.yaml。
        source: 自适应实验使用的消融模型目录。
        reference: 可选的历史批次原始数据目录。
        study: 实验根目录，默认取 paths.study_dir。
        wait: 是否等待未完成的训练。
        archive: 训练检查点和评估结果的 Drive 归档目录。
        holdout: 在汇总或回放时选用补充对照。
        folder: 回放的分组名。
        video: 是否同时生成视频。
    """
    ablation = paths.runs_dir / "ablation" / "raw"
    if stage in ("train", "run", "balance"):
        print("批量训练使用 SwanLab 离线记录，日志随各组训练结果保存", flush=True)
    if protocol == "adaptive":
        from go2locomotion.infrastructure.study.adaptive_files import AdaptiveFiles

        root = (study or paths.runs_dir / "adaptive").expanduser().resolve()
        source = (source or ablation).expanduser().resolve()
        if stage == "export":
            return export_policy(study=root, source=source)
        if stage == "smoke":
            return check_policy(study=root)
        if (root / "freeze.json").exists():
            raise ValueError("实验已冻结，请用 --study 指定新目录")
        if archive:
            archive = archive.expanduser().resolve()
            if archive.is_relative_to(root) or root.is_relative_to(archive):
                raise ValueError("归档目录和实验目录不得重叠")
        if stage == "collect":
            from go2locomotion.infrastructure.study.collection import gather

            return gather(root, source, config.identification)
        if stage == "identify":
            from go2locomotion.infrastructure.study.identification import identify

            return identify(root, config.identification)
        if stage == "train":
            from go2locomotion.application.use_cases.adaptation import train_adaptive

            return train_adaptive(
                root, archive, config, _adaptive_worker, AdaptiveFiles()
            )
        if stage == "batch":
            from go2locomotion.infrastructure.study.comparison import compare

            AdaptiveFiles().approved(root)
            return compare(root, source, config.identification)
        raise ValueError("该阶段不适用于 adaptive")
    plan = _plan(protocol)
    default_root = ablation if plan.protocol == "ablation" else paths.study_dir
    root = (study or default_root).expanduser().resolve()
    if stage == "prepare":
        if plan.protocol != "ablation":
            raise ValueError("只有消融实验支持导入历史权重")
        index = paths.runs_dir / config.m3_reference
        prepare_reference(
            plan,
            FileStudyStore(root),
            (reference or index / "raw").expanduser().resolve(),
            index / "SHA256SUMS",
        )
        return
    if archive is not None:
        archive = archive.expanduser().resolve()
        if archive.is_relative_to(root) or root.is_relative_to(archive):
            raise ValueError("本地批次和归档目录必须分开")
        FileStudyStore.check_archive(archive)
    if config.poll_seconds <= 0:
        raise ValueError("轮询间隔必须为正")

    def replay(label: str, include_video: bool) -> None:
        seed = (
            plan.holdout_seed if label.startswith("holdout/") else plan.evaluation_seed
        )
        run_worker(
            partial(_render, root, label, include_video, seed),
            root / (label + ".replay.txt"),
        )

    services = StudyServices(
        store=FileStudyStore(root),
        train=partial(_train, root, archive=archive),
        evaluate=_batch_evaluate,
        audit=partial(
            run_worker, partial(_audit, root, plan.audit_seed), root / "audit.txt"
        ),
        figures=partial(_plot, root),
        replay=replay,
        wait=partial(sleep, config.poll_seconds),
    )
    run_study(
        stage,
        plan,
        root,
        services,
        wait=wait,
        archive=archive,
        holdout=holdout,
        folder=folder,
        video=video,
    )


def _adaptive_worker(output, seed, envs, iters, resume, estimator, backup):
    task = partial(
        run_go2_training,
        experiment="go2_balance",
        output=output,
        model_output=output,
        num_envs=envs,
        iterations=iters,
        seed=seed,
        resume=resume,
        estimator=estimator,
        checkpoint_backup=backup,
        swanlab_mode="offline",
    )
    run_worker(task, output.with_suffix(".log"))


def _policy_paths(study: Path | None) -> tuple[Path, Path]:
    """按实验目录隔离模型产物，冻结后只向独立目录写入。"""
    default = (paths.runs_dir / "identification").resolve()
    root = default if study is None else study.expanduser().resolve()
    if root != default:
        return root, root / "exported"
    if (root / "freeze.json").is_file():
        return root, paths.output_dir / "course/recheck/model"
    return root, paths.output_dir / "course/model"


def export_policy(*, study: Path | None = None, source: Path | None = None) -> None:
    """从指定辨识实验的选择记录导出策略，默认使用 identification。"""
    from go2locomotion.infrastructure.portable import export_policy as export

    root, destination = _policy_paths(study)
    selection = json.loads((root / "selection.json").read_text())
    selected = selection["selected"]
    if selected not in ("progress", "adaptive") or selection["seed"] != 42:
        raise ValueError("未知的候选模型或种子")
    folder = (
        root
        if selected == "adaptive"
        else (source or paths.runs_dir / config.play.batch / "raw")
    )
    export(folder / f"{selected}42" / "model_499.pt", destination)
    print("导出目录", destination)


def check_policy(*, study: Path | None = None) -> None:
    """在独立环境中比对指定实验的原始策略与导出策略。"""
    from go2locomotion.infrastructure.smoke import smoke

    root, destination = _policy_paths(study)
    model = destination
    if (
        root == (paths.runs_dir / "identification").resolve()
        and (root / "freeze.json").is_file()
        and not (destination / "policy.json").exists()
    ):
        model = paths.output_dir / "course/model"
    smoke(model, result_dir=destination)


def verify_study(*, freeze: bool = False) -> None:
    """复核所有实验。首次设置 freeze 时创建冻结清单。"""
    from go2locomotion.infrastructure.verification import verify_experiments

    verify_experiments(
        paths.config_dir.parent,
        paths.output_dir / "course",
        config.play.batch,
        config.m3_reference,
        freeze=freeze,
    )
