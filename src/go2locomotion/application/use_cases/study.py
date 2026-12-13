"""编排 Go2 分段训练、配对评估与历史数据复核。"""

import math
from itertools import product
from pathlib import Path

from go2locomotion.application.ports.study import Evaluator, StudyServices, StudyStore
from go2locomotion.domain.study import (
    DT,
    EPISODES,
    SCENES,
    SENSORS,
    STEPS,
    StudyPlan,
    Trial,
)
from go2locomotion.domain.study_metrics import (
    METRICS,
    ablation_contrasts,
    aggregate,
    command_segments,
    score_episode,
    sustained_recovery,
)


def evaluate_models(
    checkpoints: tuple[Path, ...], output: Path, seed: int, evaluate: Evaluator
) -> None:
    """用同一组评估种子比较多个检查点。"""
    if not checkpoints or seed < 0:
        raise ValueError("需要权重文件和非负评估种子")
    evaluate(checkpoints, output, seed)


def _validate_trial(trial: Trial, m: dict, plan: StudyPlan) -> None:
    expected = {
        "seed": trial.seed,
        "mode": trial.mode,
        "num_envs": trial.num_envs,
        "iterations": trial.iterations,
        "start_iteration": trial.start,
        "completed_iterations": trial.start + trial.iterations,
        "action_rate_factor": trial.action_rate_factor,
        "expand_at_iteration": plan.expand_at_iteration,
        "std_rad_s": 0.1,
        "tau_seconds": 3.0,
        "steps_per_env": 24,
        "start_env_steps": trial.start * trial.num_envs * 24,
        "cumulative_env_steps": (trial.start + trial.iterations) * trial.num_envs * 24,
    }
    if not m.get("completed"):
        raise ValueError(f"{trial.name} 尚未完成")
    for key, value in expected.items():
        if m.get(key) != value:
            raise ValueError(
                f"{trial.name} 清单不匹配 {key}={m.get(key)}，预期 {value}"
            )
    if m.get("progress_weight", 0) != (
        plan.progress_weight
        if trial.reward_only or trial.method in ("progress", "balance")
        else 0
    ) or m.get("angular_tracking_factor", 1) != (
        plan.angular_tracking_factor if trial.method == "balance" else 1
    ):
        raise ValueError(f"{trial.name} 奖励配置不符合实验协议")
    if Path(m["checkpoint"]).name != trial.checkpoint:
        raise ValueError(f"{trial.name} 终点权重不匹配")
    resume = Path(m["resume"]).parts[-2:] if m.get("resume") else None
    source = (trial.parent[0], f"model_{trial.parent[1]}.pt") if trial.parent else None
    if resume != source:
        raise ValueError(f"{trial.name} 恢复来源不匹配")


def prepare_reference(
    plan: StudyPlan, store: StudyStore, source: Path, checks: Path
) -> None:
    """从已锁定的归档复用消融实验所需的五种方法，并核对预算和训练日志。"""
    if plan.protocol != "ablation":
        raise ValueError("历史权重导入只适用于消融实验")
    trials = tuple(
        trial for _, group in plan.groups() for trial in group if not trial.reward_only
    )
    store.import_reference(trials, source, checks)
    for trial in trials:
        manifest = store.manifest(trial)
        if not manifest:
            raise FileNotFoundError(trial.name)
        _validate_trial(trial, manifest, plan)
        _append_history(
            store, trial, manifest, store.digest(store.checkpoint(trial)), [], []
        )


def _paired_rows(rows: list[dict], models: dict, seed: int) -> list[dict]:
    expected = set(product(models, SCENES, SENSORS, range(seed, seed + EPISODES)))
    records = []
    for row in rows:
        name = row["run"]
        key = name, row["scene"], row["sensor"], int(row["eval_seed"])
        if key not in expected:
            raise ValueError(f"重复或未知的评估回合 {key}")
        expected.remove(key)
        trial, digest = models[name]
        if (
            int(row["seed"]) != trial.seed
            or row["sha256"] != digest
            or row["checkpoint"] != trial.checkpoint
        ):
            raise ValueError(f"{name} 评估权重与训练记录不一致")
        if (
            row["completed"] not in ("0", "1")
            or not 0 < float(row["duration_s"]) <= STEPS * DT
        ):
            raise ValueError(f"{key} 回合状态异常")
        for metric in METRICS:
            if metric == "recovery_s" and row["recovery"] != "1":
                continue
            if metric == "recovery" and row["scene"] != "push":
                continue
            if not math.isfinite(float(row[metric])):
                raise ValueError(f"{key} 指标异常 {metric}")
        records.append(dict(method=trial.method, **row))
    if expected:
        raise ValueError(f"评估缺少 {len(expected)} 个回合")
    return records


def _train(
    plan: StudyPlan, services: StudyServices, balance: bool, archive: Path | None
) -> None:
    store = services.store
    store.prepare()
    for trial in plan.training(balance):
        manifest = store.manifest(trial)
        if manifest is None:
            services.train(trial)
            manifest = store.manifest(trial)
        if manifest is None:
            raise RuntimeError(f"{trial.name} 没有生成训练清单")
        _validate_trial(trial, manifest, plan)
        store.checkpoint(trial)
        if archive:
            store.archive(trial.name, archive)


def _append_history(
    store: StudyStore,
    trial: Trial,
    manifest: dict,
    digest: str,
    runs: list[dict],
    history: list[dict],
) -> None:
    """验证本段日志连续性，按相同运行标识收集训练曲线和终点。"""
    series = store.history(trial)
    if [r["iteration"] for r in series] != list(
        range(trial.start, trial.start + trial.iterations)
    ) or any(r["reward"] == "" or r["episode_length"] == "" for r in series):
        raise ValueError(f"{trial.name} 训练日志缺失或轮次不连续")
    runs.append(
        dict(
            run=trial.name,
            seed=trial.seed,
            swanlab=manifest["swanlab"]["id"],
            start=trial.start,
            end=manifest["completed_iterations"],
            seconds=manifest["training_seconds"],
            last_reward=series[-1]["reward"],
            last_length=series[-1]["episode_length"],
            sha256=digest,
        )
    )
    history.extend(
        dict(run=trial.name, method=trial.method, seed=trial.seed, **r) for r in series
    )


def _verify(plan: StudyPlan, store: StudyStore, holdout: bool) -> None:
    """用原始轨迹复算已有指标，记录指令分段误差和恢复超时。"""
    seed = plan.holdout_seed if holdout else plan.evaluation_seed
    segments, recoveries = [], []
    for label, group in plan.groups(holdout):
        models = {t.name: (t, store.digest(store.checkpoint(t))) for t in group}
        records = _paired_rows(store.episodes(label) or [], models, seed)
        index = {
            (r["run"], r["scene"], r["sensor"], int(r["eval_seed"])): r for r in records
        }
        for key, trace in store.traces(label, group, seed):
            if key not in index:
                raise ValueError(f"未知或重复轨迹 {key}")
            row = index.pop(key)
            for metric, value in score_episode(trace, row["scene"]).items():
                saved = row[metric]
                if isinstance(value, str):
                    same = saved == value
                else:
                    same = math.isclose(value, float(saved), abs_tol=5e-7, rel_tol=1e-6)
                if not same:
                    raise ValueError(
                        f"{key} 轨迹与记录不符 {metric}: {value} / {saved}"
                    )
            identity = {
                k: row[k]
                for k in ("method", "run", "seed", "scene", "sensor", "eval_seed")
            }
            segments.extend({**identity, **part} for part in command_segments(trace))
            if row["scene"] == "push":
                recoveries.append(
                    dict(
                        **identity,
                        completed=row["completed"],
                        recovery=row["recovery"],
                        recovery_s=row["recovery_s"],
                        first_sustained_s=sustained_recovery(trace),
                    )
                )
        if index:
            raise ValueError(f"缺少 {len(index)} 条仿真轨迹")
    store.save(
        "holdout" if holdout else "results",
        dict(segments=segments, recoveries=recoveries),
    )
    print(f"轨迹复核完成，{len(segments)} 个指令段，{len(recoveries)} 个侧推回合")


def _compare(
    plan: StudyPlan,
    services: StudyServices,
    root: Path,
    *,
    holdout: bool,
    simulate: bool,
    summarize: bool,
    wait: bool = False,
    archive: Path | None = None,
) -> None:
    store = services.store
    seed = plan.holdout_seed if holdout else plan.evaluation_seed
    records, history, runs = [], [], []
    reference = None
    for label, group in plan.groups(holdout):
        models = {}
        paths = []
        for trial in group:
            manifest = store.manifest(trial)
            while wait and not (manifest and manifest["completed"]):
                services.wait()
                manifest = store.manifest(trial)
            if manifest is None:
                raise FileNotFoundError(f"缺少训练清单 {trial.name}")
            _validate_trial(trial, manifest, plan)
            if plan.protocol == "ablation":
                fingerprint = (
                    manifest["task"],
                    manifest["packages"],
                    manifest["unitree_source"]["vcs_info"]["commit_id"],
                    manifest["steps_per_env"],
                )
                if reference is None:
                    reference = fingerprint
                if (
                    fingerprint != reference
                    or manifest["save_interval"] != plan.save_interval
                ):
                    raise ValueError(f"{trial.name} 与首个基线的训练环境或协议不一致")
            path = store.checkpoint(trial)
            digest = store.digest(path)
            paths.append(path)
            models[trial.name] = (trial, digest)
            if summarize:
                _append_history(services.store, trial, manifest, digest, runs, history)
        if len({digest for _, digest in models.values()}) != len(models):
            raise ValueError(f"{label} 存在重复权重")
        rows = store.episodes(label)
        if rows is None and simulate:
            evaluate_models(tuple(paths), root / label, seed, services.evaluate)
            rows = store.episodes(label)
        if rows is None:
            raise FileNotFoundError(f"缺少评估记录 {label}/episodes.csv")
        records.extend(_paired_rows(rows, models, seed))
        if archive:
            store.archive(label, archive)
    if summarize:
        if len({r["sha256"] for r in runs}) != len(runs):
            raise ValueError("不同训练重复使用同一权重")
        by_seed, summary, paired = aggregate(
            records, plan.seeds, holdout, protocol=plan.protocol
        )
        tables = dict(
            episodes=records,
            training=history,
            per_seed=by_seed,
            summary=summary,
            paired=paired,
        )
        if plan.protocol == "ablation":
            tables["effects"] = ablation_contrasts(by_seed, plan.seeds)
        if not holdout:
            tables["runs"] = runs
        store.save("holdout" if holdout else "results", tables)


def run_study(
    stage: str,
    plan: StudyPlan,
    root: Path,
    services: StudyServices,
    *,
    wait: bool = False,
    archive: Path | None = None,
    holdout: bool = False,
    folder: str | None = None,
    video: bool = False,
) -> None:
    """执行实验阶段，单独汇总时不触发训练和评估。

    Args:
        stage: 要执行的阶段或完整流程 run。
        plan: 训练及评估协议。
        root: 本次实验的根目录。
        services: 调用方提供的存储、仿真与展示实现。
        wait: 是否等待训练完成。
        archive: 可选的评估归档目标。
        holdout: 汇总和回放是否选择补充试验。
        folder: 回放分组名。
        video: 是否同时输出视频。
    """
    if plan.protocol == "ablation" and (
        stage in ("balance", "holdout", "run") or holdout
    ):
        raise ValueError(
            "消融实验支持 prepare、train、eval、summarize、verify、figures 和 replay"
        )
    if stage == "run":
        for step in (
            "audit",
            "train",
            "batch",
            "balance",
            "holdout",
            "summarize",
            "figures",
        ):
            run_study(step, plan, root, services)
        for extra in (False, True):
            run_study("replay", plan, root, services, holdout=extra, video=True)
    elif stage == "audit":
        services.audit()
    elif stage in ("train", "balance"):
        _train(plan, services, stage == "balance", archive)
    elif stage in ("batch", "holdout", "summarize"):
        _compare(
            plan,
            services,
            root,
            holdout=stage == "holdout" or holdout,
            simulate=stage != "summarize",
            summarize=stage != "batch" or plan.protocol == "ablation",
            wait=wait,
            archive=archive,
        )
    elif stage == "verify":
        _verify(plan, services.store, holdout)
    elif stage == "figures":
        services.figures(plan)
    elif stage == "replay":
        labels = [label for label, _ in plan.groups(holdout) if label != "smooth"]
        if folder and folder not in labels:
            raise ValueError(f"回放分组需为 {labels}")
        services.replay(folder or labels[0], video)
    else:
        raise ValueError(f"未知的实验阶段 {stage}")
