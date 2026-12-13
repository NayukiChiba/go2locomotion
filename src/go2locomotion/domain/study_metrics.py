"""只依赖仿真真值与协议的回合评分和跨种子统计。"""

import math
import statistics as st
from itertools import product

from .study import (
    ABLATION_METHODS,
    COMMANDS,
    DT,
    EPISODES,
    HOLDOUT,
    METHODS,
    PUSH_STEP,
    SCENES,
    SENSORS,
    SMOOTH,
    STEPS,
)

METRICS = (
    "xy_rmse",
    "yaw_rmse",
    "tilt_rmse_deg",
    "completed",
    "action_delta",
    "forward_m_s",
    "diagonal_support",
    "diagonal_switch_hz",
    "duration_s",
    "recovery",
    "recovery_s",
)
PAIRS = (
    ("drift", "baseline"),
    ("drift", "fixed"),
    ("progress", "drift"),
    ("progress", "baseline"),
)
LEGACY_PAIRS = (*PAIRS, ("smooth0.5", "smooth1.0"))


def aggregate(
    records: list[dict],
    seeds: tuple[int, ...],
    holdout: bool = False,
    *,
    protocol: str = "legacy",
) -> tuple[list[dict], list[dict], list[dict]]:
    """先按训练种子求均值，再求种子间样本方差与配对差值。"""
    modes = HOLDOUT if holdout else (*METHODS, *SMOOTH)
    pairs = (
        (("balance", "progress"), ("balance", "baseline"), ("progress", "baseline"))
        if holdout
        else LEGACY_PAIRS
    )
    if protocol == "ablation":
        if holdout:
            raise ValueError("消融实验无独立 holdout 分组")
        modes = ABLATION_METHODS
        pairs = (
            *PAIRS,
            ("reward_only", "baseline"),
            ("progress", "reward_only"),
            ("balance", "progress"),
            ("balance", "baseline"),
        )
    stats = {}
    by_seed, summary, deltas = [], [], []
    for scene, sensor in product(SCENES, SENSORS):
        for mode in modes:
            info = dict(scene=scene, sensor=sensor, method=mode)
            for seed in seeds:
                block = [
                    r
                    for r in records
                    if r["scene"] == scene
                    and r["sensor"] == sensor
                    and r["method"] == mode
                    and int(r["seed"]) == seed
                ]
                if len(block) != EPISODES:
                    raise ValueError(f"{info} 种子 {seed} 回合数不正确")
                mean = {}
                for k in METRICS:
                    vals = [float(r[k]) for r in block if r[k] != ""]
                    mean[k] = st.mean(vals) if vals else ""
                stats[mode, seed] = mean
                by_seed.append(dict(**info, seed=seed, **mean))
            row = dict(**info)
            for k in METRICS:
                vals = [stats[mode, s][k] for s in seeds if stats[mode, s][k] != ""]
                row[k] = st.mean(vals) if vals else ""
                row[k + "_var"] = st.variance(vals) if len(vals) > 1 else ""
                if k == "recovery_s":
                    row["seeds_recovered"] = len(vals)
            summary.append(row)
        for a, b in pairs:
            for k in METRICS:
                vals = {
                    f"d{s}": stats[a, s][k] - stats[b, s][k]
                    for s in seeds
                    if "" not in (stats[a, s][k], stats[b, s][k])
                }
                if vals:
                    deltas.append(
                        dict(
                            scene=scene,
                            sensor=sensor,
                            contrast=a + "-" + b,
                            metric=k,
                            mean=st.mean(vals.values()),
                            variance=st.variance(vals.values())
                            if len(vals) > 1
                            else "",
                            **{f"d{s}": vals.get(f"d{s}", "") for s in seeds},
                        )
                    )

    return by_seed, summary, deltas


def ablation_contrasts(rows: list[dict], seeds: tuple[int, ...]) -> list[dict]:
    """先在同一个训练种子内做差，再报告交互作用与测试漂移的影响。"""
    lookup = {(r["scene"], r["sensor"], r["method"], r["seed"]): r for r in rows}
    effects = []
    # drift 既是训练方法又是测试条件，用独立字段区分。
    comparisons = [
        (
            "interaction",
            sensor,
            "",
            (
                (sensor, "progress", 1),
                (sensor, "drift", -1),
                (sensor, "reward_only", -1),
                (sensor, "baseline", 1),
            ),
        )
        for sensor in SENSORS
    ] + [
        ("drift-clean", "", method, (("drift", method, 1), ("clean", method, -1)))
        for method in ABLATION_METHODS
    ]
    for scene, metric in product(SCENES, METRICS):
        for name, sensor, method, terms in comparisons:
            diff = {}
            for seed in seeds:
                values = [(lookup[scene, s, m, seed][metric], w) for s, m, w in terms]
                if all(v != "" for v, _ in values):
                    diff[f"d{seed}"] = sum(w * v for v, w in values)
            if diff:
                effects.append(
                    dict(
                        scene=scene,
                        contrast=name,
                        sensor=sensor,
                        method=method,
                        metric=metric,
                        mean=st.mean(diff.values()),
                        variance=st.variance(diff.values()) if len(diff) > 1 else "",
                        **{f"d{s}": diff.get(f"d{s}", "") for s in seeds},
                    )
                )
    return effects


def command_segments(trace: list[list[float]]) -> list[dict]:
    """按五段指令分析超调和转向误差，首尾窗口不足一秒时留空。"""
    width = STEPS // len(COMMANDS)
    second = round(1 / DT)
    end = next((i + 1 for i, row in enumerate(trace) if row[7]), len(trace))
    result = []
    for i, (vx, _, yaw) in enumerate(COMMANDS):
        block = trace[i * width : min((i + 1) * width, end)]
        errors = [r[4] - vx for r in block]
        result.append(
            dict(
                segment=i + 1,
                start_s=i * width * DT,
                target_vx=vx,
                target_yaw=yaw,
                steps=len(block),
                first_second_mae=st.fmean(map(abs, errors[:second]))
                if len(block) >= second
                else "",
                last_second_bias=st.fmean(errors[-second:])
                if len(block) == width
                else "",
                overshoot=max(0, max(errors)) if errors else "",
                xy_rmse=math.sqrt(st.fmean(r[0] for r in block)) if block else "",
                yaw_rmse=math.sqrt(st.fmean(r[1] for r in block)) if block else "",
                tilt_rms_deg=math.sqrt(st.fmean(r[2] ** 2 for r in block))
                if block
                else "",
                action_delta=st.fmean(r[3] for r in block) if block else "",
                diagonal_support=st.fmean(
                    r[9:13] in ([1, 0, 0, 1], [0, 1, 1, 0]) for r in block
                )
                if block
                else "",
            )
        )
    return result


def sustained_recovery(trace: list[list[float]]) -> float | str:
    """返回侧推到首次连续达标半秒的耗时，允许分析超过三秒的回合。"""
    streak = 0
    if any(row[7] for row in trace[:PUSH_STEP]):
        return ""
    for step, row in enumerate(trace[PUSH_STEP:], 1):
        if row[7]:
            break
        streak = streak + 1 if abs(row[5]) < 0.15 and row[2] < 8 else 0
        if streak == 25:
            return step * DT
    return ""


def score_episode(trace: list[list[float]], scene: str) -> dict:
    """计算首个回合的指标，保留终止步并排除自动重置后的所有帧。"""
    if not trace:
        raise ValueError("回合轨迹不能为空")
    for end, row in enumerate(trace, start=1):
        if len(row) != 13 or not all(map(math.isfinite, row)):
            raise ValueError("轨迹维度不符或出现了非有限数值")
        if row[7]:
            break
    data = trace[:end]
    failed = bool(data[-1][7])
    diagonal = [row[9:13] for row in data if row[9:13] in ([1, 0, 0, 1], [0, 1, 1, 0])]
    switches = sum(a != b for a, b in zip(diagonal, diagonal[1:]))
    result = dict(
        duration_s=end * DT,
        completed=int(not failed and end == STEPS),
        termination=("illegal_contact" if data[-1][8] else "tilt")
        if failed
        else "time_limit",
        xy_rmse=math.sqrt(st.fmean(r[0] for r in data)),
        yaw_rmse=math.sqrt(st.fmean(r[1] for r in data)),
        tilt_rmse_deg=math.sqrt(st.fmean(r[2] ** 2 for r in data)),
        forward_m_s=st.fmean(r[4] for r in data),
        diagonal_support=len(diagonal) / end,
        diagonal_switch_hz=switches / (end * DT),
        action_delta=st.fmean(r[3] for r in data),
        recovery="",
        recovery_s="",
    )
    if scene == "push":
        result["recovery"] = 0
        recovery_s = sustained_recovery(data)
        if recovery_s != "" and recovery_s <= 3 and not failed:
            result.update(recovery=1, recovery_s=recovery_s)
    return result
