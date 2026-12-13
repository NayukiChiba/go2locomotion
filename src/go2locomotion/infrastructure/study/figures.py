"""从逐种子结果和原始轨迹生成比较图，保留失败回合。"""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from go2locomotion.domain.study import (
    ABLATION_METHODS,
    DT,
    EPISODES,
    METHODS,
    PUSH_STEP,
    SENSORS,
    STEPS,
    StudyPlan,
)

NAMES = ["Baseline", "Fixed bias", "Drift", "Drift + progress"]
COLORS = ["#34496a", "#b66528", "#007c79", "#7044ad"]
plt.rcParams.update(
    {
        "font.size": 11,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "text.color": "#152d47",
        "axes.labelcolor": "#34496a",
        "axes.titleweight": "bold",
        "axes.titlepad": 12,
        "axes.edgecolor": "#bdc8d4",
        "xtick.color": "#34496a",
        "ytick.color": "#34496a",
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": "#e6edf2",
    }
)


def _series(plan):
    styles = dict(zip(METHODS, zip(NAMES, COLORS, strict=True), strict=True))
    if plan.protocol == "ablation":
        styles.update(
            reward_only=("Reward only", "#c23d6b"), balance=("Balanced", "#68922a")
        )
        return [(name, *styles[name]) for name in ABLATION_METHODS]
    return [(name, *styles[name]) for name in METHODS]


def _read(file):
    with file.open() as f:
        return list(csv.DictReader(f))


def _save(fig, dest, title, note):
    fig.suptitle(title, x=0.07, y=0.96, ha="left", fontsize=19, fontweight="bold")
    fig.text(0.07, 0.035, note, fontsize=10)
    fig.subplots_adjust(
        left=0.12, right=0.97, bottom=0.17, top=0.80, wspace=0.31, hspace=0.54
    )
    fig.savefig(dest, dpi=150)
    plt.close(fig)


def _training(out, plan):
    data = _read(out / "training.csv")
    fig, axes = plt.subplots(2, 2, figsize=(13, 8))
    for ax, key, title in zip(
        axes.flat,
        ["reward", "episode_length", "training_xy", "gait"],
        [
            "Episode return  /  original reward only",
            "Episode length  /  steps",
            "Training metric  /  twist error XY",
            "Gait reward  /  weighted",
        ],
        strict=True,
    ):
        for method, label, color in _series(plan):
            if key == "reward" and method in ("progress", "reward_only", "balance"):
                continue
            values = []
            for s in plan.seeds:
                y = [
                    float(row[key] or "nan")
                    for row in data
                    if row["method"] == method and int(row["seed"]) == s
                ]
                values.append(np.convolve(y, np.ones(20) / 20, "valid"))
            mean = np.mean(values, 0)
            x = np.arange(20, plan.iterations + 1) * plan.num_envs * 24 / 1e6
            ax.plot(x, mean, color=color, lw=2, label=label)
            ax.fill_between(
                x, np.min(values, 0), np.max(values, 0), color=color, alpha=0.09
            )
        ax.axvline(
            plan.expand_at_iteration * plan.num_envs * 24 / 1e6,
            ls="--",
            c="#788898",
            lw=1,
        )
        ax.set_title(title, loc="left")
        ax.set_xlabel("Environment steps (millions)")
    axes[0, 1].legend(ncol=2, frameon=False, fontsize=9)
    _save(
        fig,
        out / "training.png",
        "Go2   /   PPO learning curves",
        "Trailing 20 updates, mean and range of 3 seeds. The dashed line marks curriculum expansion. The added progress term changes the return scale.",
    )


def _comparison(out, plan):
    series = _series(plan)
    width = 0.8 / len(series)
    rows = _read(out / "per_seed.csv")
    fig, axes = plt.subplots(2, 2, figsize=(14, 8.5))
    for ax, key, title in zip(
        axes.flat,
        ["xy_rmse", "yaw_rmse", "tilt_rmse_deg", "completed"],
        [
            "Horizontal velocity RMSE (m/s)",
            "Yaw rate RMSE (rad/s)",
            "Body tilt RMS (degrees)",
            "Episode completion (%)",
        ],
        strict=True,
    ):
        for i, (m, label, color) in enumerate(series):
            x = np.arange(6) + (i - (len(series) - 1) / 2) * width
            y = np.array(
                [
                    [
                        float(r[key])
                        for r in rows
                        if r["method"] == m
                        and r["scene"] == scene
                        and r["sensor"] == sensor
                    ]
                    for scene in ["flat", "push", "slope"]
                    for sensor in ["clean", "drift"]
                ]
            ) * (100 if key == "completed" else 1)
            ax.bar(x, y.mean(1), width * 0.88, color=color, label=label, alpha=0.9)
            for idx in range(3):
                ax.scatter(
                    x + (idx - 1) * 0.034,
                    y[:, idx],
                    s=11,
                    c="#152d47",
                    edgecolors="white",
                    lw=0.5,
                    zorder=3,
                )
        ax.set_title(title, loc="left")
        ax.set_xticks(
            np.arange(6), ["Level", "Level*", "Push", "Push*", "Slope", "Slope*"]
        )
        ax.set_ylim(bottom=0)
    fig.legend(
        *axes[0, 0].get_legend_handles_labels(),
        loc="upper right",
        bbox_to_anchor=(0.96, 0.96),
        ncol=2,
        frameon=False,
        fontsize=10,
    )
    _save(
        fig,
        out / "comparison.png",
        "Tracking and stability   /   matched trials",
        "* Additional sensor drift. All trials retain white noise. Bars show means, dots show 3 training seeds. Errors use valid steps up to termination.",
    )


def _tracking(study, out, plan):
    fig, axs = plt.subplots(2, 1, figsize=(13, 7.6))
    data = []
    for seed in plan.seeds:
        with np.load(study / f"main{seed}" / "level.npz") as archive:
            data.append(archive["trace"])
            commands = archive["commands"]
    t = np.arange(1000) * 0.02
    for ax, col, idx, label in zip(
        axs, [4, 6], [0, 2], ["Forward speed (m/s)", "Yaw rate (rad/s)"], strict=True
    ):
        for i, (_, name, color) in enumerate(_series(plan)):
            lines = []
            for seed in data:
                trace = seed[:, 40 * i + 10 : 40 * i + 20]
                values = np.where(
                    trace[:, :, 7].cumsum(0) == 0, trace[:, :, col], np.nan
                )
                lines.append(np.nanmean(values, axis=1))
            ax.plot(
                t[5:-5],
                np.convolve(np.nanmean(lines, 0), np.ones(11) / 11, "valid"),
                c=color,
                lw=1.8,
                label=name,
            )
        ax.step(
            t,
            np.repeat(commands[:, idx], 200),
            where="post",
            c="black",
            lw=1.6,
            ls="--",
            label="Command",
        )
        ax.set_title(label, loc="left")
        ax.set_xticks(np.arange(0, 21, 2))
        ax.set_xlim(0, 20)
    axs[1].set_xlabel("Time (s)")
    fig.legend(
        *axs[0].get_legend_handles_labels(),
        loc="upper right",
        bbox_to_anchor=(0.97, 0.97),
        ncol=3,
        fontsize=10,
        frameon=False,
    )
    _save(
        fig,
        out / "tracking.png",
        "Level ground   /   gyroscope drift",
        "Mean of available trajectories for each of 3 seeds, 10 trials per seed, 0.22 s moving average. Data after termination are excluded.",
    )


def _ablation(out, plan):
    rows = _read(out / "paired.csv")
    if plan.protocol == "ablation":
        sensor = "drift"
        contrasts = [
            "reward_only-baseline",
            "progress-drift",
            "progress-reward_only",
            "balance-progress",
        ]
        labels = ["Reward − base", "Both − drift", "Both − reward", "Yaw − both"]
        heading = "Matched differences   /   level ground with drift"
        note = "One dot per seed. Both combines drift training and the progress reward. Yaw also increases the yaw tracking weight. Left of zero indicates a decrease."
    else:
        sensor = "clean"
        contrasts = [
            "drift-baseline",
            "drift-fixed",
            "progress-drift",
            "smooth0.5-smooth1.0",
        ]
        labels = ["Drift − base", "Drift − fixed", "Added reward", "Half penalty"]
        heading = "Matched differences   /   level ground without added drift"
        note = "One dot per seed. Added reward compares progress with drift. Half penalty compares 50-update branches from the same baseline checkpoint."
    fig, axs = plt.subplots(1, 2, figsize=(13, 6))
    for ax, metric, title in zip(
        axs,
        ["xy_rmse", "action_delta"],
        ["Horizontal RMSE change (m/s)", "Action change norm difference"],
        strict=True,
    ):
        for i, contrast in enumerate(contrasts):
            row = next(
                r
                for r in rows
                if r["scene"] == "flat"
                and r["sensor"] == sensor
                and r["contrast"] == contrast
                and r["metric"] == metric
            )
            vals = [float(row[f"d{s}"]) for s in plan.seeds]
            ax.plot([min(vals), max(vals)], [i, i], c=COLORS[i], lw=2)
            ax.scatter(vals, [i] * 3, c=COLORS[i], s=48, edgecolors="white", zorder=3)
        ax.axvline(0, c="black", ls="--", lw=1)
        ax.set_title(title, loc="left")
        ax.set_yticks(
            range(4),
            labels if ax == axs[0] else [],
        )
        ax.set_ylim(3.6, -0.6)
    _save(
        fig,
        out / "paired.png",
        heading,
        note,
    )


def _noise_plot(study, out):
    noise = _read(study / "noise.csv")
    fig, ax = plt.subplots(figsize=(11.5, 5.8))
    for i, m in enumerate(["fixed", "drift"], 1):
        ax.plot(
            [float(r["seconds"]) for r in noise],
            [float(r[m]) for r in noise],
            label=NAMES[i],
            c=COLORS[i],
            lw=2,
        )
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Gyroscope bias (rad/s)")
    ax.legend(frameon=False)
    _save(
        fig,
        out / "noise.png",
        "Gyroscope bias   /   one axis, one simulated sensor",
        "Same initial draw and marginal standard deviation (0.10 rad/s). The drift process has a correlation time of 3 s.",
    )


def _holdout_plot(folder, plan):
    rows = _read(folder / "per_seed.csv")
    fig, axes = plt.subplots(2, 2, figsize=(13, 8))
    for ax, metric, title in zip(
        axes.flat,
        ("xy_rmse", "yaw_rmse", "tilt_rmse_deg", "action_delta"),
        (
            "Horizontal velocity RMSE (m/s)",
            "Yaw rate RMSE (rad/s)",
            "Body tilt RMS (degrees)",
            "Action change norm",
        ),
        strict=True,
    ):
        for i, (name, label, color) in enumerate(
            zip(
                ("baseline", "progress", "balance"),
                ("Baseline", "Drift + progress", "Balanced"),
                (COLORS[0], COLORS[3], COLORS[2]),
                strict=True,
            )
        ):
            x = np.arange(3) + (i - 1) * 0.21
            y = np.array(
                [
                    [
                        float(r[metric])
                        for r in rows
                        if r["method"] == name
                        and r["sensor"] == "drift"
                        and r["scene"] == s
                    ]
                    for s in ("flat", "push", "slope")
                ]
            )
            ax.bar(x, y.mean(1), width=0.19, color=color, label=label, alpha=0.90)
            for j in range(3):
                ax.scatter(
                    x + (j - 1) * 0.04,
                    y[:, j],
                    s=19,
                    edgecolors="white",
                    lw=0.6,
                    color="#152d47",
                    zorder=3,
                )
        ax.set_xticks(range(3), ("Level", "Push", "Slope"))
        ax.set_title(title, loc="left")
    fig.legend(
        *axes[0, 0].get_legend_handles_labels(),
        loc="upper right",
        bbox_to_anchor=(0.98, 0.962),
        ncol=3,
        fontsize=10,
        frameon=False,
    )
    _save(
        fig,
        folder / "balance.png",
        "Extra yaw reward   /   gyroscope drift",
        f"New noise sequences {plan.holdout_seed}–{plan.holdout_seed + 9}. Bars show the mean and dots show the 3 training seeds. See summary.csv for completion and recovery rates.",
    )


def _recovery_plot(study, out, plan, holdout=False):
    """对照侧推超时样本。没有失败时展示首个平衡策略回合。"""
    table = out / "recoveries.csv"
    if not table.is_file():
        return
    rows = _read(table)
    failures = [r for r in rows if r["recovery"] == "0"]
    samples = failures[:3] or [
        next(r for r in rows if r["method"] == "balance" and r["sensor"] == "drift")
    ]
    fig, axes = plt.subplots(
        2, len(samples), squeeze=False, figsize=(max(9, 5 * len(samples)), 7)
    )
    groups = dict(plan.groups(holdout))
    start = plan.holdout_seed if holdout else plan.evaluation_seed
    for i, row in enumerate(samples):
        label = "holdout/" + row["seed"] if holdout else "main" + row["seed"]
        names = [trial.name for trial in groups[label]]
        offset = (
            4 * names.index(row["run"]) + 2 + SENSORS.index(row["sensor"])
        ) * EPISODES
        with np.load(study / label / "level.npz") as data:
            trace = data["trace"][:, offset + int(row["eval_seed"]) - start]
        terminal = np.flatnonzero(trace[:, 7])
        end = int(terminal[0]) + 1 if terminal.size else STEPS
        seconds = (np.arange(end) + 1 - PUSH_STEP) * DT
        when = row["first_sustained_s"]
        title = f"{row['run']}  /  {row['sensor']}  /  {row['eval_seed']}"
        axes[0, i].set_title(title, fontsize=11)
        axes[1, i].set_xlabel("Time since push (s)")
        for ax, k, threshold, unit in zip(
            axes[:, i],
            [5, 2],
            [0.15, 8],
            ["Lateral speed (m/s)", "Tilt (degrees)"],
            strict=True,
        ):
            ax.plot(seconds, trace[:end, k], color=COLORS[0], lw=1.6)
            ax.axvline(0, color="#475463", lw=1)
            ax.axvline(3, color="#c23d6b", ls="--")
            ax.axhline(threshold, color="#b66528", ls=":")
            if k == 5:
                ax.axhline(-threshold, color="#b66528", ls=":")
            if when:
                ax.axvspan(float(when) - 0.5, float(when), alpha=0.18, color=COLORS[2])
            ax.set_xlim(-0.5, max(4, float(when or 0) + 0.5))
            if i == 0:
                ax.set_ylabel(unit)
        axes[1, i].set_title(
            f"First stable window ends at {float(when):.2f} s"
            if when
            else "No stable window",
            fontsize=11,
        )
    _save(
        fig,
        out / "recovery.png",
        "Lateral push   /   " + ("failed trials" if failures else "example trial"),
        "Red line at 3 s. Shading marks the first 0.5 s below both limits. Recovery also requires completion.",
    )


def _segments_plot(out, plan):
    """按训练种子等权展示五段指令的瞬态与稳态误差。"""
    if not (out / "segments.csv").exists():
        return
    rows = [
        r
        for r in _read(out / "segments.csv")
        if r["scene"] == "flat" and r["sensor"] == "drift"
    ]
    fig, axes = plt.subplots(2, 2, figsize=(14, 8.5))
    for ax, key, title in zip(
        axes.flat,
        ("first_second_mae", "last_second_bias", "yaw_rmse", "diagonal_support"),
        (
            "First second   /   forward MAE (m/s)",
            "Last second   /   forward bias (m/s)",
            "Yaw rate RMSE (rad/s)",
            "Diagonal support fraction",
        ),
        strict=True,
    ):
        for method, name, color in _series(plan):
            points = []
            for segment in range(1, 6):
                per_seed = []
                for seed in plan.seeds:
                    values = [
                        float(r[key])
                        for r in rows
                        if r["method"] == method
                        and int(r["seed"]) == seed
                        and int(r["segment"]) == segment
                        and r[key] != ""
                    ]
                    if values:
                        per_seed.append(np.mean(values))
                points.append(np.mean(per_seed) if per_seed else np.nan)
            ax.plot(range(1, 6), points, marker="o", label=name, color=color)
        ax.set_xticks(range(1, 6), ["0–4 s", "4–8 s", "8–12 s", "12–16 s", "16–20 s"])
        ax.set_title(title, loc="left")
        if key == "last_second_bias":
            ax.axhline(0, color="#475463", lw=1)
    fig.legend(
        *axes[0, 0].get_legend_handles_labels(),
        loc="upper right",
        bbox_to_anchor=(0.97, 0.97),
        ncol=2,
        fontsize=10,
        frameon=False,
    )
    _save(
        fig,
        out / "segments.png",
        "Command segments   /   level ground with drift",
        "Means across training seeds. Positive bias indicates overspeed. Turns start at 8 and 12 s. Incomplete windows are excluded.",
    )


def plot_study(study: Path, plan: StudyPlan) -> None:
    """从汇总表和配对轨迹重建主实验及可选补充实验的图。"""
    out = study / "results"
    _training(out, plan)
    _comparison(out, plan)
    _tracking(study, out, plan)
    _ablation(out, plan)
    if plan.protocol == "ablation":
        _segments_plot(out, plan)
        _recovery_plot(study, out, plan)
        return
    _noise_plot(study, out)
    if (study / "holdout" / "per_seed.csv").exists():
        _holdout_plot(study / "holdout", plan)
        _recovery_plot(study, study / "holdout", plan, True)
