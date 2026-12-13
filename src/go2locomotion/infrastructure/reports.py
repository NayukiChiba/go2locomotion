"""用 WHU-Thesis 编译课程报告并校验页面、引用和图像。"""

import csv
import json
import os
import platform
import shutil
import subprocess
from pathlib import Path
from statistics import mean, variance

from go2locomotion.domain.adaptation import select_policy

PIN = "4f116f00128ea19243052d9329696927a7723277"


def _outcome(root, model):
    rows = list(csv.DictReader((root / "comparison.csv").open()))
    for r in rows:
        r["seed"] = int(r["seed"])
    winner = select_policy(rows)
    if winner != json.loads((root / "selection.json").read_text())["selected"]:
        raise ValueError("模型选择和独立重算不符")

    def avg(arm, scene, key="xy_rmse", **filters):
        return mean(
            float(r[key])
            for r in rows
            if r["arm"] == arm
            and r["scene"] == scene
            and all(r[k] == v for k, v in filters.items())
            and r[key] != ""
        )

    def tab(*cells):
        return " & ".join(map(str, cells)) + r"\\"

    seeds = (42, 43, 44)
    train = []
    for s in seeds:
        m = json.loads((root / f"adaptive{s}" / "run.json").read_text())
        e = m["estimation"]
        train.append(
            tab(
                s,
                e["n"],
                f"{e['mae']:.3f}",
                f"{e['mean_mae']:.3f}",
                f"{m['training_seconds']:.1f}",
            )
        )
    friction = []
    scene = []
    for arm, label in (
        ("balance", "balance"),
        ("live", "实时"),
        ("mean", "常数"),
        ("progress", "progress"),
    ):
        if arm != "progress":
            values = [avg(arm, "friction", mu=m) for m in ("0.4", "0.9", "1.4")]
            friction.append(tab(label, *[f"{v:.3f}" for v in (*values, mean(values))]))
        x = [avg(arm, "flat", sensor="drift", seed=s) for s in seeds]
        yaw = avg(arm, "flat", "yaw_rmse", sensor="drift")
        tilt = avg(arm, "flat", "tilt_rmse_deg", sensor="drift")
        recovered = round(avg(arm, "push", "recovery") * 60)
        scene.append(
            tab(
                label,
                f"{mean(x):.3f}",
                f"{variance(x) * 1000:.3f}",
                f"{yaw:.3f}",
                f"{tilt:.2f}",
                f"{recovered}/60",
            )
        )
    ds = [
        avg("live", "flat", sensor="drift", seed=s)
        - avg("progress", "flat", sensor="drift", seed=s)
        for s in seeds
    ]
    latency = avg("live", "friction", "batch_ms")
    baseline_ms = avg("balance", "friction", "batch_ms")
    smoke = json.loads((model / "smoke.json").read_text())
    if smoke["run"] != winner + "42":
        raise ValueError("验证模型不符")
    verdict = (
        "实时估计组通过了全部控制验收条件，选择 adaptive。"
        if winner == "adaptive"
        else "实时组未能同时胜过两路对照并在每个种子上改善跟踪，按预定条件保留 progress。"
    )
    macros = dict(
        Outcome=verdict,
        TrainRows="".join(train),
        FrictionRows="".join(friction),
        SceneRows="".join(scene),
        FrictionText=f"固定摩擦闭环中，实时估计 MAE 为 {avg('live', 'friction', 'mae'):.3f}，均值对照为 {avg('mean', 'friction', 'mae'):.3f}。每批 60 环境，舍去前 50 步，实时组每步平均 {latency:.3f} ms，原策略为 {baseline_ms:.3f} ms。计时使用 CUDA 事件，包含历史更新，不含物理推进。",
        DecisionText="实时组相对 progress 的平地漂移水平误差，按种子 42、43、44 依次变化 "
        + "、".join(f"{v:+.3f}" for v in ds)
        + " m/s。"
        + verdict,
        Winner=f" {winner}42",
        SmokeText=f"实测运行 {smoke['frames']} 步，水平 RMSE 为 {smoke['xy_rmse']:.3f} m/s，逐动作最大绝对差为 {smoke['max_abs']:.2g}。",
    )
    return "\n".join("\\def\\" + k + "{" + v + "}" for k, v in macros.items())


def _toolchain(base):
    template = base / "whu-thesis"
    if not template.exists():
        subprocess.run(
            ["gh", "repo", "clone", "NayukiChiba/whu-thesis", str(template)], check=True
        )
        subprocess.run(["git", "checkout", "--detach", PIN], cwd=template, check=True)
    if (
        subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=template, text=True
        ).strip()
        != PIN
    ):
        raise ValueError("WHU 模板版本不符，请检查现有工作树")
    env = dict(os.environ, TEXINPUTS=".:./whu-thesis//:" + os.getenv("TEXINPUTS", ""))
    if platform.system() == "Darwin" and platform.machine() == "arm64":
        biber = shutil.which("biber")
        if (
            biber
            and subprocess.run([biber, "--version"], capture_output=True).returncode
        ):
            dest = base / "build" / "biber"
            subprocess.run(
                ["lipo", biber, "-thin", "arm64", "-o", str(dest)], check=True
            )
            env["PATH"] = str(dest.parent) + os.pathsep + env["PATH"]
    return env


def build_reports(project: Path, root: Path, figures: Path, out: Path):
    """从受控目录读取实测数据，编译四份报告并检查页数和引用。"""
    import pymupdf

    base = project / "go2locomotion-reports"
    build = base / "build"
    build.mkdir(exist_ok=True)
    dest = out / "reports"
    dest.mkdir(parents=True, exist_ok=True)
    images = base / "figures"
    images.mkdir(exist_ok=True)
    for item in [*figures.glob("viewer/*.png"), *figures.glob("results/*.png")]:
        shutil.copy2(item, images / item.name)
    shutil.copy2(root / "failure" / "mujoco_push_01.png", images / "timeout.png")
    (build / "outcome.tex").write_text(_outcome(root, out / "model"))
    env = _toolchain(base)
    for name in ("m1", "m2", "m3", "final"):
        with (build / f"{name}.txt").open("w") as log:
            subprocess.run(
                [
                    "latexmk",
                    "-xelatex",
                    "-interaction=nonstopmode",
                    "-halt-on-error",
                    "-outdir=build",
                    f"{name}/{name}.tex",
                ],
                cwd=base,
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=True,
            )
        data = (build / f"{name}.log").read_text()
        if any(
            key in data
            for key in (
                "Overfull",
                "Missing character",
                "undefined references",
                "undefined citations",
            )
        ):
            raise ValueError(f"排版或引用需检查 {name}.log")
        path = build / f"{name}.pdf"
        with pymupdf.open(path) as pdf:
            text = [p.get_text().replace(" ", "") for p in pdf]
            if len(pdf) != {"m1": 1, "m2": 2, "m3": 15, "final": 20}[name] or any(
                "??" in t or len(t) < 100 for t in text
            ):
                raise ValueError(f"页数或文字异常 {name} {len(pdf)}")
            print(name, len(pdf))
        shutil.copy2(path, dest / path.name)
