"""复算实验指标，核对策略权重、仿真轨迹和冻结清单。"""

import json
from pathlib import Path

from .evidence import (
    check_images,
    digest,
    read_rows,
    require,
    verify_comparison,
    verify_id,
    verify_previous,
)


def _frozen_files(index: Path):
    """保留原始实验清单，仅在源码有新版本时应用对应的哈希差异。"""
    files = json.loads(index.read_text())["files"]
    revision = index.with_name("source-revision.json")
    if revision.exists():
        changes = json.loads(revision.read_text())
        require(changes["base_sha256"] == digest(index), "源码版本与冻结索引不匹配")
        for name, checksum in changes["files"].items():
            path = Path(name)
            require(
                name == "pyproject.toml"
                or (name == "main.py" and name in files and checksum is not None)
                or (
                    path.is_relative_to("src")
                    and ".." not in path.parts
                    and path.suffix == ".py"
                ),
                f"非源码文件不能变更 {name}",
            )
            if checksum is None:
                del files[name]
            else:
                files[name] = checksum
    return files


def _collect(root, patterns):
    return {
        p
        for pat in patterns
        for p in root.glob(pat)
        if p.is_file()
        and not p.is_symlink()
        and not any(part.startswith(".") for part in p.relative_to(root).parts)
    }


def _experiments(project, out, batch, legacy):
    files = set()
    for name in (legacy, batch):
        run = project / "outputs" / "runs" / name
        files.update(
            _collect(
                run,
                [
                    "SHA256SUMS",
                    "revision.txt",
                    "swanlab.csv",
                    "raw/*/model_*.pt",
                    "raw/*/run.json",
                    "raw/*/episodes.csv",
                    "raw/*/*.npz",
                    "raw/holdout/*/*.npz",
                    "raw/holdout/*/episodes.csv",
                    "raw/*.log",
                ],
            )
        )
        files.update(
            _collect(project / "outputs" / "figures" / name, ["*/*.png", "*/*.csv"])
        )
    root = project / "outputs/runs/identification"
    files.update(
        _collect(
            root,
            [
                "*.npz",
                "*.csv",
                "*.log",
                "estimator.pt",
                "gate.json",
                "collection.json",
                "selection.json",
                "*/run.json",
                "*/model_*.pt",
                "failure/*.png",
                "content/collect.log",
                "content/identify.log",
                "clean.json",
                "drive.json",
            ],
        )
    )
    files.update(_collect(out, ["model/*"]))
    files.update(
        _collect(
            project,
            [
                "configs/**/*.yaml",
                "configs/**/*.py",
                "src/**/*.py",
                "pyproject.toml",
                "main.py",
            ],
        )
    )
    return {p.relative_to(project).as_posix(): p for p in files}


def _inspect(project, out, batch, legacy):
    import numpy as np
    import torch

    from go2locomotion.domain.study import Trial
    from go2locomotion.domain.study_metrics import score_episode

    from .portable import load_actor
    from .study.storage import FileStudyStore

    raw = project / "outputs/runs" / batch / "raw"
    root = project / "outputs/runs/identification"
    folder = project / "outputs/figures" / batch
    verify_previous(project / "outputs/runs" / legacy / "raw", 1620)
    verify_previous(raw, 1440)
    check_images(folder, raw)
    verify_id(root)
    selected = verify_comparison(root, raw)
    curves = read_rows(folder / "results/training.csv")
    require(len(curves) == 9000, "主实验迭代不完整")
    runs = read_rows(folder / "results/runs.csv")
    require(len(runs) == 18 and len({r["run"] for r in runs}) == 18, "主实验模型缺失")
    for r in runs:
        name = r["run"]
        require(digest(raw / name / "model_499.pt") == r["sha256"], name)
        t = Trial(name[:-2], int(r["seed"]), 500, 512)
        history = FileStudyStore(raw).history(t)
        saved = [a for a in curves if a["run"] == name]
        require(len(history) == len(saved) == 500, name)
        for actual, record in zip(history, saved, strict=True):
            require(
                all(str(v) == record[k] for k, v in actual.items()), f"日志不符 {name}"
            )
    for name, iterations, steps in [
        ("pilot", 6, 9216),
        ("resume", 10, 15360),
        *((f"adaptive{s}", 500, 6144000) for s in (42, 43, 44)),
    ]:
        run = json.loads((root / name / "run.json").read_text())
        require(
            run["completed"]
            and run["completed_iterations"] == iterations
            and run["cumulative_env_steps"] == steps
            and run["actor_dim"] == 48
            and run["critic_dim"] == 74,
            name,
        )
        checkpoint = root / name / f"model_{iterations - 1}.pt"
        net, state = load_actor(checkpoint)
        require(
            net.mean.shape[1] == 48
            and state["digest"] == digest(root / "estimator.pt"),
            name,
        )
        if iterations == 500:
            trial = Trial("adaptive", run["seed"], 500, 512)
            records = FileStudyStore(root).history(trial)
            require([r["iteration"] for r in records] == list(range(500)), name)
    model = out / "model"
    reference = (
        (raw if selected == "progress" else root) / f"{selected}42" / "model_499.pt"
    )
    info = json.loads((model / "smoke.json").read_text())
    require(
        info["sha256"] == digest(reference) == digest(model / "model_499.pt")
        and info["frames"] == 1000
        and info["completed"] == 1
        and 0 <= info["max_abs"] <= 1e-5,
        "独立环境验收未通过",
    )
    real = score_episode(np.load(model / "smoke.npy").tolist(), "flat")
    require(all(real[k] == info[k] for k in real), "独立回合记录不一致")
    original, _ = load_actor(reference)
    jit = torch.jit.load(str(model / "actor.jit"), map_location="cpu")
    x = original.mean + original.std * torch.randn(
        64, original.mean.shape[1], generator=torch.Generator().manual_seed(42)
    )
    torch.testing.assert_close(jit(x), original(x), rtol=0, atol=1e-5)
    require(
        json.loads((root / "clean.json").read_text())["completed_iterations"] == 2,
        "独立训练验证缺失",
    )
    drive = json.loads((root / "drive.json").read_text())
    expected = set(
        "samples.npz collection.json validation.npz estimator.pt epochs.csv errors.csv selection.json comparison.csv statistics.csv friction.npz level.npz slope.npz clean.json gate.json".split()
    )
    for run_id, last in (
        ("pilot", 5),
        ("resume", 9),
        ("adaptive42", 499),
        ("adaptive43", 499),
        ("adaptive44", 499),
    ):
        expected.update(
            [f"{run_id}/model_{last}.pt", f"{run_id}/run.json", f"{run_id}.log"]
        )
    require(set(drive) == expected, "Drive 证据文件不完整")
    for key, value in drive.items():
        require(
            (root / key).resolve().is_relative_to(root.resolve())
            and digest(root / key) == value,
            f"Drive 摘要不符 {key}",
        )
    print("策略与闭环复核", selected, 1260, flush=True)
    return selected


def verify_experiments(
    project: Path, out: Path, batch: str, legacy: str, *, freeze: bool
):
    """复核实验数据和策略，仅在首次冻结时创建清单。"""
    index = project / "outputs/runs/identification/freeze.json"
    files = _experiments(project, out, batch, legacy)
    checks = {k: digest(v) for k, v in sorted(files.items())}
    if index.exists():
        expected = _frozen_files(index)
        for name in expected.keys() | checks.keys():
            require(expected.get(name) == checks.get(name), f"冻结文件变化 {name}")
    selected = _inspect(project, out, batch, legacy)
    if freeze:
        if not index.exists():
            with index.open("x") as stream:
                json.dump(
                    dict(
                        selected=selected,
                        seed=42,
                        legacy=1620,
                        development=360,
                        main=1080,
                        collection=540,
                        paired=1260,
                        files=checks,
                    ),
                    stream,
                    indent=2,
                    sort_keys=True,
                )
                stream.write("\n")
        print("冻结文件", len(checks), digest(index))
