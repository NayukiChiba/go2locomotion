"""只读检查实验，并从显式文件集合生成可离线复核的交付包。"""

import hashlib
import json
import re
import shutil
import tempfile
import zipfile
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


def _zip(files, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_suffix(".partial")
    with zipfile.ZipFile(partial, "w") as z:
        for name, path in sorted(files.items()):
            if path.suffix in (
                ".log",
                ".yaml",
                ".csv",
                ".json",
                ".txt",
                ".py",
                ".tex",
                ".md",
            ):
                data = path.read_text(errors="replace")
                require(
                    not re.search(
                        r"(?i)(?:gh[pousr]_[A-Za-z0-9]{30,}|sk-[\w-]{30,}|AIza[\w-]{30,}|[/]Users/[^/\s]+/|-----BEGIN .*[P]RIVATE KEY|(?:api_key|access_token|password)\s*[:=]\s*['\"]?[a-z0-9_-]{24,})",
                        data,
                    ),
                    f"疑似个人信息 {name}",
                )
            require(
                not path.is_symlink()
                and ".." not in Path(name).parts
                and not Path(name).is_absolute(),
                name,
            )
            info = zipfile.ZipInfo(name, (2026, 12, 13, 0, 0, 0))
            info.external_attr = 0o100644 << 16
            if path.suffix not in (".png", ".npz", ".pdf"):
                info.compress_type = zipfile.ZIP_DEFLATED
            with z.open(info, "w") as dst, path.open("rb") as src:
                shutil.copyfileobj(src, dst)
    with zipfile.ZipFile(partial) as z:
        for name, path in files.items():
            with z.open(name) as src:
                require(
                    hashlib.file_digest(src, "sha256").hexdigest() == digest(path), name
                )
    partial.replace(target)
    target.with_suffix(".zip.sha256").write_text(f"{digest(target)}  {target.name}\n")
    print(target, digest(target))


def archive(action, project, out, batch, legacy):
    """核验冻结文件集合。不同内容不得覆盖同一批次的清单。"""
    index = project / "outputs/runs/identification/freeze.json"
    files = _experiments(project, out, batch, legacy)
    checks = {k: digest(v) for k, v in sorted(files.items())}
    if index.exists():
        old = json.loads(index.read_text())["files"]
        for k in set(old) | set(checks):
            require(old.get(k) == checks.get(k), f"冻结文件变化 {k}")
    elif action == "package":
        raise ValueError("必须先完成 freeze")
    selected = _inspect(project, out, batch, legacy)
    if action == "verify":
        return
    import pymupdf

    for name, count in (("m1", 1), ("m2", 2), ("m3", 15), ("final", 20)):
        path = out / "reports" / f"{name}.pdf"
        with pymupdf.open(path) as pdf:
            require(
                len(pdf) == count and all("??" not in p.get_text() for p in pdf), path
            )
        files[f"reports/{name}.pdf"] = path
    if action == "freeze":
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
        return
    files[str(index.relative_to(project))] = index
    for path in _collect(
        project,
        [
            "README.md",
            "THIRD_PARTY_NOTICES.md",
            "tests/test_*.py",
            "go2locomotion-reports/*/*.tex",
            "go2locomotion-reports/bibliography/*.bib",
            "go2locomotion-reports/README.md",
            "docs/plan/*.md",
            "docs/requirements/*.md",
            "docs/deployment/*.md",
            "docs/deployment/colab/*.md",
        ],
    ):
        files[path.relative_to(project).as_posix()] = path
    for path in _collect(project / "go2locomotion-reports/figures", ["*.png"]):
        files["figures/" + path.name] = path
    files["figures/frames.csv"] = (
        project / "outputs/figures" / batch / "viewer/frames.csv"
    )
    for path in (out / "model").iterdir():
        files["model/" + path.name] = path
    identity = project / "go2locomotion-reports/identity.local.json"
    name = "匿名-赛道 A"
    if identity.exists():
        person = json.loads(identity.read_text())
        require(
            re.fullmatch(r"[0-9]{6,24}", person["id"])
            and re.fullmatch(r"[\u3400-\u9fff·A-Za-z ]{2,40}", person["name"]),
            "请检查本地学号及姓名",
        )
        name = f"{person['id']}-{person['name']}-赛道 A"
    with tempfile.TemporaryDirectory() as tmp:
        checksum = Path(tmp) / "SHA256SUMS"
        checksum.write_text(
            "".join(f"{digest(v)}  {k}\n" for k, v in sorted(files.items()))
        )
        files["SHA256SUMS"] = checksum
        _zip(files, out / f"{name}.zip")
