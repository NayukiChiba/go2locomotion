"""复算训练、轨迹、摩擦验证和策略选择，拒绝不完整批次。"""

import csv
import hashlib
import json
import math
import struct
from functools import lru_cache
from itertools import product
from pathlib import Path

import numpy as np

from go2locomotion.domain.adaptation import identified, select_policy
from go2locomotion.domain.study import COMMANDS, SENSORS
from go2locomotion.domain.study_metrics import score_episode


def digest(path: Path) -> str:
    """以分块读取计算 SHA-256。"""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_rows(path):
    """读取带列名的实验数据。"""
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def require(test, reason):
    """校验失败时停止生成最终产物。"""
    if not test:
        raise ValueError(str(reason))


def _score(trace, row):
    for key, value in score_episode(trace.tolist(), row["scene"]).items():
        if isinstance(value, str):
            ok = value == row[key]
        else:
            ok = math.isclose(value, float(row[key]), abs_tol=5e-7, rel_tol=1e-6)
        require(ok, f"轨迹与指标不一致 {key} {row.get('run')} {row['eval_seed']}")


def verify_previous(raw, expected):
    """逐列复核历史、开发或主评估原始真值。"""
    hashed = lru_cache(None)(digest)
    total = 0
    for source in sorted(raw.rglob("episodes.csv")):
        if not (source.parent / "level.npz").is_file():
            continue
        rows = read_rows(source)
        for name, scenes in (("level", ("flat", "push")), ("slope", ("slope",))):
            with np.load(source.parent / f"{name}.npz") as data:
                a = data["trace"]
                require(
                    np.array_equal(data["commands"], np.asarray(COMMANDS, dtype="f")),
                    source,
                )
            group = [r for r in rows if r["scene"] in scenes]
            require(a.shape == (1000, len(group), 13), source)
            for col, row in enumerate(group):
                pt = raw / row["run"] / row["checkpoint"]
                require(hashed(pt) == row["sha256"], pt)
                _score(a[:, col], row)
                total += 1
    require(total == expected, f"{raw.name} 轨迹数 {total}")
    print("逐回合复核", raw.parent.name, total, flush=True)


def verify_id(root):
    """重算验证误差、接触分组和继续训练判据。"""
    gate = json.loads((root / "gate.json").read_text())
    for name, value in gate["hashes"].items():
        require(digest(root / name) == value, name)
    data = np.load(root / "samples.npz")
    design = data["design"]
    expected = list(product((42, 43, 44), (0.4, 0.9, 1.4), range(104, 110), range(10)))
    require(
        np.array_equal(design, expected)
        and data["observations"].shape == (1000, 540, 47),
        "摩擦数据划分",
    )
    truth = data["truth"]
    slip = data["slip"][:, :, [1, 0, 3, 2]]
    contact = data["contacts"]
    for r in gate["audit"]:
        use = design[:, 1] == r["mu"]
        v = slip[:, use][truth[:, use, 9:] > 0]
        mu = contact[use[contact[:, 0].astype(int)], 1]
        require(
            len(mu) == r["contacts"]
            and np.allclose(mu, r["mu"])
            and np.isclose(v.mean(), r["slip_m_s"]),
            "接触或滑移",
        )
    val = np.load(root / "validation.npz")
    idx = val["column"]
    keys = np.stack((val["step"], idx), axis=1)
    require(
        len(idx) == 256770
        and np.unique(keys, axis=0).shape == keys.shape
        and np.all((idx >= 0) & (idx < 540))
        and np.all(design[idx, 2] >= 107)
        and np.all((val["step"] >= 49) & (val["step"] < 1000))
        and np.array_equal(design[idx, 1], val["target"]),
        "验证窗口不符",
    )
    scores = []
    for r in read_rows(root / "errors.csv"):
        if r["group"] != "all":
            continue
        seed = int(r["seed"])
        diff = (val[r["model"]] - val["target"])[design[idx, 2] == seed]
        mae = float(abs(diff).mean())
        require(
            np.isclose(mae, float(r["mae"]))
            and np.isclose(np.sqrt((diff**2).mean()), float(r["rmse"])),
            "验证误差不符",
        )
        scores.append(dict(seed=seed, group="all", model=r["model"], mae=mae))
    require(identified(scores) and gate["passed"], "辨识验收失败")
    print("辨识窗口复核", len(idx), flush=True)


def verify_comparison(root, raw):
    """检查全部配对键、策略哈希、估计输入和回合指标。"""
    rows = read_rows(root / "comparison.csv")
    hashed = lru_cache(None)(digest)
    expected = set()
    for name, scenes, arms, first in [
        ("friction", ["friction"] * 3, ("balance", "live", "mean"), 87000),
        ("level", ["flat", "push"], ("balance", "live", "mean", "progress"), 88000),
        ("slope", ["slope"], ("balance", "live", "mean", "progress"), 88000),
    ]:
        data = np.load(root / f"{name}.npz")
        traces, mu, pred = data["trace"], data["mu"], data["pred"]
        group = [r for r in rows if r["trace"] == name]
        shape = 3 * len(arms) * len(scenes) * 20
        require(len(group) == shape and traces.shape == (1000, shape, 13), name)
        for i, r in enumerate(group):
            seed = int(r["seed"])
            arm = r["arm"]
            r["seed"] = seed
            run = f"adaptive{seed}" if arm in ("mean", "live") else f"{arm}{seed}"
            model = (root if arm in ("mean", "live") else raw) / run / "model_499.pt"
            require(hashed(model) == r["sha256"], model)
            require(
                i == int(r["column"])
                and seed == 42 + i // (len(arms) * len(scenes) * 20)
                and arm == arms[(i // (len(scenes) * 20)) % len(arms)]
                and r["scene"] == scenes[(i // 20) % len(scenes)]
                and r["sensor"] == SENSORS[(i // 10) % 2]
                and int(r["eval_seed"]) == first + i % 10,
                name,
            )
            require(np.isclose(mu[i], float(r["mu"])), name)
            if name == "friction":
                require(np.isclose(mu[i], (0.4, 0.9, 1.4)[(i // 20) % 3]), name)
            if arm in ("mean", "live"):
                length = round(float(r["duration_s"]) * 50)
                require(np.allclose(pred[:49, i], 0.9), "预热值异常")
                if length > 49:
                    require(
                        np.isclose(
                            abs(pred[49:length, i] - mu[i]).mean(), float(r["mae"])
                        ),
                        "在线误差异常",
                    )
                if arm == "mean":
                    require(np.allclose(pred[:, i], 0.9), "均值对照异常")
            expected.add((name, i))
            _score(traces[:, i], r)
    require(len(expected) == len(rows) == 1260, "闭环回合数异常")
    winner = select_policy(rows)
    require(
        json.loads((root / "selection.json").read_text())
        == dict(selected=winner, seed=42, episodes=1260),
        "选择结果不一致",
    )
    return winner


def check_images(folder, raw):
    """检查原生截图、源轨迹、权重和 PNG 像素尺寸。"""
    frames = read_rows(folder / "viewer" / "frames.csv")
    require(
        len(frames) == 12 and len(set(r["image"] for r in frames)) == 12, "截图不完整"
    )
    for r in frames:
        for path, key in [
            (folder / "viewer" / r["image"], "image_sha256"),
            (raw / r["trajectory"], "trajectory_sha256"),
            (raw / r["run"] / r["checkpoint"], "checkpoint_sha256"),
        ]:
            require(digest(path) == r[key], path)
    for image in folder.glob("*/*.png"):
        w, h = struct.unpack(">II", image.read_bytes()[16:24])
        require(w >= 1280 and h >= 720, image)
