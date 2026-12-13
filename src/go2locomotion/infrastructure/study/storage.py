"""映射已有的 Colab 训练目录、RSL-RL 文本日志与评估 CSV。"""

import csv
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

from go2locomotion.domain.study import COMMANDS, EPISODES, SENSORS, STEPS, Trial


def latest_checkpoint(
    runs_dir: Path, model_dir: Path, *, experiment: str | None = None
) -> Path:
    """按清单修改时间查找最近完成且仍保留最终权重的单次训练。"""
    manifests = sorted(
        runs_dir.glob("*/run.json"),
        key=lambda path: path.stat().st_mtime_ns,
        reverse=True,
    )
    for path in manifests:
        if experiment and not re.fullmatch(
            rf"{re.escape(experiment)}_\d{{8}}_\d{{6}}_\d{{6}}", path.parent.name
        ):
            continue
        try:
            manifest = json.loads(path.read_text())
        except (FileNotFoundError, json.JSONDecodeError):
            continue
        if not isinstance(manifest, dict) or manifest.get("completed") is not True:
            continue
        # 清单可能从云端下载，只取文件名，在本地对应目录内查找。
        saved = manifest.get("checkpoint")
        if not isinstance(saved, str) or not saved.endswith(".pt"):
            continue
        name = Path(saved).name
        checkpoint = model_dir / path.parent.name / name
        if checkpoint.is_file():
            return checkpoint
    if experiment:
        raise FileNotFoundError(
            f"未找到 {experiment} 的标准训练终点。自定义输出目录请直接指定 .pt 路径"
        )
    raise FileNotFoundError(
        "未找到已完成训练的检查点，请先运行 python main.py train 或用 python main.py eval <权重路径> 指定权重"
    )


def training_manifest(checkpoint: Path, runs_dir: Path, model_dir: Path) -> dict:
    """读取同目录的训练清单，或按标准权重目录映射到对应日志目录。"""
    path = checkpoint.parent / "run.json"
    if not path.is_file() and checkpoint.is_relative_to(model_dir):
        path = runs_dir / checkpoint.parent.relative_to(model_dir) / "run.json"
    return json.loads(path.read_text())


def _curves(log: Path, num_envs: int):
    fields = {
        "reward": "Mean reward",
        "episode_length": "Mean episode length",
        "training_xy": "Metrics/twist/error_vel_xy",
        "training_yaw": "Metrics/twist/error_vel_yaw",
        "gait": "Episode_Reward/foot_gait",
        "action_cost": "Episode_Reward/action_rate_l2",
    }
    parts = re.split(r"Learning iteration\s+(\d+)/\d+", log.read_text())[1:]
    for index, block in zip(parts[::2], parts[1::2], strict=True):
        metrics = dict(re.findall(r"^\s*([\w /_]+):\s+([-\d.]+)", block, flags=re.M))
        yield {
            "iteration": int(index),
            "steps": (int(index) + 1) * num_envs * 24,
            **{k: float(metrics[v]) if v in metrics else "" for k, v in fields.items()},
        }


@dataclass(frozen=True)
class FileStudyStore:
    """把一个批次的训练日志和评估数据映射到文件系统。

    Attributes:
        root: 实验根目录。
    """

    root: Path

    def prepare(self) -> None:
        """保存首次运行的仓库与依赖信息。"""
        self.root.mkdir(parents=True, exist_ok=True)
        revision = self.root / "revision.txt"
        if not revision.exists():
            result = subprocess.run(
                ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
            )
            revision.write_text(result.stdout)
        versions = self.root / "versions.txt"
        if not versions.exists():
            result = subprocess.run(
                [sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True
            )
            if result.returncode:
                result = subprocess.run(
                    ["uv", "pip", "freeze", "--python", sys.executable],
                    capture_output=True,
                    text=True,
                    check=True,
                )
            versions.write_text(result.stdout)

    def import_reference(
        self, trials: tuple[Trial, ...], source: Path, checks: Path
    ) -> None:
        """只读复用旧批次。解包时只读出指定的纯文本日志。"""
        if (
            source == self.root
            or source in self.root.parents
            or self.root in source.parents
        ):
            raise ValueError("请使用独立于原始归档的新批次目录")
        expected = {line[66:]: line[:64] for line in checks.read_text().splitlines()}
        self.root.mkdir(parents=True, exist_ok=True)
        for trial in trials:
            name = trial.name
            dst = self.root / name
            dst.mkdir(exist_ok=True)
            for file in ("run.json", trial.checkpoint):
                key = f"{name}/{file}"
                target = dst / file
                original = target if target.exists() else source / key
                if self.digest(original) != expected.get(key):
                    raise ValueError(f"历史文件校验失败 {original}")
                if not target.exists():
                    self._copy(original, dst)
            bundle = source / (name + ".tar.gz")
            if self.digest(bundle) != expected.get(bundle.name):
                raise ValueError(f"历史日志包校验失败 {bundle}")
            log = self.root / (name + ".log")
            with tarfile.open(bundle) as tar:
                info = tar.getmember(log.name)
                if not info.isfile():
                    raise ValueError(f"归档日志异常 {log}")
                with tar.extractfile(info) as stream:
                    data = stream.read()
            if log.exists() and log.read_bytes() != data:
                raise FileExistsError(f"已有不同的训练日志 {log}")
            log.write_bytes(data)
            print(f"已核对并导入 {name}", flush=True)

    def manifest(self, trial: Trial) -> dict | None:
        """读取清单，允许尚未开始的分段。"""
        path = self.root / trial.name / "run.json"
        return json.loads(path.read_text()) if path.is_file() else None

    def checkpoint(self, trial: Trial) -> Path:
        """按当前根目录定位权重，兼容从 Colab 下载的清单。"""
        path = self.root / trial.name / trial.checkpoint
        if not path.is_file():
            raise FileNotFoundError(path)
        return path

    def digest(self, path: Path) -> str:
        """计算 SHA-256，用于核对轨迹和模型的对应关系。"""
        with path.open("rb") as file:
            return hashlib.file_digest(file, "sha256").hexdigest()

    def history(self, trial: Trial) -> list[dict]:
        """解析训练器逐轮输出。"""
        return list(_curves(self.root / (trial.name + ".log"), trial.num_envs))

    def episodes(self, label: str) -> list[dict] | None:
        """读取评估器写出的逐回合表。"""
        path = self.root / label / "episodes.csv"
        if not path.is_file():
            return None
        with path.open(newline="") as f:
            return list(csv.DictReader(f))

    def traces(
        self, label: str, group: tuple[Trial, ...], seed: int
    ) -> Iterator[tuple[tuple[str, str, str, int], list[list[float]]]]:
        """复用仿真器的列顺序，每个文件只解压一次。"""
        import numpy as np

        for file, scenes in (("level", ("flat", "push")), ("slope", ("slope",))):
            with np.load(
                self.root / label / (file + ".npz"), allow_pickle=False
            ) as archive:
                trace = archive["trace"]
                if not np.array_equal(
                    archive["commands"], np.asarray(COMMANDS, dtype=np.float32)
                ):
                    raise ValueError(f"{label}/{file} 指令错位")
            keys = [
                (trial.name, scene, sensor, seed + i)
                for trial in group
                for scene in scenes
                for sensor in SENSORS
                for i in range(EPISODES)
            ]
            if trace.shape != (STEPS, len(keys), 13):
                raise ValueError(f"{label}/{file} 轨迹形状不符 {trace.shape}")
            for col, key in enumerate(keys):
                yield key, trace[:, col].tolist()

    def save(self, folder: str, tables: dict[str, list[dict]]) -> None:
        """在所有校验结束后写出结果。"""
        dest = self.root / folder
        dest.mkdir(parents=True, exist_ok=True)
        for name, rows in tables.items():
            with (dest / (name + ".csv")).open("w", newline="") as file:
                writer = csv.DictWriter(file, fieldnames=rows[0])
                writer.writeheader()
                writer.writerows(rows)

    @staticmethod
    def check_archive(destination: Path) -> None:
        """确认归档指向已挂载的 Google Drive，防止写入临时磁盘。"""
        if not os.path.ismount(
            "/content/drive"
        ) or not destination.resolve().is_relative_to("/content/drive/MyDrive"):
            raise RuntimeError("请挂载 /content/drive 并选择 MyDrive 内的归档目录")
        destination.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def backup_checkpoint(path: Path, destination: Path) -> None:
        """同步已完成写入的检查点和哈希，保留中断时的恢复依据。"""
        FileStudyStore.check_archive(destination)
        store = FileStudyStore(path.parent)
        target = destination / path.name
        digest = store.digest(path)
        if target.exists() and store.digest(target) != digest:
            raise FileExistsError(f"拒绝覆盖不同的检查点 {target}")
        if not target.exists():
            store._copy(path, destination)
        marker = destination / (path.name + ".sha256")
        if marker.is_file() and marker.read_text() == digest + "  " + path.name + "\n":
            return
        tmp = marker.with_suffix(".partial")
        tmp.write_text(digest + "  " + path.name + "\n")
        tmp.replace(marker)
        # 中途清单与最终清单分开，避免把尚在训练的权重当作完成记录。
        if (path.parent / "run.json").is_file():
            store._copy(path.parent / "run.json", destination, name="progress.json")
        log = path.parent.with_name(path.parent.name + ".log")
        if log.is_file():
            store._copy(log, destination, name="progress.log")

    def archive(self, label: str, destination: Path) -> None:
        """校验挂载并归档权重、训练日志或评估轨迹，最后写完成清单。"""
        dest = destination / label
        self.check_archive(dest)
        source = self.root / label
        if (source / "run.json").is_file():
            for path in sorted(source.glob("model_*.pt")):
                self.backup_checkpoint(path, dest)
            bundle = self.root / (label + ".tar.gz")
            with tarfile.open(bundle, "w:gz") as tar:
                tar.add(self.root / (label + ".log"), arcname=label + ".log")
                for p in source.iterdir():
                    if p.suffix not in (".pt", ".partial"):
                        tar.add(p, arcname=label + "/" + p.name)
            self._copy(bundle, destination)
            self._copy(source / "run.json", dest)
            return
        log = self.root / (label + ".eval.txt")
        for path in source.iterdir():
            if path.is_file() and path.name != "episodes.csv":
                self._copy(path, dest)
        if log.is_file():
            self._copy(log, dest)
        self._copy(source / "episodes.csv", dest)

    def _copy(self, path: Path, dest: Path, *, name: str | None = None) -> None:
        target = dest / (name or path.name)
        temporary = target.with_name(target.name + ".partial")
        shutil.copyfile(path, temporary)
        if self.digest(temporary) != self.digest(path):
            raise OSError(f"归档校验失败 {target}")
        temporary.replace(target)
