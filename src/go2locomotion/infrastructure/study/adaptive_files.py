"""从独立分组误差表检查辨识门槛和训练终点。"""

import csv
import hashlib
import json
from pathlib import Path
from shutil import copy2

from go2locomotion.domain.adaptation import identified


class AdaptiveFiles:
    """保存自适应分段与验证记录。"""

    def approved(self, root: Path) -> Path:
        """按验证表重算三个种子的两个严格不等式。"""
        report = json.loads((root / "gate.json").read_text())
        path = root / "estimator.pt"
        for p in (path, root / "errors.csv"):
            if hashlib.sha256(p.read_bytes()).hexdigest() != report["hashes"][p.name]:
                raise ValueError(f"辨识文件已变更 {p.name}")
        with (root / "errors.csv").open(newline="") as stream:
            scores = [
                {**r, "mae": float(r["mae"]), "seed": int(r["seed"])}
                for r in csv.DictReader(stream)
            ]
        if not report["passed"] or not identified(scores):
            raise ValueError("辨识未通过")
        return path

    def finish(
        self, output: Path, archive: Path | None, estimator: Path, seed: int, count: int
    ) -> None:
        """复查分段状态、权重和估计器指纹。"""
        meta = json.loads((output / "run.json").read_text())
        if not (
            meta["completed"]
            and meta["completed_iterations"] == count
            and meta["seed"] == seed
            and meta["actor_dim"] == 48
            and meta["estimator_sha256"]
            == hashlib.sha256(estimator.read_bytes()).hexdigest()
            and (output / f"model_{count - 1}.pt").exists()
        ):
            raise ValueError(f"分段未完成或估计器不一致 {output.name}")
        if archive:
            (archive / output.name).mkdir(parents=True, exist_ok=True)
            copy2(output / "run.json", archive / output.name / "run.json")
            copy2(output.with_suffix(".log"), archive / f"{output.name}.log")
        print(output.name, meta["estimation"], flush=True)
