"""从六组配对评估中选择一条实际记录的姿态序列。"""

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from go2locomotion.domain.study import (
    ABLATION_METHODS,
    DT,
    EPISODES,
    SCENES,
    SENSORS,
    STEPS,
)

FRAME_DT = 5 * DT
FRAMES = STEPS // 5


@dataclass(frozen=True)
class Playback:
    """标识一个已完成的消融实验回合，时间单位为秒。"""

    method: str
    seed: int
    scene: str
    sensor: str
    eval_seed: int
    at: float | None = None

    @property
    def run(self) -> str:
        """返回训练目录名。"""
        return f"{self.method}{self.seed}"

    @property
    def archive(self) -> str:
        """返回评估器写出的场景文件名。"""
        return "slope" if self.scene == "slope" else "level"

    def column(self, rows: list[dict[str, str]]) -> int:
        """核对评估顺序，qpos 每十个回合只保留首个回合。"""
        scenes = ("slope",) if self.scene == "slope" else ("flat", "push")
        entries = [r for r in rows if r["scene"] in scenes]
        columns = [(m, s, n) for m in ABLATION_METHODS for s in scenes for n in SENSORS]
        col = columns.index((self.method, self.scene, self.sensor))
        if len(entries) != len(columns) * EPISODES:
            raise ValueError("消融实验轨迹对应的回合数不符")
        row = entries[col * EPISODES]
        if (
            row["run"],
            row["scene"],
            row["sensor"],
            int(row["eval_seed"]),
            row["completed"],
        ) != (self.run, self.scene, self.sensor, self.eval_seed, "1"):
            raise ValueError("轨迹顺序不符或所选回合提前终止")
        return col


def play_episode(
    batch: Path, selection: Playback, show: Callable[[Path, Playback], None]
) -> None:
    """验证所选场景与起始帧，再打开本地查看器。"""
    if (
        selection.scene not in SCENES
        or selection.sensor not in SENSORS
        or selection.method not in ABLATION_METHODS
        or selection.seed < 0
    ):
        raise ValueError("回放参数与六组协议不符")
    if selection.at is not None and not 0 <= selection.at < STEPS * DT:
        raise ValueError("回放时间必须在 0 到 20 秒之间，不含 20 秒")
    show(batch, selection)
