"""对照实验依赖的训练、仿真、存储与展示端口。"""

from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from go2locomotion.domain.study import StudyPlan, Trial

type Evaluator = Callable[[tuple[Path, ...], Path, int], None]


class StudyStore(Protocol):
    """访问一个实验根目录，隐藏清单、CSV、日志和权重的存储细节。"""

    def prepare(self) -> None:
        """创建批次并记录依赖及代码版本。"""
        ...

    def import_reference(
        self, trials: tuple[Trial, ...], source: Path, checks: Path
    ) -> None:
        """根据归档哈希导入指定终点、清单和日志。"""
        ...

    def manifest(self, trial: Trial) -> dict | None:
        """读取已存在的训练清单。"""
        ...

    def checkpoint(self, trial: Trial) -> Path:
        """定位并检查训练终点权重。"""
        ...

    def digest(self, path: Path) -> str:
        """计算权重的内容标识。"""
        ...

    def history(self, trial: Trial) -> list[dict]:
        """读取每次 PPO 更新的训练指标。"""
        ...

    def episodes(self, label: str) -> list[dict] | None:
        """读取指定组的逐回合记录。"""
        ...

    def traces(
        self, label: str, group: tuple[Trial, ...], seed: int
    ) -> Iterator[tuple[tuple[str, str, str, int], list[list[float]]]]:
        """按模型、场景、噪声和回合种子读取首个回合的仿真真值。"""
        ...

    def save(self, folder: str, tables: dict[str, list[dict]]) -> None:
        """写出一组具名结果表。"""
        ...

    def archive(self, label: str, destination: Path) -> None:
        """复制评估结果并验证完整性。"""
        ...


@dataclass(frozen=True)
class StudyServices:
    """注入对照实验所需的外部操作。

    Attributes:
        store: 当前实验的存储。
        train: 执行一段独立训练。
        evaluate: 评估一组检查点。
        audit: 验证陀螺仪零偏实现。
        figures: 从已汇总的数据绘图。
        replay: 按指定分组生成关键帧或视频。
        wait: 等待上游训练写完。
    """

    store: StudyStore
    train: Callable[[Trial], None]
    evaluate: Evaluator
    audit: Callable[[], None]
    figures: Callable[[StudyPlan], None]
    replay: Callable[[str, bool], None]
    wait: Callable[[], None]
