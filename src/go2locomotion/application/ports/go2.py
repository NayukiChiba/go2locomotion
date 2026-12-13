"""定义 Go2 用例请求及其仿真和训练端口。"""

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from go2locomotion.domain.go2 import SimulationPlan, TrainingPlan


@dataclass(frozen=True)
class TrainingRun:
    """将领域计划与本次运行资源关联起来。

    Attributes:
        plan: 训练任务及参数。
        device: 执行训练的设备标识。
        output: 本分段新建的产物目录。
        resume: 上一分段检查点，新训练时为空。
        model_output: 可选的独立检查点目录。
        checkpoint_backup: 每次保存时同步写入的持久化目录。
    """

    plan: TrainingPlan
    device: str
    output: Path
    resume: Path | None
    model_output: Path | None = None
    checkpoint_backup: Path | None = None


type SimulationBackend = Callable[
    [SimulationPlan, str, Path | None, bool], dict[str, object]
]
type TrainingBackend = Callable[[TrainingRun], dict[str, object]]
