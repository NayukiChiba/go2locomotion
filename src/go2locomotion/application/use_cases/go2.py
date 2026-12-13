"""执行 Go2 仿真验收及 PPO 训练用例。"""

from pathlib import Path

from go2locomotion.application.ports.go2 import (
    SimulationBackend,
    TrainingBackend,
    TrainingRun,
)
from go2locomotion.domain.go2 import SimulationPlan


def check_go2(
    plan: SimulationPlan,
    device: str,
    simulate: SimulationBackend,
    *,
    checkpoint: Path | None = None,
    audit: bool = False,
) -> dict[str, object]:
    """在注入的仿真后端执行验收计划。

    Args:
        plan: 包含任务和控制步数的仿真计划。
        device: 期望运行的设备。
        simulate: 实现仿真计划并返回验收记录的后端。
        checkpoint: 可选的本项目策略检查点。
        audit: 是否收集逐步奖励的输入与分项。

    Returns:
        本次仿真的验收记录。
    """
    return simulate(plan, device, checkpoint, audit)


def train_go2(run: TrainingRun, train: TrainingBackend) -> dict[str, object]:
    """以规范化的路径将训练分段交给后端执行。

    Args:
        run: 训练计划、运行资源和可选恢复点。
        train: 执行计划并返回分段记录的后端。

    Returns:
        本分段的训练记录。
    """
    request = TrainingRun(
        plan=run.plan,
        checkpoint_backup=run.checkpoint_backup,
        device=run.device,
        output=run.output.expanduser().resolve(),
        resume=run.resume.expanduser().resolve() if run.resume is not None else None,
        model_output=run.model_output.expanduser().resolve()
        if run.model_output is not None
        else None,
    )
    return train(request)
