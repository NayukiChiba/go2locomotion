"""按辨识验收结果调度固定预算的策略训练。"""

from collections.abc import Callable
from pathlib import Path
from typing import Protocol


class AdaptiveStore(Protocol):
    """自适应策略所需的存储操作。"""

    def approved(self, root: Path) -> Path:
        """核实独立验证结果和估计器。"""
        ...

    def finish(
        self, output: Path, archive: Path | None, estimator: Path, seed: int, count: int
    ) -> None:
        """验证分段清单并归档。"""
        ...


def train_adaptive(
    root: Path, archive: Path | None, config, train: Callable, store: AdaptiveStore
) -> None:
    """检查先导恢复后逐个训练正式种子。

    Args:
        root: 独立实验目录。
        archive: 可选的外部归档。
        config: 按模块加载的实验参数。
        train: 执行单个分段的适配器。
        store: 校验模型和归档的实现。
    """
    estimator = store.approved(root)
    for name, seed, envs, iters, resume in [
        ("pilot", config.pilot_seed, config.pilot_envs, config.pilot_iterations, None),
        (
            "resume",
            config.pilot_seed,
            config.pilot_envs,
            config.resume_iterations,
            root / "pilot" / f"model_{config.pilot_iterations - 1}.pt",
        ),
        *(
            (f"adaptive{s}", s, None, None, None)
            for s in config.identification.policies
        ),
    ]:
        output = root / name
        if not output.exists():
            train(
                output,
                seed,
                envs,
                iters,
                resume,
                estimator,
                archive / name if archive else None,
            )
        count = (config.pilot_iterations if resume else 0) + (iters or 500)
        store.finish(output, archive, estimator, seed, count)
