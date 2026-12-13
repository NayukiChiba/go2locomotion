"""面向启动入口公开的应用操作。"""

from .delivery import deliver
from .go2_baseline import run_go2_baseline
from .go2_play import run_go2_play
from .go2_study import run_go2_evaluation, run_go2_study
from .go2_training import run_go2_training

__all__ = [
    "deliver",
    "run_go2_baseline",
    "run_go2_play",
    "run_go2_training",
    "run_go2_study",
    "run_go2_evaluation",
]
