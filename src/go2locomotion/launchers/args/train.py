"""Go2 训练命令的参数。"""

import argparse
from pathlib import Path

from go2locomotion.api import PRESETS
from go2locomotion.domain.go2 import GYROSCOPE_MODES


def configure_train(parser: argparse.ArgumentParser) -> None:
    """注册每段训练的资源、方法、输入检查点和输出目录。"""
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument(
        "preset",
        choices=tuple(PRESETS),
        nargs="?",
        help="基线或改进策略，各训练 500 轮。省略时默认短训 10 轮",
    )
    selection.add_argument("--experiment", help="实验配置文件名，省略 .yaml")
    parser.add_argument("--device")
    parser.add_argument("--num-envs", type=int)
    parser.add_argument("--iterations", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--mode", choices=GYROSCOPE_MODES)
    parser.add_argument(
        "--action-rate-factor",
        type=float,
        help="基线动作变化惩罚的倍率，用于奖励敏感性实验",
    )
    parser.add_argument("--output", type=Path, help="本分段的新目录，默认自动生成")
    parser.add_argument("--model-output", type=Path, help="本分段的独立检查点目录")
    parser.add_argument("--resume", type=Path, help="上个分段的本项目检查点")
    parser.add_argument(
        "--swanlab-mode",
        choices=("online", "offline"),
        help="覆盖 configs/swanlab.yaml 中的训练日志模式",
    )
