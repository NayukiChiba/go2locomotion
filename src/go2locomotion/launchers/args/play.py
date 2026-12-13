"""本地 MuJoCo 回放选项。"""

import argparse

from go2locomotion.domain.study import M3_METHODS, SCENES, SENSORS


def configure_play(parser: argparse.ArgumentParser) -> None:
    """注册 M3 配对实验的选择条件。"""
    parser.add_argument("--method", choices=M3_METHODS, help="训练方法")
    parser.add_argument("--seed", type=int, help="训练种子")
    parser.add_argument("--scene", choices=SCENES, help="平地、侧推或上坡")
    parser.add_argument("--sensor", choices=SENSORS, help="仅白噪声或附加漂移")
    parser.add_argument("--at", type=float, help="从指定秒暂停开始，空格继续")
