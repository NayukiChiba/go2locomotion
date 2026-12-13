"""注册 Go2 对照实验与单次评估的参数。"""

import argparse
from pathlib import Path


def configure_evaluation(parser: argparse.ArgumentParser) -> None:
    """注册独立评估的权重列表、种子和输出目录。"""
    parser.add_argument(
        "checkpoints",
        type=Path,
        nargs="*",
        help="一份或多份策略权重，默认使用最近完成的训练",
    )
    parser.add_argument("--output", type=Path, help="新的评估目录，默认自动生成")
    parser.add_argument("--seed", type=int, help="首个评估种子")


def configure_study(parser: argparse.ArgumentParser) -> None:
    """为每个实验阶段仅注册可用选项。"""
    stages = parser.add_subparsers(dest="stage", required=True)
    for name, help_text in (
        ("collect", "采集配对摩擦轨迹"),
        ("identify", "训练并独立验证摩擦估计器"),
        ("prepare", "按校验清单导入 M3 复用的 15 份旧模型"),
        ("run", "完整训练、评估、汇总与回放"),
        ("audit", "审计陀螺仪零偏"),
        ("train", "按协议执行先导、恢复及新增训练"),
        ("batch", "按协议批量评估已有权重"),
        ("balance", "训练角速度调权组"),
        ("holdout", "评估并汇总独立噪声序列"),
        ("summarize", "只读取既有数据，校验并汇总"),
        ("verify", "从仿真轨迹复算逐回合指标和分段误差"),
        ("figures", "从已有表格和轨迹绘图"),
        ("replay", "从保存的仿真状态生成关键帧或视频"),
    ):
        command = stages.add_parser(name, help=help_text, description=help_text)
        command.add_argument(
            "--study", type=Path, help="实验根目录，默认使用 paths.study_dir"
        )
        command.add_argument(
            "--protocol",
            choices=("legacy", "m3", "adaptive"),
            default=argparse.SUPPRESS,
            help="覆盖配置中的实验协议",
        )
        if name == "prepare":
            command.add_argument(
                "--reference", type=Path, help="原始批次归档，默认取本地历史 raw 目录"
            )
        if name in ("batch", "holdout"):
            command.add_argument("--wait", action="store_true", help="等待训练完成")
        if name in ("train", "batch", "holdout"):
            command.add_argument(
                "--archive", type=Path, help="已挂载 Drive 上的归档目录"
            )
        if name in ("summarize", "verify", "replay"):
            command.add_argument(
                "--holdout", action="store_true", help="选择角速度补充对照"
            )
        if name == "replay":
            command.add_argument("--folder", help="回放分组，例如 main42 或 holdout/42")
            command.add_argument("--video", action="store_true", help="另存 MP4")
