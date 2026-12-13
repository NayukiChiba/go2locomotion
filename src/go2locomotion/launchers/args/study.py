"""注册 Go2 对照实验与单次评估的参数。"""

import argparse
from pathlib import Path


def configure_evaluation(parser: argparse.ArgumentParser) -> None:
    """注册独立评估的权重列表、种子和输出目录。"""
    parser.add_argument(
        "checkpoints",
        type=Path,
        nargs="*",
        help="指定 baseline、improved 或权重路径，可同时比较多个。默认评估最近完成的训练",
    )
    parser.add_argument("--output", type=Path, help="新的评估目录，默认自动生成")
    parser.add_argument("--seed", type=int, help="首个评估种子")


def configure_study(parser: argparse.ArgumentParser, group: str) -> None:
    """按实验类型仅开放适用的阶段及参数。"""
    common = {
        "summarize": "复用已有评估记录生成统计表",
        "verify": "从轨迹复算分段误差与恢复时间",
        "figures": "使用汇总与复算结果绘图",
        "replay": "从保存的仿真状态生成关键帧或视频",
    }
    groups = {
        "ablation": {
            "train": "训练六组策略，自动复用已完成的训练",
            "eval": "配对评估六组策略并汇总",
            **common,
            "prepare": "可选，按校验清单导入五组历史模型",
        },
        "adaptive": {
            "collect": "用消融实验的策略采集配对摩擦轨迹",
            "identify": "训练并验证摩擦估计器",
            "train": "训练自适应策略",
            "eval": "比较闭环结果并选择策略",
            "export": "导出本次实验的入选策略",
            "smoke": "在独立环境核对本次导出的策略",
        },
        "study": {
            "run": "完整复现历史实验",
            "audit": "审计陀螺仪零偏",
            "train": "训练先导、主对照和动作平滑分支",
            "batch": "配对评估主对照和动作平滑分支",
            "balance": "训练角速度调权组",
            "holdout": "评估并汇总独立噪声序列",
            **common,
        },
    }
    stages = parser.add_subparsers(required=True)
    for name, description in groups[group].items():
        command = stages.add_parser(name, help=description, description=description)
        command.set_defaults(stage="batch" if name == "eval" else name)
        if group != "study":
            command.set_defaults(protocol=group)
        command.add_argument("--study", type=Path, help="本次实验的工作目录")
        if group == "adaptive" and name in ("collect", "eval", "export"):
            command.add_argument(
                "--source",
                type=Path,
                help="消融实验目录，默认 outputs/runs/ablation/raw",
            )
        if name == "prepare":
            command.add_argument(
                "--reference", type=Path, help="历史批次归档的原始目录"
            )
        if group != "adaptive" and name in ("eval", "batch", "holdout"):
            command.add_argument("--wait", action="store_true", help="等待训练完成")
        if name == "train" or (
            group != "adaptive" and name in ("eval", "batch", "holdout")
        ):
            command.add_argument(
                "--archive", type=Path, help="已挂载 Drive 上的归档目录"
            )
        if group == "study" and name in ("summarize", "verify", "replay"):
            command.add_argument(
                "--holdout", action="store_true", help="选择角速度补充对照"
            )
        if name == "replay":
            command.add_argument("--folder", help="回放分组，例如 main42")
            command.add_argument("--video", action="store_true", help="另存 MP4")
