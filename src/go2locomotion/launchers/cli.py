"""注册程序子命令并将参数交给应用接口。"""

import argparse
import os
import sys
from contextlib import contextmanager
from pathlib import Path

from configs import paths, read_secret
from go2locomotion.api import (
    PRESETS,
    check_policy,
    download_experiments,
    export_policy,
    run_go2_baseline,
    run_go2_evaluation,
    run_go2_play,
    run_go2_study,
    run_go2_training,
    verify_study,
)
from go2locomotion.launchers.args.download import configure_download
from go2locomotion.launchers.args.go2 import configure_go2
from go2locomotion.launchers.args.play import configure_play
from go2locomotion.launchers.args.study import (
    configure_evaluation,
    configure_study,
)
from go2locomotion.launchers.args.train import configure_train


@contextmanager
def _simulation_environment(args: argparse.Namespace):
    """在导入仿真依赖前补齐进程默认值，不改变回放或复核环境。"""
    if args.command not in {"go2", "train", "eval", "evaluate", "smoke"} and not (
        args.command == "adaptive" and args.stage in {"collect", "batch", "smoke"}
    ):
        yield
        return

    defaults = {"OMP_NUM_THREADS": "2"}
    if sys.platform.startswith("linux"):
        defaults["MUJOCO_GL"] = "egl"
    added = {key: value for key, value in defaults.items() if key not in os.environ}
    try:
        os.environ.update(added)
        backend = os.environ.get("MUJOCO_GL", "系统默认")
        threads = os.environ["OMP_NUM_THREADS"]
        print(
            f"MuJoCo 渲染使用 {backend}，OpenMP 线程数为 {threads}",
            file=sys.stderr,
            flush=True,
        )
        yield
    finally:
        for key in added:
            os.environ.pop(key, None)


def run_cli() -> None:
    """解析命令行并运行对应的应用操作。"""
    parser = argparse.ArgumentParser(description="Unitree Go2 速度跟踪与策略评估")
    commands = parser.add_subparsers(dest="command")
    commands.add_parser("setup", help="检测平台和 CUDA，自动安装可用依赖")
    go2 = commands.add_parser("go2", help="验证 Go2 基线")
    configure_go2(go2)
    go2.set_defaults(handler=run_go2_baseline)
    train = commands.add_parser("train", help="单次训练，可选 baseline 或 improved")
    configure_train(train)
    train.set_defaults(handler=run_go2_training)
    download = commands.add_parser(
        "download", help="下载复核所需的权重、轨迹和 MuJoCo 回放模型"
    )
    configure_download(download)
    download.set_defaults(handler=download_experiments)
    play = commands.add_parser("play", help="在 MuJoCo 窗口回放轨迹")
    configure_play(play)
    play.set_defaults(handler=run_go2_play)
    evaluation = commands.add_parser(
        "eval", aliases=["evaluate"], help="评估指定权重或最近完成的训练"
    )
    configure_evaluation(evaluation)
    evaluation.set_defaults(handler=run_go2_evaluation)
    for name, description in (
        ("ablation", "六组消融实验，按三个种子训练和配对评估"),
        ("adaptive", "摩擦辨识与自适应策略实验"),
        ("study", "复现历史对照和补充实验"),
    ):
        group = commands.add_parser(name, help=description, description=description)
        configure_study(group, name)
        group.set_defaults(handler=run_go2_study)
    commands.add_parser("export", help="重新导出归档的入选策略").set_defaults(
        handler=export_policy
    )
    commands.add_parser("smoke", help="在仿真中复测归档策略").set_defaults(
        handler=check_policy
    )
    commands.add_parser("verify", help="复算实验并核对冻结数据与权重").set_defaults(
        handler=verify_study
    )
    commands.add_parser("freeze", help="校验并冻结全部实验数据").set_defaults(
        handler=verify_study, freeze=True
    )
    args = parser.parse_args()

    if args.command == "setup":
        from go2locomotion.launchers.setup import run_setup

        run_setup([])
        return
    if args.command is None:
        parser.print_help()
        return

    try:
        if (
            args.command == "play"
            and sys.platform == "darwin"
            and not os.environ.get("MJPYTHON_BIN")
        ):
            # macOS 的原生查看器需要在主线程运行，保留当前虚拟环境和参数。
            launcher = Path(sys.executable).with_name("mjpython")
            if not launcher.is_file():
                raise RuntimeError("请先运行 uv sync")
            os.execv(str(launcher), [str(launcher), *sys.argv])
        options = vars(args).copy()
        handler = options.pop("handler")
        options.pop("command")
        if args.command == "train":
            preset = options.pop("preset")
            if preset:
                options["experiment"] = PRESETS[preset]
            if options["swanlab_mode"] is None:
                options["swanlab_mode"] = (
                    read_secret("WHU_SWANLAB_TRAINING_MODE", env_file=paths.env_file)
                    or "offline"
                )
        with _simulation_environment(args):
            handler(**options)
    except KeyboardInterrupt:
        if args.command != "play":
            raise
    except ImportError as exc:
        if args.command == "play":
            parser.exit(1, f"回放缺少依赖 {exc}，请运行 uv sync\n")
        parser.exit(
            1,
            f"Go2 仿真环境缺少依赖：{exc}。请先运行 uv run --no-project main.py setup 检查本机训练条件\n",
        )
    except (OSError, RuntimeError, ValueError) as exc:
        parser.exit(1, f"Go2 运行失败：{exc}\n")
