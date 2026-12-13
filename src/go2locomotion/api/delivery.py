"""组装课程交付指令，只在相应阶段加载外部依赖。"""

import json

from configs import go2_study_config as config
from configs import paths


def deliver(*, action):
    """运行模型导出、实测、报告编译、归档或离线复核。

    Args:
        action: 已在 CLI 注册的交付操作。
    """
    project = paths.config_dir.parent
    out = paths.output_dir / "course"
    root = paths.runs_dir / "identification"
    raw = paths.runs_dir / config.play.batch / "raw"
    if action == "export":
        from go2locomotion.infrastructure.portable import export_policy

        selected = json.loads((root / "selection.json").read_text())["selected"]
        if selected not in ("progress", "adaptive"):
            raise ValueError("未知的候选模型")
        folder = root if selected == "adaptive" else raw
        export_policy(folder / f"{selected}42" / "model_499.pt", out / "model")
    elif action == "smoke":
        from go2locomotion.infrastructure.smoke import smoke

        smoke(out / "model")
    elif action == "report":
        from go2locomotion.infrastructure.reports import build_reports

        build_reports(project, root, paths.figures_dir / config.play.batch, out)
    else:
        from go2locomotion.infrastructure.delivery import archive

        archive(action, project, out, config.play.batch, config.m3_reference)
