"""组装固定版本的复核数据和本地回放资产。"""

from pathlib import Path

from configs import paths
from go2locomotion.infrastructure.reproduction import install_bundle


def download_experiments(*, archive: Path | None = None) -> None:
    """下载并校验已发布的实验数据，或从本地 ZIP 安装。"""
    install_bundle(
        paths.config_dir.parent, paths.runs_dir / "reproduction.json", archive
    )
    print(
        "数据已就绪。运行 python main.py verify 复核，或运行 python main.py play 回放。"
    )
