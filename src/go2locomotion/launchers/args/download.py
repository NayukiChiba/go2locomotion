"""注册本地复核数据的获取方式。"""

import argparse
from pathlib import Path


def configure_download(parser: argparse.ArgumentParser) -> None:
    """默认从 Release 下载，也接受用户已下载的压缩包。"""
    parser.add_argument(
        "--file",
        dest="archive",
        type=Path,
        help="从本地 Release ZIP 安装，跳过联网下载",
    )
