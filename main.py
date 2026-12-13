"""Go2 项目的统一启动入口。"""

import sys
from pathlib import Path


def main() -> None:
    """环境准备只依赖标准库，其他命令使用已安装的项目。"""
    if sys.argv[1:2] == ["setup"]:
        sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
        from go2locomotion.launchers.setup import run_setup

        run_setup(sys.argv[2:])
        return

    from go2locomotion.launchers.cli import run_cli

    run_cli()


if __name__ == "__main__":
    main()
