"""用标准库探测当前计算环境，在项目虚拟环境中安装依赖。"""

import argparse
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path


def _driver() -> str:
    """读取驱动报告的 CUDA 支持上限，不要求系统已安装 CUDA Toolkit。"""
    try:
        result = subprocess.run(
            ["nvidia-smi"], capture_output=True, text=True, timeout=8, errors="replace"
        )
    except (OSError, subprocess.TimeoutExpired):
        return ""
    return result.stdout if result.returncode == 0 else ""


def _choose(system: str, machine: str, driver: str, backend: str) -> tuple[bool, str]:
    """只对项目支持的 Linux NVIDIA 训练组合启用 CUDA 依赖。"""
    if system == "Darwin":
        return (
            False,
            "macOS 使用本地复核与 MuJoCo 回放。训练后端要求 CUDA，不支持 MPS。",
        )
    if system == "Windows":
        return (
            False,
            "Windows 原生环境可复核和回放。训练请使用带 NVIDIA 驱动的 Linux 或 Colab。",
        )
    if system != "Linux" or machine not in ("x86_64", "AMD64"):
        return False, "该架构没有经过训练验证，将尝试安装本地复核依赖。"
    match = re.search(r"CUDA Version:\s*(\d+)\.(\d+)", driver)
    if not match:
        return False, "未检测到可用的 NVIDIA 驱动。可复核与回放，不能运行 CUDA 训练。"
    version = tuple(map(int, match.groups()))
    required = (int(backend[2:-1]), int(backend[-1]))
    if version < required:
        return (
            False,
            f"驱动报告的 CUDA 上限为 {match[1]}.{match[2]}，低于训练配置 {required[0]}.{required[1]}。将安装 CPU 环境。",
        )
    return (
        True,
        f"驱动支持 CUDA {match[1]}.{match[2]}，将安装项目指定的 PyTorch {backend} 训练环境。",
    )


def _install(root: Path, uv: str, config: dict, gpu: bool, python: Path) -> None:
    """优先使用已配置的源，下载失败时再尝试备用源。"""
    indexes = config["indexes"]
    if os.environ.get("UV_DEFAULT_INDEX") or os.environ.get("UV_INDEX_URL"):
        indexes = [None]
    with tempfile.TemporaryDirectory() as tmp:
        overrides = Path(tmp) / "overrides.txt"
        overrides.write_text("\n".join(config["overrides"]) + "\n")
        if gpu:
            if not python.exists():
                subprocess.run(
                    [uv, "venv", "--python", "3.13", ".venv"], cwd=root, check=True
                )
            cmd = [
                uv,
                "--no-config",
                "pip",
                "install",
                "--python",
                str(python),
                # 基础环境对 torch 绑定了 CPU 索引，训练安装必须跳过该绑定。
                "--no-sources",
                "--torch-backend",
                config["cuda"],
                "--overrides",
                str(overrides),
                "-e",
                ".",
                *config["training"],
            ]
        else:
            cmd = [uv, "sync", "--python", "3.13"]
        for index in indexes:
            print("依赖源", index or "已有 uv 设置", flush=True)
            command = cmd + (["--default-index", index] if index else [])
            result = subprocess.run(command, cwd=root)
            if result.returncode == 0:
                return
        raise RuntimeError(
            "依赖安装失败，请检查上方 uv 输出、网络和当前架构的 Python 3.13 安装包"
        )


def run_setup(argv: list[str]) -> None:
    """安装本机可用的依赖并实际检查 Python 后端。"""
    parser = argparse.ArgumentParser(
        prog="main.py setup", description="自动选择本地复核或 Linux CUDA 训练环境"
    )
    parser.add_argument("--cpu", action="store_true", help="只准备本地复核与回放环境")
    args = parser.parse_args(argv)
    uv = shutil.which("uv")
    if not uv:
        parser.exit(1, "请先安装 uv，见 https://docs.astral.sh/uv/\n")
    root = Path(__file__).resolve().parents[3]
    if sys.version_info[:2] != (3, 13):
        raise SystemExit(
            subprocess.call(
                [
                    uv,
                    "run",
                    "--no-project",
                    "--python",
                    "3.13",
                    "main.py",
                    "setup",
                    *argv,
                ],
                cwd=root,
            )
        )

    import tomllib

    config = tomllib.loads((root / "pyproject.toml").read_text())["tool"][
        "go2locomotion"
    ]["setup"]
    system = platform.system()
    machine = platform.machine()
    driver = _driver() if system == "Linux" and not args.cpu else ""
    gpu, reason = _choose(system, machine, driver, config["cuda"])
    print(f"{system} {machine} · Python 3.13", flush=True)
    print("已选择仅安装复核与回放依赖。" if args.cpu else reason, flush=True)
    if system == "Linux" and not (os.getenv("DISPLAY") or os.getenv("WAYLAND_DISPLAY")):
        print(
            "未检测到图形桌面。可在终端复核，交互回放需要可用的显示服务。", flush=True
        )
    if system == "Darwin" and machine == "x86_64":
        parser.exit(
            1,
            "当前项目使用的 PyTorch 版本没有 Intel Mac 构建，请使用 Apple Silicon 或 Linux。\n",
        )
    if gpu and os.environ.get("CUDA_VISIBLE_DEVICES", "0").strip() in ("", "-1"):
        print("当前进程已隐藏 GPU，将安装 CPU 复核环境。", flush=True)
        gpu = False
    if gpu and not shutil.which("git"):
        parser.exit(1, "训练依赖需要 Git，请安装 Git 或使用 setup --cpu。\n")
    python = (
        root / ".venv" / ("Scripts/python.exe" if system == "Windows" else "bin/python")
    )
    try:
        _install(root, uv, config, gpu, python)
        check = "import torch,mujoco,numpy,matplotlib; print('PyTorch',torch.__version__,'MuJoCo',mujoco.__version__)"
        if gpu:
            check += "; import mjlab,rsl_rl,warp; torch.zeros(1,device='cuda'); print('GPU',torch.cuda.get_device_name(0))"
        subprocess.run([str(python), "-c", check], cwd=root, check=True)
    except (OSError, RuntimeError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"环境准备未通过检查，请查看上方错误。{exc}\n")
    activate = (
        r".\.venv\Scripts\Activate.ps1"
        if system == "Windows"
        else "source .venv/bin/activate"
    )
    print("环境检查通过。激活虚拟环境请运行", activate)
    if gpu:
        print(
            "运行 python main.py go2 检查仿真。请直接使用环境内的 Python，普通 uv sync 会切回本地复核依赖。"
        )
    else:
        print(
            "运行 python main.py download 获取实验文件，然后用 verify 或 play 复核和回放。"
        )
