"""为重复的训练与评估隔离 CUDA 状态、日志流和进程环境。"""

import multiprocessing
import os
import sys
import traceback
from collections.abc import Callable
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path


def _worker(action: Callable[[], None], log: Path) -> None:
    with (
        log.open("w", buffering=1) as stream,
        redirect_stdout(stream),
        redirect_stderr(stream),
    ):
        try:
            action()
        except Exception:
            traceback.print_exc()
            raise SystemExit(1) from None


def run_worker(action: Callable[[], None], log: Path, threads: int = 1) -> None:
    """在新解释器中隔离 CUDA 和日志状态。

    Args:
        action: 可由 spawn 子进程反序列化的无参数操作。
        log: 当前任务独立的控制台日志文件。
        threads: 子进程的 OpenMP 线程数。
    """
    log.parent.mkdir(parents=True, exist_ok=True)
    print(f"运行实验，日志写入 {log}", flush=True)
    process = multiprocessing.get_context("spawn").Process(
        target=_worker, args=(action, log)
    )
    # spawn 在加载配置前继承环境，子进程启动后立即恢复父进程。
    defaults = {"OMP_NUM_THREADS": str(threads), "MPLBACKEND": "Agg"}
    if sys.platform.startswith("linux"):
        defaults["MUJOCO_GL"] = "egl"
    env = {k: v for k, v in defaults.items() if k not in os.environ}
    try:
        os.environ.update(env)
        process.start()
    finally:
        for key in env:
            os.environ.pop(key, None)
    try:
        process.join()
    except KeyboardInterrupt:
        process.terminate()
        process.join()
        raise
    if process.exitcode:
        raise RuntimeError(f"实验进程失败，请查看 {log}")
