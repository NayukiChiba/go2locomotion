"""按真实 MuJoCo 状态回放，默认对照种子 42 的首个时变零偏回合。"""

import subprocess
from pathlib import Path

import matplotlib.pyplot as plt
import mujoco as mj
import numpy as np
from mjlab.envs import ManagerBasedRlEnv

from go2locomotion.domain.study import EPISODES

from .evaluation import scenario_config


def render(study: Path, folder: str, video: bool, episode: int) -> None:
    """根据已记录的 qpos 重建首个配对回合的关键帧和可选视频。"""
    holdout = folder.startswith("holdout/")
    out = study / ("holdout" if holdout else "results")
    out.mkdir(exist_ok=True)
    sample = study / folder
    train_seed = sample.name.removeprefix("main")
    level = np.load(sample / "level.npz")
    methods = len(level["qpos"][0]) // 4
    label = "Balanced" if holdout or methods == 6 else "Drift + progress"
    if methods < 2:
        raise ValueError("回放需要至少两份策略轨迹")
    fig, axes = plt.subplots(2, 3, figsize=(14.4, 6.8), layout="constrained")
    for slope in (False, True):
        cfg = scenario_config(slope, 1, episode, [])
        env = ManagerBasedRlEnv(cfg=cfg, device="cuda:0", render_mode=None)
        model = env.sim.mj_model
        model.vis.global_.offwidth = 800
        model.vis.global_.offheight = 480
        data = mj.MjData(model)
        camera = mj.MjvCamera()
        mj.mjv_defaultCamera(camera)
        camera.elevation = -17
        camera.azimuth = 118
        camera.distance = 1.15
        batch = np.load(sample / "slope.npz") if slope else level
        width = 2 if slope else 4

        def frame(index, t):
            data.qpos[:] = batch["qpos"][t, index]
            mj.mj_forward(model, data)
            camera.lookat[:] = data.qpos[:3]
            camera.lookat[2] -= 0.06
            renderer.update_scene(data, camera=camera)
            return renderer.render().copy()

        try:
            with mj.Renderer(model, height=450, width=800) as renderer:
                for col, scene in (
                    [(2, "4° incline")]
                    if slope
                    else [(0, "Level"), (1, "Lateral push")]
                ):
                    for row, policy in enumerate((0, methods - 1)):
                        ix = policy * width + (3 if col == 1 else 1)
                        trace = batch["trace"][:, ix * EPISODES]
                        failed = np.flatnonzero(trace[:, 7])
                        end = int(failed[0]) if len(failed) else 1000
                        t = min((78, 53, 78)[col], end // 5)
                        ax = axes[row, col]
                        ax.imshow(frame(ix, t))
                        ax.set_xticks([])
                        ax.set_yticks([])
                        for spine in ax.spines.values():
                            spine.set_visible(False)
                        if not row:
                            ax.set_title(
                                scene, fontsize=15, fontweight="bold", loc="left"
                            )
                        if not col:
                            ax.set_ylabel(("Baseline", label)[row], fontsize=13)
                        speed = trace[max(0, t * 5 - 24) : t * 5 + 1, 4].mean()
                        ax.set_xlabel(
                            f"{t / 10:.1f} s    /    forward {speed:.2f} m/s    /    tilt {trace[t * 5, 2]:.1f}°",
                            fontsize=11,
                        )
                if video and not slope:
                    ids = (1, (methods - 1) * 4 + 1)
                    failed = np.nonzero(
                        batch["trace"][:, [i * EPISODES for i in ids], 7]
                    )[0]
                    count = int(failed.min()) // 5 + 1 if len(failed) else 200
                    args = [
                        "ffmpeg",
                        "-loglevel",
                        "error",
                        "-y",
                        "-f",
                        "rawvideo",
                        "-pix_fmt",
                        "rgb24",
                        "-s",
                        "1600x450",
                        "-r",
                        "10",
                        "-i",
                        "-",
                        "-vf",
                        f"drawtext=text=Baseline:x=20:y=20:fontsize=24:fontcolor=white:box=1:boxcolor=black@0.6,drawtext=text='{label}':x=820:y=20:fontsize=24:fontcolor=white:box=1:boxcolor=black@0.6",
                        "-vcodec",
                        "libx264",
                        "-threads",
                        "1",
                        "-crf",
                        "19",
                        "-pix_fmt",
                        "yuv420p",
                        "-movflags",
                        "+faststart",
                        str(out / "replay.mp4"),
                    ]
                    with subprocess.Popen(args, stdin=subprocess.PIPE) as encoder:
                        for t in range(count):
                            encoder.stdin.write(
                                np.hstack([frame(i, t) for i in ids]).tobytes()
                            )
                    if encoder.returncode:
                        raise RuntimeError("FFmpeg 编码失败")
        finally:
            env.close()
    fig.suptitle(
        f"Go2   /   simulated gyroscope drift     •     train {train_seed}     •     episode {episode}",
        fontsize=17,
    )
    fig.savefig(out / "frames.png", dpi=150)
    plt.close(fig)
