"""组装本地轨迹回放，不加载 CUDA 训练依赖。"""

from functools import partial

from configs import go2_study_config as config
from configs import paths
from go2locomotion.application.use_cases.play import Playback, play_episode
from go2locomotion.infrastructure.study.viewer import show_episode


def run_go2_play(
    *,
    method: str | None = None,
    seed: int | None = None,
    scene: str | None = None,
    sensor: str | None = None,
    at: float | None = None,
) -> None:
    """在 MuJoCo 原生窗口循环回放已归档的消融实验回合。

    Args:
        method: 训练方法。
        seed: 训练种子。
        scene: 平地、侧推或上坡。
        sensor: 测试时的传感器条件。
        at: 指定时从该秒附近的记录帧暂停开始。
    """
    defaults = config.play
    selection = Playback(
        method or defaults.method,
        defaults.seed if seed is None else seed,
        scene or defaults.scene,
        sensor or defaults.sensor,
        config.m3_evaluation_seed,
        at,
    )
    play_episode(
        paths.runs_dir / defaults.batch,
        selection,
        partial(show_episode, xml=paths.go2_xml),
    )
