"""验证本地回放选帧和 CLI，无需 GPU 或显示器。"""

import sys
from unittest.mock import Mock

import pytest

from go2locomotion.application.use_cases.play import Playback, play_episode
from go2locomotion.domain.study import ABLATION_METHODS, SCENES, SENSORS
from go2locomotion.launchers import cli


def _rows():
    return [
        dict(
            run=method + "42",
            scene=scene,
            sensor=sensor,
            eval_seed=str(seed),
            completed="1",
        )
        for group in (SCENES[:2], SCENES[2:])
        for method in ABLATION_METHODS
        for scene in group
        for sensor in SENSORS
        for seed in range(86000, 86010)
    ]


@pytest.mark.parametrize(
    ("scene", "file", "column"),
    [("flat", "level", 17), ("push", "level", 19), ("slope", "slope", 9)],
)
def test_play_maps_progress_to_recorded_column(scene, file, column):
    playback = Playback("progress", 42, scene, "drift", 86000)
    assert playback.archive == file and playback.column(_rows()) == column


def test_play_rejects_wrong_order_and_incomplete_episode():
    playback = Playback("baseline", 42, "flat", "clean", 86000)
    rows = _rows()
    for field, value in [
        ("completed", "0"),
        ("run", "fixed42"),
        ("eval_seed", "86001"),
    ]:
        with pytest.raises(ValueError):
            playback.column([{**rows[0], field: value}, *rows[1:]])
    with pytest.raises(ValueError):
        playback.column(rows[1:])


@pytest.mark.parametrize("time", [-0.1, 20, float("nan")])
def test_invalid_time_cannot_launch_window(tmp_path, time):
    show = Mock()
    with pytest.raises(ValueError):
        play_episode(
            tmp_path, Playback("progress", 42, "push", "drift", 86000, time), show
        )
    show.assert_not_called()


def test_play_cli_uses_current_python_and_supports_pause(monkeypatch):
    monkeypatch.setenv("MJPYTHON_BIN", "test")
    handler = Mock()
    monkeypatch.setattr(cli, "run_go2_play", handler)
    monkeypatch.setattr(
        sys, "argv", ["main.py", "play", "--at", "5.3", "--scene", "push"]
    )
    cli.run_cli()
    handler.assert_called_once_with(
        method=None, seed=None, scene="push", sensor=None, at=5.3
    )
