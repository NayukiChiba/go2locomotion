"""用临时训练产物验证两个独立命令，无需仿真或云端凭据。"""

import json
import os
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from configs import load_config, paths
from go2locomotion.api import go2_study, go2_training
from go2locomotion.infrastructure.study.storage import training_manifest
from go2locomotion.launchers.cli import run_cli


@pytest.fixture
def directories(tmp_path, monkeypatch):
    layout = SimpleNamespace(
        config_dir=paths.config_dir,
        experiments_dir=paths.experiments_dir,
        env_file=tmp_path / ".env",
        runs_dir=tmp_path / "runs",
        model_dir=tmp_path / "model",
    )
    for module in (go2_study, go2_training):
        monkeypatch.setattr(module, "paths", layout)
    return layout


def command(monkeypatch, *args):
    monkeypatch.setattr(sys, "argv", ["main.py", *args])
    run_cli()


def test_train_and_eval_are_independent(directories, monkeypatch):
    for name in list(os.environ):
        if name.startswith("WHU_GO2_TRAINING_"):
            monkeypatch.delenv(name)
    backend = Mock(return_value={})
    evaluate = Mock()
    monkeypatch.setitem(
        sys.modules,
        "go2locomotion.infrastructure.go2_training",
        SimpleNamespace(train_mjlab_go2=backend),
    )
    monkeypatch.setitem(
        sys.modules,
        "go2locomotion.infrastructure.swanlab_tracking",
        SimpleNamespace(SwanLabTracking=SimpleNamespace),
    )
    monkeypatch.setitem(
        sys.modules,
        "go2locomotion.infrastructure.study.evaluation",
        SimpleNamespace(evaluate=evaluate),
    )
    monkeypatch.setattr(go2_training, "check_training_environment", Mock())
    monkeypatch.setattr(
        go2_training,
        "swanlab_config",
        SimpleNamespace(workspace="test", project="test", training_mode="offline"),
    )

    def load_defaults():
        monkeypatch.setattr(
            go2_training,
            "go2_training_config",
            load_config("go2_training.yaml", paths=directories),
        )

    load_defaults()
    command(monkeypatch, "train")
    run = backend.call_args.args[0]
    assert run.plan.iterations == 10 and run.plan.num_envs == 64
    assert run.output.parent == directories.runs_dir
    assert run.model_output == directories.model_dir / run.output.name
    command(monkeypatch, "train")
    assert backend.call_args.args[0].output != run.output
    directories.env_file.write_text(
        "WHU_GO2_TRAINING_DEFAULT_EXPERIMENT=go2_baseline_audit"
    )
    load_defaults()
    command(monkeypatch, "train")
    assert backend.call_args.args[0].plan.iterations == 1
    command(monkeypatch, "train", "--experiment", "go2_progress", "--iterations", "3")
    override = backend.call_args.args[0]
    assert override.plan.iterations == 3 and override.plan.progress_weight == 4.0
    evaluate.assert_not_called()

    run.output.mkdir(parents=True)
    run.model_output.mkdir(parents=True)
    checkpoint = run.model_output / "model_9.pt"
    checkpoint.touch()
    manifest = {"completed": True, "checkpoint": str(checkpoint), "seed": 42}
    (run.output / "run.json").write_text(json.dumps(manifest))
    command(monkeypatch, "eval")
    models, output, seed = evaluate.call_args.args
    assert models == (checkpoint,)
    assert output.parent == directories.runs_dir and output.name.startswith("eval_")
    assert seed == go2_study.config.evaluation_seed
    assert training_manifest(checkpoint, **evaluate.call_args.kwargs) == manifest
    assert backend.call_count == 4


def test_eval_skips_unfinished_or_missing_weights(directories, monkeypatch):
    evaluate = Mock()
    monkeypatch.setattr(go2_study, "_evaluate", evaluate)
    for index, (completed, exists) in enumerate(
        [(True, True), (True, True), (False, True), (True, False)]
    ):
        folder = directories.runs_dir / str(index)
        folder.mkdir(parents=True)
        manifest = folder / "run.json"
        manifest.write_text(
            json.dumps({"completed": completed, "checkpoint": "/cloud/model_1.pt"})
        )
        os.utime(manifest, (index + 1, index + 1))
        if exists:
            weights = directories.model_dir / folder.name
            weights.mkdir(parents=True)
            (weights / "model_1.pt").touch()
    command(monkeypatch, "eval")
    assert evaluate.call_args.args[0] == (directories.model_dir / "1/model_1.pt",)


def test_eval_without_weights_reports_next_step(directories, monkeypatch, capsys):
    with pytest.raises(SystemExit) as error:
        command(monkeypatch, "eval")
    assert error.value.code == 1
    assert "python main.py train" in capsys.readouterr().err
    assert not directories.runs_dir.exists()


def test_eval_explicit_checkpoint_and_output(directories, monkeypatch, tmp_path):
    evaluate = Mock()
    monkeypatch.setattr(go2_study, "_evaluate", evaluate)
    checkpoint = tmp_path / "model_1.pt"
    checkpoint.touch()
    (tmp_path / "run.json").write_text('{"seed": 43}')
    output = tmp_path / "test"
    command(
        monkeypatch, "eval", str(checkpoint), "--output", str(output), "--seed", "7"
    )
    evaluate.assert_called_once_with((checkpoint,), output, 7)
    assert (
        training_manifest(checkpoint, directories.runs_dir, directories.model_dir)[
            "seed"
        ]
        == 43
    )


def test_simulation_defaults_are_scoped_to_command(monkeypatch, capsys):
    from go2locomotion.launchers import cli

    monkeypatch.setattr(sys, "platform", "linux")
    for name in ("MUJOCO_GL", "OMP_NUM_THREADS", "WHU_SWANLAB_TRAINING_MODE"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(cli, "read_secret", lambda *args, **kwargs: "")
    seen = []

    def train(**kw):
        seen.append(
            (os.environ["MUJOCO_GL"], os.environ["OMP_NUM_THREADS"], kw["swanlab_mode"])
        )

    monkeypatch.setattr(cli, "run_go2_training", train)
    command(monkeypatch, "train")
    assert seen == [("egl", "2", "offline")]
    assert "egl" in capsys.readouterr().err
    assert not {"MUJOCO_GL", "OMP_NUM_THREADS"}.intersection(os.environ)
    monkeypatch.setenv("MUJOCO_GL", "glfw")
    monkeypatch.setenv("OMP_NUM_THREADS", "5")
    command(monkeypatch, "train", "--swanlab-mode", "online")
    assert seen[-1] == ("glfw", "5", "online")
    assert os.environ["OMP_NUM_THREADS"] == "5"


def test_offline_training_without_credentials(directories, monkeypatch, capsys):
    monkeypatch.setattr(
        go2_training,
        "swanlab_config",
        SimpleNamespace(workspace="", project="test", training_mode="online"),
    )
    check = Mock()
    monkeypatch.setattr(go2_training, "check_training_environment", check)
    monkeypatch.setattr(
        go2_training, "read_secret", Mock(side_effect=AssertionError("不应读取密钥"))
    )
    monkeypatch.setitem(
        sys.modules,
        "go2locomotion.infrastructure.go2_training",
        SimpleNamespace(train_mjlab_go2=Mock(return_value={})),
    )
    monkeypatch.setitem(
        sys.modules,
        "go2locomotion.infrastructure.swanlab_tracking",
        SimpleNamespace(SwanLabTracking=SimpleNamespace),
    )
    go2_training.run_go2_training(swanlab_mode="offline")
    assert check.call_args.kwargs["workspace"] == "local"
    assert check.call_args.kwargs["api_key"] == ""
    assert "离线" in capsys.readouterr().err


def test_utility_commands_do_not_apply_gpu_defaults(monkeypatch):
    from go2locomotion.launchers import cli

    monkeypatch.delenv("MUJOCO_GL", raising=False)
    monkeypatch.delenv("OMP_NUM_THREADS", raising=False)

    def verify():
        assert not {"MUJOCO_GL", "OMP_NUM_THREADS"}.intersection(os.environ)

    monkeypatch.setattr(cli, "verify_study", verify)
    command(monkeypatch, "verify")
