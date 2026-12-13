"""覆盖训练前检查的返回码、存储检查和 SwanLab 认证处理。"""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import check_train_environment as preflight
import pytest

import configs


@pytest.mark.parametrize("broken", [False, True])
def test_runs_each_check_and_reports_status(monkeypatch, capsys, broken):
    project = Mock()
    storage = Mock(side_effect=PermissionError("输出目录不可写") if broken else None)
    swanlab = Mock()
    go2 = Mock()
    monkeypatch.setattr(preflight, "_check_project", project)
    monkeypatch.setattr(preflight, "_check_output_directories", storage)
    monkeypatch.setattr(preflight, "_check_swanlab", swanlab)
    monkeypatch.setattr(preflight, "_check_go2", go2)

    status = preflight._run(
        ["--device", "cuda:1", "--resume", "model.pt", "--swanlab-mode", "offline"]
    )

    project.assert_called_once_with()
    storage.assert_called_once_with()
    swanlab.assert_called_once_with("offline")
    go2.assert_called_once_with("cuda:1", Path("model.pt"))
    captured = capsys.readouterr()
    assert status == int(broken)
    if broken:
        assert "输出目录不可写" in captured.err
    else:
        assert "训练前环境检查通过" in captured.out


def test_storage_checks_configured_paths_and_cleans_up(monkeypatch, tmp_path):
    runs = tmp_path / "logs"
    models = tmp_path / "checkpoints"
    monkeypatch.setattr(
        configs, "paths", SimpleNamespace(runs_dir=runs, model_dir=models)
    )

    preflight._check_output_directories()

    assert list(runs.iterdir()) == []
    assert list(models.iterdir()) == []

    models.rmdir()
    models.write_text("existing file", encoding="utf-8")
    with pytest.raises(FileExistsError):
        preflight._check_output_directories()
    assert models.read_text(encoding="utf-8") == "existing file"


@pytest.fixture
def swanlab_login(monkeypatch):
    import swanlab

    monkeypatch.setattr(
        configs,
        "swanlab_config",
        SimpleNamespace(workspace="test", project="test", training_mode="online"),
    )
    secret = Mock(return_value="test-secret")
    monkeypatch.setattr(configs, "read_secret", secret)
    login = Mock(return_value=True)
    monkeypatch.setattr(swanlab, "login", login)
    return secret, login


def test_swanlab_verifies_the_configured_key_without_saving(swanlab_login):
    secret, login = swanlab_login

    preflight._check_swanlab(None)

    secret.assert_called_once_with("SWANLAB_API_KEY", env_file=configs.paths.env_file)
    login.assert_called_once_with(api_key="test-secret", save=False)


def test_swanlab_offline_never_reads_the_key_or_logs_in(swanlab_login):
    secret, login = swanlab_login

    preflight._check_swanlab("offline")

    secret.assert_not_called()
    login.assert_not_called()


def test_swanlab_missing_key_fails_before_network_call(swanlab_login):
    secret, login = swanlab_login
    secret.return_value = ""

    with pytest.raises(RuntimeError, match="SWANLAB_API_KEY"):
        preflight._check_swanlab(None)

    login.assert_not_called()


def test_swanlab_login_failure_hides_secret(swanlab_login, capsys):
    _, login = swanlab_login

    def failed_login(**kwargs):
        print(kwargs["api_key"])
        raise OSError(kwargs["api_key"])

    login.side_effect = failed_login

    with pytest.raises(RuntimeError, match="认证失败") as error:
        preflight._check_swanlab(None)

    assert "test-secret" not in str(error.value)
    assert "test-secret" not in capsys.readouterr().out


def test_swanlab_rejects_unsuccessful_login(swanlab_login):
    _, login = swanlab_login
    login.return_value = False

    with pytest.raises(RuntimeError, match="认证未通过"):
        preflight._check_swanlab(None)


def test_go2_runs_the_baseline_with_the_requested_checkpoint(monkeypatch):
    from go2locomotion import api

    check_import = Mock()
    baseline = Mock()
    monkeypatch.setattr(preflight, "import_module", check_import)
    monkeypatch.setattr(api, "run_go2_baseline", baseline)
    checkpoint = Path("model.pt")

    preflight._check_go2(None, checkpoint)
    preflight._check_go2("cuda:1", checkpoint)

    assert [call.args[0] for call in check_import.call_args_list] == [
        "go2locomotion.infrastructure.go2_training",
        "torch.utils.tensorboard",
    ] * 2
    assert [call.kwargs for call in baseline.call_args_list] == [
        {
            "device": configs.go2_training_config.device,
            "output": None,
            "checkpoint": checkpoint,
        },
        {"device": "cuda:1", "output": None, "checkpoint": checkpoint},
    ]


def test_project_reports_incompatible_python(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    Path(".python-version").write_text("0.0\n", encoding="utf-8")

    with pytest.raises(RuntimeError, match="项目指定 0.0"):
        preflight._check_project()


def test_preflight_leaves_nested_run_directories_for_training(tmp_path):
    from go2locomotion.infrastructure.go2_preflight import (
        check_training_outputs,
    )

    run = tmp_path / "logs" / "new-run"
    models = run / "checkpoints"
    check_training_outputs(run, models)
    assert list(tmp_path.iterdir()) == []

    run.mkdir(parents=True)
    with pytest.raises(FileExistsError, match="使用新目录"):
        check_training_outputs(run, models)


@pytest.mark.parametrize("resume", [False, True])
@pytest.mark.parametrize("fails", [False, True])
def test_train_command_checks_before_each_run(monkeypatch, tmp_path, resume, fails):
    import sys

    from go2locomotion.api import go2_training
    from go2locomotion.launchers.cli import run_cli

    calls = Mock()
    if fails:
        calls.check.side_effect = RuntimeError("环境检查失败")
    calls.train.return_value = {}
    fake_backend = SimpleNamespace(train_mjlab_go2=calls.train)
    fake_tracking = SimpleNamespace(SwanLabTracking=SimpleNamespace)
    monkeypatch.setitem(
        sys.modules,
        "go2locomotion.infrastructure.go2_training",
        fake_backend,
    )
    monkeypatch.setitem(
        sys.modules,
        "go2locomotion.infrastructure.swanlab_tracking",
        fake_tracking,
    )
    monkeypatch.setattr(go2_training, "check_training_environment", calls.check)
    monkeypatch.setattr(
        go2_training,
        "swanlab_config",
        SimpleNamespace(workspace="test", project="test"),
    )

    output = tmp_path / "run"
    models = tmp_path / "models"
    checkpoint = tmp_path / "model.pt" if resume else None
    argv = [
        "main.py",
        "train",
        "--experiment",
        "go2_gpu_smoke",
        "--device",
        "cuda:1",
        "--output",
        str(output),
        "--model-output",
        str(models),
        "--swanlab-mode",
        "offline",
    ]
    if checkpoint is not None:
        argv += ["--resume", str(checkpoint)]
    monkeypatch.setattr(sys, "argv", argv)

    if fails:
        with pytest.raises(SystemExit) as error:
            run_cli()
        assert error.value.code == 1
        calls.train.assert_not_called()
    else:
        run_cli()
        assert [call[0] for call in calls.mock_calls] == ["check", "train"]
        assert calls.train.call_args.args[0] == calls.check.call_args.args[0]

    calls.check.assert_called_once()
    request = calls.check.call_args.args[0]
    assert request.device == "cuda:1"
    assert request.output == output
    assert request.model_output == models
    assert request.resume == checkpoint
    assert calls.check.call_args.kwargs["swanlab_mode"] == "offline"
