"""在没有 CUDA、mjlab 或训练权重的环境下验证实验边界和协议。"""

import ast
import json
import os
import sys
from dataclasses import replace
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from go2locomotion.api import go2_study
from go2locomotion.api.go2_study import _plan
from go2locomotion.application.ports.study import StudyServices
from go2locomotion.application.use_cases.study import run_study
from go2locomotion.domain.study import PUSH_STEP, STEPS
from go2locomotion.domain.study_metrics import score_episode
from go2locomotion.infrastructure.study.runtime import run_worker
from go2locomotion.launchers import cli


def test_study_layer_dependencies():
    package = Path(__file__).resolve().parents[1] / "src/go2locomotion"
    allowed = {
        "domain": {"domain"},
        "application": {"application", "domain"},
        "infrastructure": {"infrastructure", "application", "domain"},
    }
    for layer, layers in allowed.items():
        for path in (package / layer).rglob("*.py"):
            for node in ast.walk(ast.parse(path.read_text())):
                modules = []
                if isinstance(node, ast.ImportFrom):
                    if node.level:
                        import importlib.util

                        parent = ".".join(path.parent.relative_to(package.parent).parts)
                        modules = [
                            importlib.util.resolve_name(
                                "." * node.level + (node.module or ""), parent
                            )
                        ]
                    else:
                        modules = [node.module or ""]
                elif isinstance(node, ast.Import):
                    modules = [part.name for part in node.names]
                for name in modules:
                    if name.startswith("go2locomotion."):
                        assert name.split(".")[1] in layers, (path, name)
                    if layer != "infrastructure":
                        assert name.split(".")[0] in sys.stdlib_module_names | {
                            "go2locomotion"
                        }, (path, name)


def test_training_and_evaluation_share_the_same_budget():
    plan = _plan()
    runs = [*plan.training(), *plan.training(True)]
    assert len({r.name for r in runs}) == len(runs) == 25
    assert sum(r.iterations * r.num_envs * 24 for r in runs) == 95_877_120
    names = []
    for trial in runs:
        if trial.parent:
            assert trial.parent[0] in names
        names.append(trial.name)
    assert names[:5] == [
        "baseline42",
        "pilot-fixed",
        "resume-fixed",
        "pilot-drift",
        "resume-drift",
    ]
    assert runs[2].start == 6 and runs[2].checkpoint == "model_9.pt"
    for extra, count in [(False, 18), (True, 9)]:
        cases = [trial for _, group in plan.groups(extra) for trial in group]
        assert len(cases) == count
        assert all(case in runs for case in cases)
    first, second, *_ = dict(plan.groups())["smooth"]
    assert first.parent == second.parent == ("baseline42", 250)
    assert first.checkpoint == second.checkpoint == "model_300.pt"
    assert first.action_rate_factor == 1 and second.action_rate_factor == 0.5


def test_invalid_protocol_fails_before_training():
    plan = _plan()
    with pytest.raises(ValueError):
        replace(plan, seeds=(42, 42, 43))
    with pytest.raises(ValueError):
        replace(plan, holdout_seed=plan.evaluation_seed + 9)
    with pytest.raises(ValueError):
        replace(plan, branch_checkpoint=256)


def test_episode_includes_fall_and_ignores_reset():
    trace = [[0.0] * 13 for _ in range(STEPS)]
    trace[0][9:] = [1, 0, 0, 1]
    trace[1][9:] = [0, 1, 1, 0]
    trace[1][7:9] = [1, 1]
    trace[1][0] = 8
    trace[2][0] = float("nan")
    result = score_episode(trace, "flat")
    assert result["duration_s"] == 0.04
    assert result["xy_rmse"] == 2
    assert result["diagonal_switch_hz"] == 25
    assert result["completed"] == 0
    assert result["termination"] == "illegal_contact"


def test_recovery_requires_continuous_stability_and_completion():
    trace = [[0.0] * 13 for _ in range(STEPS)]
    trace[PUSH_STEP + 24][5] = 0.15
    assert score_episode(trace, "push")["recovery_s"] == 1
    trace[-1][7] = 1
    failed = score_episode(trace, "push")
    assert failed["recovery"] == 0 and failed["recovery_s"] == ""
    with pytest.raises(ValueError):
        score_episode([[1]], "flat")


def test_summary_never_launches_simulation(tmp_path):
    store = Mock()
    store.manifest.return_value = None
    unused = Mock(side_effect=AssertionError("不应启动训练或仿真"))
    services = StudyServices(store, unused, unused, unused, unused, unused, unused)
    with pytest.raises(FileNotFoundError):
        run_study("summarize", _plan(), tmp_path, services)
    unused.assert_not_called()


def test_cli_routes_without_importing_gpu_dependencies(monkeypatch):
    study, evaluate = Mock(), Mock()
    monkeypatch.setattr(cli, "run_go2_study", study)
    monkeypatch.setattr(cli, "run_go2_evaluation", evaluate)
    monkeypatch.setattr(
        sys, "argv", ["main.py", "study", "summarize", "--study", "old", "--holdout"]
    )
    cli.run_cli()
    study.assert_called_once_with(stage="summarize", study=Path("old"), holdout=True)
    monkeypatch.setattr(
        sys, "argv", ["main.py", "evaluate", "a.pt", "b.pt", "--output", "out"]
    )
    cli.run_cli()
    evaluate.assert_called_once_with(
        checkpoints=[Path("a.pt"), Path("b.pt")], output=Path("out"), seed=None
    )


def test_child_process_log_and_environment(tmp_path):
    previous = os.environ.get("MUJOCO_GL")
    path = tmp_path / "log.txt"
    run_worker(partial(print, "Learning iteration 0/500"), path)
    assert path.read_text().strip() == "Learning iteration 0/500"
    assert os.environ.get("MUJOCO_GL") == previous


@pytest.mark.parametrize(
    "args",
    [("study", "--help"), ("study", "summarize", "--help"), ("evaluate", "--help")],
)
def test_entry_point_works_without_gpu_packages(args):
    import subprocess

    root = Path(__file__).resolve().parents[1]
    result = subprocess.run(
        [sys.executable, "main.py", *args],
        cwd=root,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "usage: main.py" in result.stdout
    assert not (root / "experiments" / "go2study").exists()


@pytest.mark.parametrize(
    ("args", "experiment"),
    [
        ([], None),
        (["baseline"], "go2_baseline_formal"),
        (["improved"], "go2_progress"),
        (["--experiment", "go2_gpu_smoke"], "go2_gpu_smoke"),
    ],
)
def test_train_presets(monkeypatch, args, experiment):
    training = Mock()
    monkeypatch.setattr(cli, "run_go2_training", training)
    monkeypatch.setattr(sys, "argv", ["main.py", "train", *args])
    cli.run_cli()
    assert training.call_args.kwargs["experiment"] == experiment
    assert "preset" not in training.call_args.kwargs


def test_presets_are_exclusive(monkeypatch):
    monkeypatch.setattr(
        sys, "argv", ["main.py", "train", "baseline", "--experiment", "go2_progress"]
    )
    with pytest.raises(SystemExit, match="2"):
        cli.run_cli()


def test_eval_resolves_each_preset_separately(tmp_path, monkeypatch):
    paths = SimpleNamespace(runs_dir=tmp_path / "runs", model_dir=tmp_path / "model")
    monkeypatch.setattr(go2_study, "paths", paths)
    evaluate = Mock()
    monkeypatch.setattr(go2_study, "_evaluate", evaluate)
    models = []
    for i, experiment in enumerate(
        (
            "go2_baseline_formal",
            "go2_progress",
            "go2_progress",
            "go2_baseline_formal_other",
        )
    ):
        name = f"{experiment}_20260101_000000_{i:06d}"
        model = paths.model_dir / name / "model_499.pt"
        model.parent.mkdir(parents=True)
        model.touch()
        log = paths.runs_dir / name / "run.json"
        log.parent.mkdir(parents=True)
        log.write_text(json.dumps(dict(completed=i != 2, checkpoint=model.name)))
        models.append(model)
    monkeypatch.setattr(sys, "argv", ["main.py", "eval", "baseline", "improved"])
    cli.run_cli()
    assert evaluate.call_args.args[0] == tuple(models[:2])
    models[1].unlink()
    with pytest.raises(SystemExit, match="1"):
        cli.run_cli()
    evaluate.assert_called_once()


@pytest.mark.parametrize(
    ("group", "actions"),
    [
        ("ablation", "train eval summarize verify figures replay"),
        ("adaptive", "collect identify train eval export smoke"),
    ],
)
def test_experiment_commands(monkeypatch, group, actions):
    study = Mock()
    monkeypatch.setattr(cli, "run_go2_study", study)
    for action in actions.split():
        monkeypatch.setattr(sys, "argv", ["main.py", group, action])
        cli.run_cli()
        kwargs = study.call_args.kwargs
        assert kwargs["protocol"] == group
        assert kwargs["stage"] == ("batch" if action == "eval" else action)
        assert kwargs["study"] is None


@pytest.mark.parametrize(
    "args", [[], ["train"], ["play"], ["ablation"], ["adaptive"], ["study", "train"]]
)
def test_public_help_uses_experiment_names(monkeypatch, capsys, args):
    monkeypatch.setattr(sys, "argv", ["main.py", *args, "--help"])
    with pytest.raises(SystemExit, match="0"):
        cli.run_cli()
    help_text = capsys.readouterr().out.lower()
    assert all(token not in help_text for token in ("m2", "m3", "--protocol"))
