"""实验冻结清单与源码版本的边界。"""

import hashlib
import json
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest


def test_source_revision_only_updates_code(tmp_path):
    pytest.importorskip("numpy")
    from go2locomotion.infrastructure.verification import _frozen_files

    index = tmp_path / "freeze.json"
    original = {"main.py": "base", "src/old.py": "old", "model.pt": "weights"}
    index.write_text(json.dumps({"files": original}))
    assert _frozen_files(index) == original
    revision = tmp_path / "source-revision.json"
    changes = {
        "base_sha256": hashlib.sha256(index.read_bytes()).hexdigest(),
        "files": {"main.py": "cli", "src/old.py": None, "src/new.py": "new"},
    }
    revision.write_text(json.dumps(changes))
    assert _frozen_files(index) == {
        "main.py": "cli",
        "src/new.py": "new",
        "model.pt": "weights",
    }
    changes["files"]["model.pt"] = "changed"
    revision.write_text(json.dumps(changes))
    with pytest.raises(ValueError, match="非源码"):
        _frozen_files(index)
    changes["base_sha256"] = "wrong"
    revision.write_text(json.dumps(changes))
    with pytest.raises(ValueError, match="冻结索引"):
        _frozen_files(index)


def test_exports_and_smoke_preserve_frozen_files(tmp_path, monkeypatch):
    from go2locomotion.api import go2_study
    from go2locomotion.launchers.cli import run_cli

    runs = tmp_path / "runs"
    paths = SimpleNamespace(runs_dir=runs, output_dir=tmp_path)
    monkeypatch.setattr(go2_study, "paths", paths)

    def export(model, destination):
        destination.mkdir(parents=True, exist_ok=True)
        (destination / "policy.json").write_text(str(model))

    smoke = Mock()
    monkeypatch.setitem(
        sys.modules,
        "go2locomotion.infrastructure.portable",
        SimpleNamespace(export_policy=export),
    )
    monkeypatch.setitem(
        sys.modules, "go2locomotion.infrastructure.smoke", SimpleNamespace(smoke=smoke)
    )

    def run(*args):
        monkeypatch.setattr(sys, "argv", ["main.py", *args])
        run_cli()

    root = runs / "identification"
    root.mkdir(parents=True)
    selection = json.dumps(dict(selected="progress", seed=42))
    (root / "selection.json").write_text(selection)
    original = tmp_path / "course/model"
    check = tmp_path / "course/recheck/model"
    run("export")
    original_data = (original / "policy.json").read_text()
    assert original_data.endswith("progress42/model_499.pt")
    (root / "freeze.json").touch()
    (root / "selection.json").write_text(json.dumps(dict(selected="adaptive", seed=42)))
    run("smoke")
    smoke.assert_called_once_with(original, result_dir=check)
    run("export")
    assert (original / "policy.json").read_text() == original_data
    assert (check / "policy.json").read_text() == str(root / "adaptive42/model_499.pt")
    run("smoke")
    smoke.assert_called_with(check, result_dir=check)
    custom = runs / "adaptive"
    custom.mkdir()
    (custom / "selection.json").write_text(selection)
    run("adaptive", "export")
    model = custom / "exported"
    assert (model / "policy.json").read_text() == str(
        runs / "ablation/raw/progress42/model_499.pt"
    )
    run("adaptive", "smoke")
    smoke.assert_called_with(model, result_dir=model)
    other = runs / "separate"
    run("adaptive", "export", "--study", str(custom), "--source", str(other))
    assert (model / "policy.json").read_text() == str(other / "progress42/model_499.pt")
