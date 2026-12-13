"""在不依赖真实 GPU 和软件源的前提下检查安装器。"""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from go2locomotion.launchers import setup


@pytest.mark.parametrize(
    ("system", "machine", "driver", "gpu"),
    [
        ("Darwin", "arm64", "", False),
        ("Windows", "AMD64", "CUDA Version: 13.1", False),
        ("Linux", "x86_64", "", False),
        ("Linux", "x86_64", "CUDA Version: 12.7", False),
        ("Linux", "x86_64", "CUDA Version: 12.8", True),
        ("Linux", "x86_64", "CUDA Version: 13.0", True),
        ("Linux", "aarch64", "CUDA Version: 13.0", False),
    ],
)
def test_platform_selection(system, machine, driver, gpu):
    enabled, reason = setup._choose(system, machine, driver, "cu128")
    assert enabled is gpu and reason


@pytest.mark.parametrize("gpu", [True, False])
def test_index_retry_keeps_the_selected_backend(monkeypatch, tmp_path, gpu):
    for key in ("UV_DEFAULT_INDEX", "UV_INDEX_URL"):
        monkeypatch.delenv(key, raising=False)
    python = tmp_path / "python"
    python.touch()
    run = Mock(
        side_effect=[SimpleNamespace(returncode=1), SimpleNamespace(returncode=0)]
    )
    monkeypatch.setattr(setup.subprocess, "run", run)
    config = dict(
        indexes=["primary", "mirror"],
        cuda="cu128",
        overrides=["protobuf==6.33.6"],
        training=["mjlab==1.6.0"],
    )
    setup._install(tmp_path, "uv", config, gpu, python)
    first, second = (call.args[0] for call in run.call_args_list)
    assert first[:-1] == second[:-1]
    assert first[-1] == "primary" and second[-1] == "mirror"
    assert ("--no-sources" in first) == gpu
    assert ("cu128" in first) == gpu
    assert ("sync" in first) == (not gpu)
