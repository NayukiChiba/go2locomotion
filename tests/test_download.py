"""在临时目录中验证下载、离线安装及已有文件保护。"""

import hashlib
import json
from unittest.mock import Mock
from zipfile import ZipFile

import pytest

from go2locomotion.infrastructure import reproduction


@pytest.fixture
def bundle(tmp_path):
    root = tmp_path / "project"
    root.mkdir()
    archive = tmp_path / "data.zip"
    values = {
        "outputs/runs/demo/raw/model.pt": b"weights",
        ".cache/unitree_go2/xmls/go2.xml": b"xml",
    }
    with ZipFile(archive, "w") as z:
        for name, value in values.items():
            z.writestr(name, value)
    manifest = tmp_path / "index.json"
    manifest.write_text(
        json.dumps(
            dict(
                tag="v1",
                asset="data.zip",
                sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),
                bytes=archive.stat().st_size,
                files={k: hashlib.sha256(v).hexdigest() for k, v in values.items()},
            )
        )
    )
    return root, manifest, archive


def test_download_and_reuse(bundle, monkeypatch):
    root, manifest, archive = bundle
    fetch = Mock(side_effect=lambda url, p, size: p.write_bytes(archive.read_bytes()))
    monkeypatch.setattr(reproduction, "_fetch", fetch)
    reproduction.install_bundle(root, manifest)
    reproduction.install_bundle(root, manifest)
    fetch.assert_called_once()
    model = root / "outputs/runs/demo/raw/model.pt"
    assert model.read_bytes() == b"weights"
    model.unlink()
    reproduction.install_bundle(root, manifest, archive)
    assert model.read_bytes() == b"weights"
    assert (root / ".cache/unitree_go2/xmls/go2.xml").read_bytes() == b"xml"


def test_conflicting_file_is_preserved(bundle):
    root, manifest, archive = bundle
    target = root / ".cache/unitree_go2/xmls/go2.xml"
    target.parent.mkdir(parents=True)
    target.write_text("custom")
    with pytest.raises(ValueError, match="已保留"):
        reproduction.install_bundle(root, manifest, archive)
    assert target.read_text() == "custom"
    assert not (root / "outputs").exists()


@pytest.mark.parametrize("error", ["zip", "file", "path", "link"])
def test_invalid_download_is_never_installed(bundle, error):
    root, manifest, archive = bundle
    info = json.loads(manifest.read_text())
    if error == "zip":
        archive.write_bytes(b"corrupt")
    elif error == "file":
        info["files"][".cache/unitree_go2/xmls/go2.xml"] = "invalid"
    elif error == "path":
        info["files"]["outputs/runs/../../escape"] = "invalid"
    elif error == "link":
        (root / ".cache").symlink_to(root.parent, target_is_directory=True)
    manifest.write_text(json.dumps(info))
    with pytest.raises(ValueError):
        reproduction.install_bundle(root, manifest, archive)
    assert not (root / "outputs").exists()
    assert not list(root.glob(".go2-download-*"))
