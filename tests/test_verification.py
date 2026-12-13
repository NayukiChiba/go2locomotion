"""实验冻结清单与源码版本的边界。"""

import hashlib
import json

import pytest


def test_source_revision_only_updates_code(tmp_path):
    pytest.importorskip("numpy")
    from go2locomotion.infrastructure.verification import _frozen_files

    index = tmp_path / "freeze.json"
    original = {"src/old.py": "old", "model.pt": "weights"}
    index.write_text(json.dumps({"files": original}))
    assert _frozen_files(index) == original
    revision = tmp_path / "source-revision.json"
    changes = {
        "base_sha256": hashlib.sha256(index.read_bytes()).hexdigest(),
        "files": {"src/old.py": None, "src/new.py": "new"},
    }
    revision.write_text(json.dumps(changes))
    assert _frozen_files(index) == {"src/new.py": "new", "model.pt": "weights"}
    changes["files"]["model.pt"] = "changed"
    revision.write_text(json.dumps(changes))
    with pytest.raises(ValueError, match="非源码"):
        _frozen_files(index)
    changes["base_sha256"] = "wrong"
    revision.write_text(json.dumps(changes))
    with pytest.raises(ValueError, match="冻结索引"):
        _frozen_files(index)
