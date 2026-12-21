"""Rollouts must preserve data even when two replicas start together."""

import hashlib
import json
from concurrent.futures import ThreadPoolExecutor

import pytest

from titanic.seed import install


@pytest.fixture
def source(tmp_path):
    src = tmp_path / "image"
    src.mkdir()
    (src / "model.onnx").write_bytes(b"example")
    (src / "metadata.json").write_text(
        json.dumps({"version": hashlib.sha256(b"example").hexdigest()[:12]})
    )
    return src


def test_concurrent_install_and_restart(source, tmp_path):
    path = tmp_path / "models" / "v1"
    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(lambda _: install(source, path), range(3)))
    stamp = (path / "model.onnx").stat().st_mtime_ns
    install(source, path)
    assert (path / "model.onnx").stat().st_mtime_ns == stamp
    assert (path / "model.onnx").read_bytes() == b"example"
    (path / "metadata.json").write_text("{}")
    with pytest.raises(ValueError, match="new image tag"):
        install(source, path)


def test_bad_release_is_not_installed(source, tmp_path):
    (source / "model.onnx").write_bytes(b"mismatch")
    with pytest.raises(ValueError, match="inconsistent"):
        install(source, tmp_path / "destination")
    assert not (tmp_path / "destination").exists()
