"""Install a complete release on a shared volume without replacing older versions."""

import hashlib
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory


def install(source: Path, destination: Path) -> None:
    payload = {name: (source / name).read_bytes() for name in ("metadata.json", "model.onnx")}
    digest = hashlib.sha256(payload["model.onnx"]).hexdigest()[:12]
    if json.loads(payload["metadata.json"])["version"] != digest:
        raise ValueError("The image has inconsistent model and metadata files")
    destination.parent.mkdir(parents=True, exist_ok=True)
    if not destination.exists():
        # Multiple replicas can start concurrently. Only publish a complete directory.
        with TemporaryDirectory(dir=destination.parent) as tmp:
            for name, data in payload.items():
                (Path(tmp) / name).write_bytes(data)
            try:
                Path(tmp).rename(destination)
            except OSError:
                if not destination.is_dir():
                    raise
    if any((destination / name).read_bytes() != data for name, data in payload.items()):
        raise ValueError("Release already exists with different content. Use a new image tag.")


if __name__ == "__main__":
    install(Path(sys.argv[1]), Path(sys.argv[2]))
