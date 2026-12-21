from pathlib import Path

import yaml


def test_delivery_gates():
    workflow = yaml.load(
        Path(".github/workflows/ci.yml").read_text(encoding="utf8"), Loader=yaml.BaseLoader
    )
    jobs = workflow["jobs"]
    assert set(jobs["test"]["strategy"]["matrix"]["os"]) == {"ubuntu-latest", "windows-latest"}
    assert set(jobs["deploy-kind"]["needs"]) == {"test", "infrastructure"}
    publish = jobs["publish"]
    assert publish["needs"] == "deploy-kind" and "refs/tags/v" in publish["if"]
    assert "github.event_name == 'push'" in publish["if"]
    assert workflow["permissions"] == {"contents": "read"}
    assert publish["permissions"]["packages"] == "write"
