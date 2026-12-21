"""Input snapshot tests using artificial passengers and no network."""

from types import SimpleNamespace

import pytest
from test_features import passengers

from titanic import data


@pytest.mark.parametrize(
    "column,value", [("Sex", "unknown"), ("Age", -4), ("Embarked", "?"), ("Fare", float("inf"))]
)
def test_bad_input(column, value):
    with pytest.raises(ValueError):
        data.validate(passengers().assign(**{column: value}), True)


def test_fetch_and_normalization(tmp_path, monkeypatch):
    train = passengers(891)
    train["Survived"] = (train.PassengerId <= 342).astype(int)
    test = passengers(418).drop(columns="Survived")
    test["PassengerId"] += 891
    contents = {data.URLS["train"]: train, data.URLS["test"]: test}

    def fake_get(url, timeout):
        assert timeout > 0
        blob = contents[url].to_csv(index=False, lineterminator="\r\n").encode("utf-8-sig")
        return SimpleNamespace(content=blob, raise_for_status=lambda: None)

    monkeypatch.setattr(data.requests, "get", fake_get)
    data.download(tmp_path)
    assert b"\r" not in (tmp_path / "train.csv").read_bytes()
    assert len(data.load(tmp_path)[1]) == 418
