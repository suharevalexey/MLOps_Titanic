"""Block releases with wrong IDs, invalid decisions or inconsistent model metadata."""

import json

import pandas as pd
from fastapi.testclient import TestClient

from titanic.api import Passenger, create_app
from titanic.data import OUT, load


def main() -> None:
    _, test = load()
    sub = pd.read_csv("submission.csv")
    assert list(sub.columns) == ["PassengerId", "Survived"]
    assert len(test) == 418 and sub.PassengerId.equals(test.PassengerId)
    assert sub.Survived.isin([0, 1]).all()
    meta = json.loads((OUT / "release/metadata.json").read_text(encoding="utf-8"))
    assert meta["max_abs_error"] < 1e-5 and meta["predictions"] == len(test)
    assert meta["holdout"]["accuracy"] >= meta["holdout"]["baseline"]["accuracy"]
    with TestClient(create_app(api_key="")) as client:
        assert client.get("/health").json()["version"] == meta["version"]
        for i, row in enumerate(test[list(Passenger.model_fields)].to_dict(orient="records")):
            body = {k: None if pd.isna(v) else v for k, v in row.items()}
            reply = client.post("/predict", json=body)
            reply.raise_for_status()
            assert reply.json()["Survived"] == sub.Survived.iat[i]
    print(f"Release {meta['version']}: all {len(test)} API predictions agree with the CSV.")


if __name__ == "__main__":
    main()
