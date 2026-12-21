import pandas as pd
import pytest
from fastapi.testclient import TestClient
from test_features import passengers

from titanic.api import Passenger, create_app
from titanic.data import config
from titanic.export import export
from titanic.train import train


@pytest.mark.e2e
def test_predictions_and_api(tmp_path):
    df = passengers(60)
    df.to_csv(tmp_path / "train.csv", index=False)
    test = df.drop(columns="Survived").assign(PassengerId=lambda x: x.PassengerId + 100)
    test.to_csv(tmp_path / "test.csv", index=False)
    cfg = config()
    cfg["training"]["epochs"] = 3
    train(tmp_path, tmp_path, cfg)
    sub = tmp_path / "predictions.csv"
    meta = export(tmp_path, tmp_path, sub)
    csv = pd.read_csv(sub)
    assert csv.columns.tolist() == ["PassengerId", "Survived"]
    assert csv.PassengerId.tolist() == test.PassengerId.tolist()
    assert meta["max_abs_error"] < 1e-5
    client = TestClient(create_app(tmp_path / "release", "test-key"))
    assert client.get("/health").json()["version"] == meta["version"]
    payload = test[list(Passenger.model_fields)].iloc[0].to_dict()
    assert client.post("/predict", json=payload).status_code == 401
    client.headers["X-API-Key"] = "test-key"
    result = client.post("/predict", json=payload).json()
    assert result["Survived"] == csv.Survived.iloc[0] and 0 <= result["probability"] <= 1
    assert (
        client.post(
            "/predict", json={**payload, "Age": None, "Fare": None, "Embarked": None}
        ).status_code
        == 200
    )
    assert client.post("/predict", json={**payload, "Age": -10}).status_code == 422
    assert client.post("/predict", json={**payload, "Survived": 1}).status_code == 422
