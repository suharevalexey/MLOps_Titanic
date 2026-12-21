import numpy as np
import pytest
from test_features import passengers

from titanic.data import config, split
from titanic.train import compare, evaluate, fit, predict, restore, train


@pytest.mark.smoke
def test_split_and_cv():
    cfg = config()
    cfg["training"]["epochs"] = 2
    df = passengers(60)
    dev, hold = split(df, cfg["split"])
    assert set(dev.PassengerId).isdisjoint(hold.PassengerId)
    table, name = compare(dev, cfg)
    assert name in ("linear", "mlp")
    assert len(table) == 15
    assert table.accuracy.between(0, 1).all()
    with pytest.raises(ValueError):
        evaluate(dev, dev, name, cfg)


@pytest.mark.overfit
def test_overfit_small_batch():
    df = passengers(16)
    enc, model, loss = fit("mlp", df, config())
    assert loss[-1] < loss[0] and np.isfinite(loss).all()
    np.testing.assert_array_equal(predict(enc, model, df), df.Survived)


@pytest.mark.e2e
def test_reproducible_training(tmp_path):
    df = passengers(60)
    df.to_csv(tmp_path / "train.csv", index=False)
    test = df.drop(columns="Survived").assign(PassengerId=lambda x: x.PassengerId + 100)
    test.to_csv(tmp_path / "test.csv", index=False)
    cfg = config()
    cfg["training"]["epochs"] = 4
    meta = train(tmp_path, tmp_path, cfg)
    enc, model, stored = restore(tmp_path)
    assert meta == stored
    assert meta["holdout"]["n"] == 12
    encoder, fitted, _ = fit(meta["winner"], df, cfg)
    np.testing.assert_array_equal(predict(enc, model, test), predict(encoder, fitted, test))
