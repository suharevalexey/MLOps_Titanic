import mlflow
import pytest
from test_features import passengers

from titanic.data import config, download, load
from titanic.experiment import profile, track
from titanic.sweep import sweep
from titanic.train import train


@pytest.fixture
def dataset(tmp_path):
    folder = tmp_path / "data/raw"
    folder.mkdir(parents=True)
    df = passengers(60)
    df.to_csv(folder / "train.csv", index=False)
    test = df.drop(columns="Survived").assign(PassengerId=lambda x: x.PassengerId + 100)
    test.to_csv(folder / "test.csv", index=False)
    return folder


def test_local_runs_and_profile(dataset, tmp_path, monkeypatch):
    cfg = config()
    cfg["training"]["epochs"] = 2
    cfg["split"]["folds"] = 3
    monkeypatch.chdir(tmp_path)
    old = mlflow.get_tracking_uri()
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "sqlite:///" + (tmp_path / "tracking.db").as_posix())
    dest = tmp_path / "output"
    try:
        train(dataset, dest, cfg)
        run_id = track(dest)
        assert "holdout_f1" in mlflow.get_run(run_id).data.metrics
        report = sweep(dataset, dest, cfg)
        assert report.hidden.tolist() == [8, 16, 32] and report.run_id.nunique() == 3
        for rid in report.run_id:
            assert "holdout_f1" not in mlflow.get_run(rid).data.metrics
        assert profile(dest)
        assert (dest / "profile/trace.json").stat().st_size > 0
    finally:
        mlflow.set_tracking_uri(old)


def test_protect_existing_input(dataset):
    with pytest.raises(FileExistsError):
        download(dataset)
    train_df, test = load(dataset)
    test.loc[0, "PassengerId"] = train_df.PassengerId.iat[0]
    test.to_csv(dataset / "test.csv", index=False)
    with pytest.raises(ValueError, match="overlap"):
        load(dataset)
