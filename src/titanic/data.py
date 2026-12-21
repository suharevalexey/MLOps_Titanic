"""Input contracts and reproducible train/holdout partition."""

import argparse
import hashlib
from pathlib import Path

import pandas as pd
import requests
import yaml
from sklearn.model_selection import train_test_split

RAW = Path("data/raw")
BASE = Path(".")
OUT = BASE / "artifacts"
URLS = {
    "train": "https://raw.githubusercontent.com/justmarkham/DAT8/master/data/titanic.csv",
    "test": "https://raw.githubusercontent.com/agconti/kaggle-titanic/master/data/test.csv",
}
COLUMNS = "PassengerId Pclass Name Sex Age SibSp Parch Ticket Fare Cabin Embarked".split()


def config() -> dict:
    return yaml.safe_load((BASE / "params.yaml").read_text(encoding="utf-8"))


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validate(df: pd.DataFrame, train: bool) -> None:
    expected = set(COLUMNS) | ({"Survived"} if train else set())
    if set(df.columns) != expected or df.empty:
        raise ValueError(f"Unexpected schema or empty input: {set(df.columns) ^ expected}")
    required = list(expected - {"Cabin", "Embarked", "Age", "Fare"})
    if df[required].isna().any().any() or not df.PassengerId.is_unique:
        raise ValueError("Missing required fields or duplicate PassengerId")
    if train and set(df.Survived.unique()) != {0, 1}:
        raise ValueError("Survived must contain both binary classes")
    if not df.Sex.isin(["female", "male"]).all() or not df.Pclass.isin([1, 2, 3]).all():
        raise ValueError("Invalid Sex or Pclass")
    if not df.Embarked.dropna().isin(["S", "C", "Q"]).all():
        raise ValueError("Unexpected embarkation port")
    for col in ["Age", "Fare", "SibSp", "Parch", "PassengerId"]:
        series = pd.to_numeric(df[col].dropna(), errors="raise")
        if series.empty or not ((series >= 0) & (series < float("inf"))).all():
            raise ValueError(f"Invalid values for {col}")


def load(folder: Path = RAW) -> tuple[pd.DataFrame, pd.DataFrame]:
    train, test = [pd.read_csv(folder / f"{key}.csv") for key in URLS]
    validate(train, True)
    validate(test, False)
    if set(train.PassengerId) & set(test.PassengerId):
        raise ValueError("PassengerId overlap between train and test")
    return train, test


def download(folder: Path = RAW) -> None:
    """Opt-in fallback. Never overwrite the user's CSV files."""
    from tempfile import TemporaryDirectory

    if any((folder / f"{name}.csv").exists() for name in URLS):
        raise FileExistsError("Keep existing CSVs. Supply both files or use a new folder.")
    with TemporaryDirectory() as tmp:
        for name, url in URLS.items():
            response = requests.get(url, timeout=30)
            response.raise_for_status()
            text = response.content.decode("utf-8-sig").replace("\r\n", "\n")
            (Path(tmp) / f"{name}.csv").write_bytes((text.rstrip("\n") + "\n").encode())
        train, test = load(Path(tmp))
        if (len(train), len(test), int(train.Survived.sum())) != (891, 418, 342):
            raise ValueError("Unexpected Titanic snapshot")
        folder.mkdir(parents=True, exist_ok=True)
        for name in URLS:
            with (folder / f"{name}.csv").open("xb") as f:
                f.write((Path(tmp) / f"{name}.csv").read_bytes())


def split(train: pd.DataFrame, settings: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    a, b = train_test_split(
        train,
        test_size=settings["holdout"],
        random_state=settings["seed"],
        stratify=train.Survived,
    )
    return a.copy(), b.copy()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()
    if args.download:
        download()
    for name, frame in zip(URLS, load(), strict=True):
        print(name, len(frame), digest(RAW / f"{name}.csv"))
