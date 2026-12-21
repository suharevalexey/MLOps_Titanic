"""Serializable preprocessing fitted only on the training part of a fold."""

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

TITLES = ("Mr", "Miss", "Mrs", "Master", "Other")
PORTS = ("C", "Q", "S")
FEATURES = [
    "Pclass",
    "Female",
    "Age",
    "AgeMissing",
    "LogFare",
    "FamilySize",
    "IsAlone",
    *[f"Title_{v}" for v in TITLES],
    *[f"Port_{v}" for v in PORTS],
]


def families(df: pd.DataFrame) -> pd.Series:
    return df.SibSp + df.Parch + 1


@dataclass(frozen=True)
class Encoder:
    age: float
    by_group: dict[str, float]
    fare: float
    port: str

    @classmethod
    def fit(cls, df: pd.DataFrame) -> "Encoder":
        groups = df.groupby(["Sex", "Pclass"]).Age.median().dropna()
        if groups.empty or df.Fare.dropna().empty or df.Embarked.dropna().empty:
            raise ValueError("Insufficient data to fit the encoder")
        return cls(
            float(df.Age.median()),
            {f"{s}-{c}": float(v) for (s, c), v in groups.items()},
            float(df.Fare.median()),
            str(df.Embarked.mode().iloc[0]),
        )

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        keys = df.Sex.astype(str) + "-" + df.Pclass.astype(str)
        age = df.Age.fillna(keys.map(self.by_group)).fillna(self.age)
        title = df.Name.str.extract(r",\s*([^.]*)\.", expand=False).str.strip()
        title = title.replace({"Mlle": "Miss", "Ms": "Miss", "Mme": "Mrs"})
        title = title.where(title.isin(TITLES), "Other")
        port = df.Embarked.fillna(self.port)
        size = families(df)
        columns = [
            (df.Pclass - 1) / 2,
            df.Sex.eq("female"),
            age / 80,
            df.Age.isna(),
            np.log1p(df.Fare.fillna(self.fare)) / 6,
            size / 10,
            size.eq(1),
            *(title.eq(value) for value in TITLES),
            *(port.eq(value) for value in PORTS),
        ]
        x = np.column_stack(columns).astype(np.float32)
        if x.shape[1] != len(FEATURES) or not np.isfinite(x).all():
            raise ValueError("Invalid feature matrix")
        return x

    def metadata(self) -> dict:
        return {"columns": FEATURES, "encoder": asdict(self)}
