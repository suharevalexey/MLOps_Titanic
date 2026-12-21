"""Data quality, invariants and leakage tests independent of Kaggle."""

import numpy as np
import pandas as pd
import pytest
from hypothesis import given
from hypothesis import strategies as st

from titanic.data import validate
from titanic.features import FEATURES, Encoder, families


def passengers(n=32):
    return pd.DataFrame(
        [
            dict(
                PassengerId=i + 1,
                Name="Doe, Mr. A" if i % 2 else "Doe, Mrs. B",
                Pclass=1 + i % 3,
                Sex="male" if i % 2 else "female",
                Age=20 + i % 40,
                SibSp=i % 3,
                Parch=0,
                Fare=10.0,
                Embarked="S",
                Cabin=None,
                Ticket=str(i),
                Survived=1 - i % 2,
            )
            for i in range(n)
        ]
    )


@pytest.mark.unit
def test_contract():
    df = passengers()
    validate(df, True)
    with pytest.raises(ValueError):
        validate(df, False)
    with pytest.raises(ValueError):
        validate(df.assign(PassengerId=1), True)
    with pytest.raises(ValueError):
        validate(df.assign(Survived=3), True)


@pytest.mark.property
@given(st.integers(0, 12), st.integers(0, 12))
def test_family_count(siblings, parents):
    df = passengers(2).assign(SibSp=siblings, Parch=parents)
    assert families(df).eq(1 + siblings + parents).all()
    x = Encoder.fit(df).transform(df)
    assert np.all(x[:, FEATURES.index("IsAlone")] == (siblings + parents == 0))


@pytest.mark.unit
def test_fold_statistics_and_independence():
    fit = passengers().assign(Age=25.0)
    enc = Encoder.fit(fit)
    row = fit.iloc[[0]].assign(Age=np.nan, Fare=np.nan, Embarked=None, Name="Unknown")
    changed = pd.concat([row, fit.iloc[[1]].assign(Age=99.0, Fare=500.0)])
    x = enc.transform(row)
    assert np.isfinite(x).all()
    assert x[0, FEATURES.index("Age")] == pytest.approx(25 / 80)
    assert x[0, FEATURES.index("Title_Other")] == 1
    np.testing.assert_array_equal(x, enc.transform(changed)[:1])
    np.testing.assert_array_equal(x, enc.transform(row.assign(Survived=0, PassengerId=999)))
    np.testing.assert_array_equal(x, Encoder(**enc.metadata()["encoder"]).transform(row))
