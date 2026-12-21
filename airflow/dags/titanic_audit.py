"""Daily parity check of batch predictions and the live service."""

import csv
import json
import os
from datetime import datetime, timedelta, timezone
from itertools import islice
from urllib.request import Request, urlopen

from airflow.decorators import dag, task  # ty: ignore[unresolved-import]


@dag(
    dag_id="titanic_parity",
    start_date=datetime(2026, 1, 1, tzinfo=timezone.utc),
    schedule="@daily",
    catchup=False,
    default_args={"retries": 2, "retry_delay": timedelta(minutes=2)},
)
def parity():
    @task
    def extract():
        with open("/input/test.csv", encoding="utf-8-sig") as file:
            return list(islice(csv.DictReader(file), 10))

    @task
    def predict(rows):
        results = {}
        for row in rows:
            data = {key: row[key] for key in ["Name", "Sex"]}
            data.update({key: int(row[key]) for key in ["Pclass", "SibSp", "Parch"]})
            data.update({key: float(row[key]) if row[key] else None for key in ["Fare", "Age"]})
            data["Embarked"] = row["Embarked"] or None
            req = Request(
                os.environ["API_URL"] + "/predict",
                data=json.dumps(data).encode(),
                headers={"Content-Type": "application/json", "X-API-Key": os.getenv("API_KEY", "")},
            )
            with urlopen(req, timeout=10) as response:
                results[row["PassengerId"]] = json.load(response)["Survived"]
        return results

    @task
    def validate(predictions):
        with open("/results/submission.csv", encoding="utf-8") as file:
            truth = {row["PassengerId"]: int(row["Survived"]) for row in csv.DictReader(file)}
        if len(predictions) != 10 or any(truth.get(k) != v for k, v in predictions.items()):
            raise ValueError("Batch and API predictions differ or sample is incomplete")
        print("10 passenger predictions agree with submission.csv")

    validate(predict(extract()))


parity()
