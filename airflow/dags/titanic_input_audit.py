"""Validate a daily test snapshot and send only aggregates through XCom."""

import csv
from datetime import datetime, timedelta, timezone
from pathlib import Path

from airflow.decorators import dag, task  # ty: ignore[unresolved-import]


def summarize(path: Path) -> dict[str, int]:
    with path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        expected = {
            "PassengerId",
            "Age",
            "Sex",
            "Pclass",
            "Name",
            "Parch",
            "Fare",
            "SibSp",
            "Embarked",
        }
        header = set(reader.fieldnames or [])
        if "Survived" in header or not expected <= header:
            raise ValueError("Invalid test schema")
        rows = list(reader)
    ids = {row["PassengerId"] for row in rows if row["PassengerId"]}
    return {
        "count": len(rows),
        "unique": len(ids),
        "missing_age": sum(not row["Age"] for row in rows),
        "missing_fare": sum(not row["Fare"] for row in rows),
    }


def check(stats: dict[str, int]) -> dict[str, float]:
    if stats["count"] != 418 or stats["unique"] != stats["count"]:
        raise ValueError("Input is incomplete or contains duplicate IDs")
    return {key: round(stats[key] / stats["count"], 4) for key in ("missing_age", "missing_fare")}


@dag(
    dag_id="titanic_input_audit",
    start_date=datetime(2026, 1, 1, tzinfo=timezone.utc),
    schedule="0 1 * * *",
    catchup=False,
    default_args={"retries": 2, "retry_delay": timedelta(minutes=2)},
)
def audit():
    @task
    def extract():
        return summarize(Path("/input/test.csv"))

    @task
    def transform(stats):
        return check(stats)

    @task
    def report(rates):
        print("Input missing rates", rates)

    report(transform(extract()))


audit()
