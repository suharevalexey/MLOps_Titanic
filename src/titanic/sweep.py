"""Compare three capacities on the same development folds, never on holdout."""

import copy
from pathlib import Path

import mlflow
import pandas as pd

from titanic.data import OUT, RAW, config, digest, load, split
from titanic.experiment import setup
from titanic.train import compare


def sweep(folder: Path = RAW, out: Path = OUT, settings: dict | None = None) -> pd.DataFrame:
    cfg = copy.deepcopy(settings or config())
    dev, _ = split(load(folder)[0], cfg["split"])
    setup()
    rows = []
    for width in (8, 16, 32):
        cfg["training"]["hidden"] = width
        folds, _ = compare(dev, cfg)
        scores = folds.loc[folds.model == "mlp"]
        metrics = {
            "cv_accuracy": float(scores.accuracy.mean()),
            "cv_std": float(scores.accuracy.std()),
            "cv_f1": float(scores.f1.mean()),
        }
        with mlflow.start_run(run_name=f"capacity-{width}") as run:
            mlflow.log_params({**cfg["training"], **cfg["split"], "dev_rows": len(dev)})
            mlflow.set_tags({"stage": "development", "train_sha256": digest(folder / "train.csv")})
            mlflow.log_metrics(metrics)
            mlflow.log_text(scores.to_csv(index=False), "folds.csv")
            rows.append({"hidden": width, **metrics, "run_id": run.info.run_id})
    summary = pd.DataFrame(rows)
    out.mkdir(parents=True, exist_ok=True)
    summary.to_csv(out / "capacity.csv", index=False, lineterminator="\n")
    return summary


if __name__ == "__main__":
    print(sweep().to_string(index=False))
