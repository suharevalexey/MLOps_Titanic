"""Local MLflow tracking and optional torch.profiler trace."""

import argparse
import json
import os
import subprocess
from pathlib import Path

import mlflow
import pandas as pd
import torch

from titanic.data import OUT, load
from titanic.train import restore, write_json


def profile(out: Path = OUT, *, dest: Path | None = None) -> dict:
    enc, model, _ = restore(out)
    x = torch.from_numpy(enc.transform(load()[1].iloc[:32]))
    dest = dest or out / "profile"
    dest.mkdir(parents=True, exist_ok=True)
    with torch.inference_mode():
        model(x)
        with torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU], record_shapes=True
        ) as prof:
            for _ in range(20):
                model(x)
    prof.export_chrome_trace(str(dest / "trace.json"))
    events = sorted(prof.key_averages(), key=lambda e: e.self_cpu_time_total, reverse=True)
    summary = {str(e.key): round(e.self_cpu_time_total, 3) for e in events[:8]}
    write_json(dest / "cpu_us.json", summary)
    return summary


def setup() -> None:
    db = Path("tracking/mlflow.db").resolve()
    db.parent.mkdir(exist_ok=True, parents=True)
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", f"sqlite:///{db.as_posix()}"))
    mlflow.set_experiment("Titanic")


def track(out: Path = OUT) -> str:
    _, _, meta = restore(out)
    setup()
    try:
        rev = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        rev = "uncommitted"
    scores = json.loads((out / "metrics.json").read_text(encoding="utf-8"))
    with mlflow.start_run(run_name="cv-" + meta["winner"]) as run:
        mlflow.log_params(
            {
                **meta["config"]["split"],
                **meta["config"]["training"],
                "architecture": meta["winner"],
            }
        )
        mlflow.set_tags({"git_commit": rev, "train_sha256": meta["train_sha256"]})
        mlflow.log_metrics(scores)
        for name, fold, acc, _ in pd.read_csv(out / "training/cv.csv").itertuples(
            index=False, name=None
        ):
            mlflow.log_metric(f"fold_{name}", float(acc), step=int(fold))
        mlflow.log_artifacts(str(out / "training"), "training")
        return run.info.run_id


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile", action="store_true")
    print(profile() if parser.parse_args().profile else track())
