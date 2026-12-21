"""Compare deployable models by cross-validation and evaluate the winner once."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold
from torch import nn

from titanic.data import OUT, RAW, config, digest, load, split
from titanic.features import FEATURES, Encoder

CANDIDATES = ("linear", "mlp")


def write_json(path: Path, values: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(values, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )


def network(name: str, hidden: int) -> nn.Module:
    if name == "linear":
        return nn.Linear(len(FEATURES), 2)
    if name == "mlp":
        return nn.Sequential(nn.Linear(len(FEATURES), hidden), nn.ReLU(), nn.Linear(hidden, 2))
    raise ValueError(name)


def fit(name: str, df: pd.DataFrame, cfg: dict) -> tuple[Encoder, nn.Module, list[float]]:
    opt = cfg["training"]
    torch.manual_seed(cfg["split"]["seed"])
    torch.set_num_threads(1)
    device = torch.device(opt["device"])
    enc = Encoder.fit(df)
    x = torch.tensor(enc.transform(df), device=device)
    y = torch.tensor(df.Survived.to_numpy(), dtype=torch.long, device=device)
    model = network(name, opt["hidden"]).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=opt["lr"], weight_decay=opt["weight_decay"]
    )
    losses = []
    for _ in range(opt["epochs"]):
        optimizer.zero_grad()
        loss = nn.functional.cross_entropy(model(x), y)
        if not torch.isfinite(loss):
            raise ArithmeticError("Non-finite training loss")
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    return enc, model.cpu().eval(), losses


@torch.no_grad()
def predict(encoder: Encoder, model: nn.Module, df: pd.DataFrame) -> np.ndarray:
    return model(torch.from_numpy(encoder.transform(df))).argmax(1).numpy()


def scores(y, pred) -> dict[str, float]:
    return {
        "accuracy": float(accuracy_score(y, pred)),
        "f1": float(f1_score(y, pred, zero_division=0)),
    }


def compare(dev: pd.DataFrame, cfg: dict) -> tuple[pd.DataFrame, str]:
    setup = cfg["split"]
    cv = StratifiedKFold(n_splits=setup["folds"], shuffle=True, random_state=setup["seed"])
    rows = []
    for fold, (i, j) in enumerate(cv.split(dev, dev.Survived), start=1):
        a, b = dev.iloc[i], dev.iloc[j]
        preds = {"sex_rule": b.Sex.eq("female").astype(int).to_numpy()}
        for name in CANDIDATES:
            enc, model, _ = fit(name, a, cfg)
            preds[name] = predict(enc, model, b)
        for name, p in preds.items():
            rows.append({"model": name, "fold": fold, **scores(b.Survived, p)})
    table = pd.DataFrame(rows)
    avg = table.groupby("model")[["accuracy", "f1"]].mean()
    best = max(CANDIDATES, key=lambda n: (avg.loc[n, "accuracy"], avg.loc[n, "f1"]))
    return table, best


def evaluate(dev: pd.DataFrame, holdout: pd.DataFrame, winner: str, cfg: dict) -> dict:
    if set(dev.PassengerId) & set(holdout.PassengerId):
        raise ValueError("Train and holdout overlap")
    enc, model, _ = fit(winner, dev, cfg)
    p = predict(enc, model, holdout)
    y = holdout.Survived
    return {
        **scores(y, p),
        "n": len(y),
        "confusion": confusion_matrix(y, p, labels=[0, 1]).tolist(),
        "baseline": scores(y, holdout.Sex.eq("female").astype(int)),
    }


def train(folder: Path = RAW, out: Path = OUT, cfg: dict | None = None) -> dict:
    cfg = cfg or config()
    df, _ = load(folder)
    dev, holdout = split(df, cfg["split"])
    folds, best = compare(dev, cfg)
    result = evaluate(dev, holdout, best, cfg)
    enc, model, losses = fit(best, df, cfg)
    target = out / "training"
    target.mkdir(parents=True, exist_ok=True)
    folds.to_csv(target / "cv.csv", index=False, lineterminator="\n")
    torch.save(model.state_dict(), target / "weights.pt")
    write_json(target / "loss.json", {"loss": losses})
    meta = {
        "winner": best,
        "config": cfg,
        "train_sha256": digest(folder / "train.csv"),
        "rows": len(df),
        "holdout": result,
        **enc.metadata(),
    }
    write_json(target / "model.json", meta)
    write_json(
        out / "metrics.json",
        {
            "holdout_accuracy": result["accuracy"],
            "holdout_f1": result["f1"],
            "baseline_accuracy": result["baseline"]["accuracy"],
            **{f"cv_{k}": v for k, v in folds.groupby("model").accuracy.mean().items()},
        },
    )
    return meta


def restore(out: Path = OUT) -> tuple[Encoder, nn.Module, dict]:
    folder = out / "training"
    meta = json.loads((folder / "model.json").read_text(encoding="utf-8"))
    if FEATURES != meta["columns"]:
        raise ValueError("Feature order has changed. Retrain the model.")
    model = network(meta["winner"], meta["config"]["training"]["hidden"])
    model.load_state_dict(torch.load(folder / "weights.pt", map_location="cpu", weights_only=True))
    return Encoder(**meta["encoder"]), model.eval(), meta


if __name__ == "__main__":
    print(train()["holdout"])
