"""Container entrypoint. The shared volume holds the whole release."""

import os

from titanic.data import OUT, config
from titanic.export import export
from titanic.train import train

if __name__ == "__main__":
    cfg = config()
    cfg["training"]["device"] = os.getenv("TRAIN_DEVICE", cfg["training"]["device"])
    train(cfg=cfg)
    print(export(submission=OUT / "submission.csv")["version"])
