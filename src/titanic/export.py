"""Verify predictions before releasing an ONNX model and Kaggle CSV."""

import argparse
import json
from pathlib import Path
from typing import cast

import numpy as np
import onnx
import onnxruntime as ort
import pandas as pd
import torch

from titanic.data import OUT, RAW, digest, load
from titanic.features import FEATURES
from titanic.train import restore, write_json


def export(folder: Path = RAW, out: Path = OUT, submission: Path = Path("submission.csv")) -> dict:
    _, test = load(folder)
    enc, model, meta = restore(out)
    if digest(folder / "train.csv") != meta["train_sha256"]:
        raise ValueError("Input version changed. Run training again.")
    dest = out / "release"
    dest.mkdir(parents=True, exist_ok=True)
    path = dest / "model.onnx"
    torch.onnx.export(
        model,
        (torch.zeros(2, len(FEATURES)),),
        str(path),
        input_names=["features"],
        output_names=["logits"],
        opset_version=18,
        dynamic_axes={"features": {0: "batch"}, "logits": {0: "batch"}},
        dynamo=False,
    )
    onnx.checker.check_model(onnx.load(str(path)))
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    x = enc.transform(test)
    with torch.inference_mode():
        ref = model(torch.from_numpy(x)).numpy()
    logits = cast(np.ndarray, session.run(None, {"features": x})[0])
    np.testing.assert_allclose(logits, ref, atol=1e-5, rtol=1e-5)
    pred = logits.argmax(axis=1)
    np.testing.assert_array_equal(pred, ref.argmax(axis=1))
    version = digest(path)[:12]
    meta.update(
        version=version,
        max_abs_error=float(np.abs(logits - ref).max()),
        test_sha256=digest(folder / "test.csv"),
        predictions=len(test),
    )
    write_json(dest / "metadata.json", meta)
    result = pd.DataFrame({"PassengerId": test.PassengerId, "Survived": pred})
    result.to_csv(submission, index=False, lineterminator="\n")
    return meta


def register(out: Path = OUT, run_id: str | None = None) -> str:
    import mlflow
    import mlflow.onnx

    from titanic.experiment import setup

    setup()
    dest = out / "release"
    meta = json.loads((dest / "metadata.json").read_text(encoding="utf-8"))
    name = "titanic-classifier"
    with mlflow.start_run(run_id=run_id):
        info = mlflow.onnx.log_model(
            onnx.load(str(dest / "model.onnx")),
            name="classifier",
            pip_requirements=[f"onnx=={onnx.__version__}", f"onnxruntime=={ort.__version__}"],
            onnx_execution_providers=["CPUExecutionProvider"],
            extra_files=[str(dest / "metadata.json")],
            save_as_external_data=False,
        )
        entry = mlflow.register_model(info.model_uri, name)
        client = mlflow.MlflowClient()
        client.set_model_version_tag(name, entry.version, "onnx_version", meta["version"])
        client.set_registered_model_alias(name, "candidate", str(entry.version))
        return str(entry.version)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--register", action="store_true")
    if parser.parse_args().register:
        print("MLflow candidate", register())
    else:
        print("ONNX version", export()["version"])
