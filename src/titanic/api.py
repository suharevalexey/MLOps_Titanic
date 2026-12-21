"""Serve passenger records through the same encoder as offline training."""

import hashlib
import json
import os
from pathlib import Path
from typing import Literal, cast

import numpy as np
import onnxruntime as ort
import pandas as pd
from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from titanic.features import FEATURES, Encoder


class Passenger(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    Pclass: Literal[1, 2, 3]
    Name: str = Field(min_length=1, max_length=300)
    Sex: Literal["male", "female"]
    Age: float | None = Field(default=None, ge=0, le=120)
    SibSp: int = Field(ge=0, le=100)
    Parch: int = Field(ge=0, le=100)
    Fare: float | None = Field(default=None, ge=0)
    Embarked: Literal["S", "C", "Q"] | None = None


def create_app(folder: Path | None = None, api_key: str | None = None) -> FastAPI:
    path = folder or Path(os.getenv("MODEL_DIR", "artifacts/release"))
    key = os.getenv("API_KEY") if api_key is None else api_key
    meta = json.loads((path / "metadata.json").read_text(encoding="utf-8"))
    model_file = path / "model.onnx"
    if (
        meta["columns"] != FEATURES
        or meta["version"] != hashlib.sha256(model_file.read_bytes()).hexdigest()[:12]
    ):
        raise ValueError("Model and metadata do not match")
    enc = Encoder(**meta["encoder"])
    session = ort.InferenceSession(str(model_file), providers=["CPUExecutionProvider"])
    app = FastAPI(title="Titanic · survival", version=meta["version"])

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok", "version": meta["version"], "model": meta["winner"]}

    @app.post("/predict")
    def predict(record: Passenger, x_api_key: str | None = Header(default=None)) -> dict:
        if key and key != x_api_key:
            raise HTTPException(status_code=401, detail="Invalid API key")
        row = pd.DataFrame([record.model_dump()]).astype({"Age": float, "Fare": float})
        x = enc.transform(row)
        z = cast(np.ndarray, session.run(None, {"features": x})[0])[0]
        p = np.exp(z - z.max())
        return {
            "Survived": int(z.argmax()),
            "probability": float(p[1] / p.sum()),
            "version": meta["version"],
        }

    return app
