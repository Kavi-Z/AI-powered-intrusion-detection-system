"""REST API for the intrusion detector.

Run (from the project folder, with the venv active):
    uvicorn api.main:app --host 127.0.0.1 --port 8000

Then open http://127.0.0.1:8000/docs for interactive documentation.

Endpoints
  GET  /health        model version, alarm budgets and what to expect from each
  POST /predict       JSON flows -> verdicts with reasons
  POST /predict/csv   a CICFlowMeter CSV file -> verdicts with reasons
  POST /explain       reasons for specific flows (e.g. an alert a user opened)

Flows may use this dataset's column names, CICFlowMeter (Java) names or the
Python `cicflowmeter` names. Extra columns such as src_ip/dst_ip/timestamp
are passed through to the results.

Security note: the API has no authentication. Keep it on 127.0.0.1 (the
default above) or put it behind a reverse proxy with auth before exposing it.
"""
from __future__ import annotations

import io
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from fastapi import FastAPI, File, HTTPException, Query, UploadFile  # noqa: E402
from pydantic import BaseModel, Field  # noqa: E402

from ids.engine import Detector  # noqa: E402
from ids.features import MissingFeaturesError  # noqa: E402

MAX_FLOWS_PER_REQUEST = 50_000
MAX_CSV_BYTES = 200 * 1024 * 1024

app = FastAPI(
    title="AI Intrusion Detection API",
    version="1.0",
    description="Scores network flows (CICFlowMeter features) as benign, a known attack family, "
                "or an unknown anomaly, with the reasons behind each alert.",
)
detector = Detector()


class PredictRequest(BaseModel):
    flows: list[dict[str, Any]] = Field(..., description="One object per flow: feature name -> value")
    budget: float | None = Field(None, description="Alarm budget, e.g. 0.001 = 0.1% of benign flows. "
                                                   "See GET /health for the options.")
    explain: bool = True
    max_explain: int | None = Field(100, description="Explain at most this many alerts (null = all)")
    alerts_only: bool = Field(False, description="Return only attack/anomaly results")


def _run(df: pd.DataFrame, budget, explain, max_explain, alerts_only) -> dict:
    if len(df) == 0:
        raise HTTPException(400, "No flows given")
    if len(df) > MAX_FLOWS_PER_REQUEST:
        raise HTTPException(413, f"At most {MAX_FLOWS_PER_REQUEST:,} flows per request")
    try:
        res = detector.detect(df, budget=budget, explain=explain, max_explain=max_explain)
    except MissingFeaturesError as e:
        raise HTTPException(422, {"error": "missing features", "missing": e.missing}) from e
    except ValueError as e:
        raise HTTPException(400, str(e)) from e

    res.insert(0, "index", np.arange(len(res)))
    counts = res["verdict"].value_counts().to_dict()
    if alerts_only:
        res = res[res["verdict"] != "benign"]
    res = res.replace({np.nan: None})
    return {
        "model_version": detector.version,
        "budget": detector.budget(budget).rate,
        "summary": {"flows": int(sum(counts.values())),
                    **{k: int(counts.get(k, 0)) for k in ("benign", "attack", "anomaly")}},
        "results": res.to_dict(orient="records"),
    }


@app.get("/health")
def health() -> dict:
    return {"status": "ok", **detector.info()}


@app.post("/predict")
def predict(req: PredictRequest) -> dict:
    return _run(pd.DataFrame(req.flows), req.budget, req.explain, req.max_explain, req.alerts_only)


@app.post("/predict/csv")
async def predict_csv(
    file: UploadFile = File(..., description="CSV exported by CICFlowMeter"),
    budget: float | None = Query(None),
    explain: bool = Query(True),
    max_explain: int | None = Query(100),
    alerts_only: bool = Query(True),
) -> dict:
    raw = await file.read(MAX_CSV_BYTES + 1)
    if len(raw) > MAX_CSV_BYTES:
        raise HTTPException(413, "CSV too large (max 200 MB)")
    try:
        df = pd.read_csv(io.BytesIO(raw), encoding="latin-1", low_memory=False)
    except Exception as e:  # malformed upload
        raise HTTPException(400, f"Could not read CSV: {e}") from e
    return _run(df, budget, explain, max_explain, alerts_only)


@app.post("/explain")
def explain(req: PredictRequest) -> dict:
    if len(req.flows) > 1000:
        raise HTTPException(413, "Explain at most 1,000 flows per request")
    reasons = detector.explain(pd.DataFrame(req.flows), budget=req.budget)
    return {"model_version": detector.version, "reasons": reasons}
