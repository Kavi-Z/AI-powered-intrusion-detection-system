"""Tests for the detection engine, column-name handling and the API.

    pytest -q
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from ids.config import PROCESSED_DIR  # noqa: E402
from ids.engine import Detector  # noqa: E402
from ids.features import _JAVA, _PY, MissingFeaturesError, to_model_columns  # noqa: E402


@pytest.fixture(scope="module")
def det() -> Detector:
    return Detector()


@pytest.fixture(scope="module")
def replay() -> pd.DataFrame:
    df = pd.read_parquet(PROCESSED_DIR / "replay_sample.parquet")
    # a fixed mix: 300 benign + up to 40 flows of every attack family
    parts = [df[df["Family"] == "Benign"].head(300)]
    parts += [g.head(40) for f, g in df.groupby("Family", observed=True) if f != "Benign"]
    return pd.concat(parts)


# --------------------------------------------------------------------------- engine
def test_output_shape_and_values(det, replay):
    res = det.detect(replay)
    assert len(res) == len(replay)
    assert set(res["verdict"]) <= {"benign", "attack", "anomaly"}
    assert (res.loc[res.verdict == "benign", "family"] == "").all()
    assert (res.loc[res.verdict == "anomaly", "family"] == "Unknown").all()
    assert res.loc[res.verdict == "attack", "family"].isin(
        ["DoS", "DDoS", "PortScan", "BruteForce", "WebAttack", "Bot", "Rare", "Unclear"]).all()


def test_catches_known_attacks_and_spares_benign(det, replay):
    res = det.detect(replay, explain=False)
    truth = replay["IsAttack"].to_numpy() == 1
    flagged = res["verdict"].to_numpy() != "benign"
    assert flagged[truth].mean() > 0.9, "should catch >90% of known attacks"
    assert flagged[~truth].mean() < 0.02, "should flag <2% of benign flows"


def test_alerts_have_reasons(det, replay):
    res = det.detect(replay, max_explain=None)
    alerts = res[res.verdict != "benign"]
    assert len(alerts) > 0
    for reasons in alerts["reasons"]:
        assert 1 <= len(reasons) <= 5
        assert {"feature", "value", "normal_median", "weight", "text"} <= set(reasons[0])


def test_max_explain_caps_work(det, replay):
    res = det.detect(replay, max_explain=3)
    attacks = res[res.verdict == "attack"]
    assert attacks["explained"].sum() == min(3, len(attacks))
    late = attacks[~attacks["explained"]].index[:1]
    if len(late):  # unexplained alerts can be explained on demand
        assert len(det.explain(replay.loc[late])[0]) == 5


def test_budget_trades_alerts(det, replay):
    strict = (det.detect(replay, budget=0.0005, explain=False).verdict != "benign").sum()
    loose = (det.detect(replay, budget=0.01, explain=False).verdict != "benign").sum()
    assert loose >= strict


def test_unknown_budget_rejected(det, replay):
    with pytest.raises(ValueError):
        det.detect(replay.head(5), budget=0.123)


# --------------------------------------------------------------------------- columns
def _rename_to(df: pd.DataFrame, table: dict, features: list[str]) -> pd.DataFrame:
    """Rename our columns to a tool's spelling, using that tool's alias table."""
    reverse = {}
    for alias, ours in table.items():
        reverse.setdefault(ours, alias)
    return df[features].rename(columns=reverse)


@pytest.mark.parametrize("table", [_JAVA, _PY], ids=["cicflowmeter-java", "cicflowmeter-python"])
def test_tool_column_names_give_same_result(det, replay, table):
    ours = det.detect(replay, explain=False)
    renamed = _rename_to(replay, table, det.features)
    theirs = det.detect(renamed, explain=False)
    assert (ours["verdict"].to_numpy() == theirs["verdict"].to_numpy()).all()


def test_metadata_passes_through(det, replay):
    df = replay.head(3)[det.features].copy()
    df.insert(0, "Src IP", ["10.0.0.1", "10.0.0.2", "10.0.0.3"])
    df["Dst Port"] = [22, 80, 443]
    res = det.detect(df, explain=False)
    assert list(res["src_ip"]) == ["10.0.0.1", "10.0.0.2", "10.0.0.3"]
    assert list(res["dst_port"]) == [22, 80, 443]


def test_missing_features_reported(det, replay):
    df = replay.head(3)[det.features].drop(columns=["Flow Duration", "Protocol"])
    with pytest.raises(MissingFeaturesError) as e:
        det.detect(df)
    assert set(e.value.missing) == {"Flow Duration", "Protocol"}


def test_bad_values_cleaned_and_flagged(det, replay):
    df = replay.head(4)[det.features].copy()
    df.iloc[0, 0] = np.inf
    df.iloc[1, 1] = np.nan
    df.iloc[2, 2] = -5
    X, _, issue = to_model_columns(df, det.features)
    assert np.isfinite(X.to_numpy()).all() and (X.to_numpy() >= 0).all()
    assert list(issue) == [True, True, False, False]


# --------------------------------------------------------------------------- API
@pytest.fixture(scope="module")
def client():
    from fastapi.testclient import TestClient

    from api.main import app
    return TestClient(app)


def test_api_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok" and body["n_features"] in (54, 66) and body["budgets"]


def test_api_predict(client, replay, det):
    flows = replay.head(60)[det.features].to_dict(orient="records")
    r = client.post("/predict", json={"flows": flows, "budget": 0.001})
    assert r.status_code == 200
    body = r.json()
    assert body["summary"]["flows"] == 60 and len(body["results"]) == 60


def test_api_missing_features_is_422(client, replay, det):
    flows = replay.head(2)[det.features[:10]].to_dict(orient="records")
    r = client.post("/predict", json={"flows": flows})
    assert r.status_code == 422
    assert "missing" in r.json()["detail"]


def test_api_csv_upload(client, replay, det):
    csv = _rename_to(replay.head(200), _JAVA, det.features).to_csv(index=False)
    r = client.post("/predict/csv?alerts_only=true", files={"file": ("flows.csv", csv, "text/csv")})
    assert r.status_code == 200
    body = r.json()
    assert body["summary"]["flows"] == 200
    assert all(x["verdict"] != "benign" for x in body["results"])
