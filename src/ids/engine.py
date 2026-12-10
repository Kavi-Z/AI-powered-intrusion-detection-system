"""The detection engine: flows in, verdicts with reasons out.

Shared by the API (api/main.py) and the dashboard (dashboard/app.py), so both
always make the same decision for the same flow.

For each flow:
  1. attack/benign classifier score  >= threshold  -> "attack"
        the family model then names it (DoS, PortScan, ...), or says "Unclear" when
        no attack type reaches MIN_NAME_CONFIDENCE
  2. otherwise autoencoder error     >= threshold  -> "anomaly"
        family "Unknown": unlike normal traffic, but not like a known attack
  3. otherwise                                      -> "benign"
Thresholds come from the chosen alarm budget (see scripts/build_detector.py).

Every alert carries its top reasons:
  * attack : SHAP values from the classifier ("this pushed it towards attack")
  * anomaly: the features the autoencoder found most unusual
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from .config import MODELS_DIR
from .explain import shap_values
from .features import META_COLUMNS, to_model_columns

DETECTOR_FILE = MODELS_DIR / "detector.joblib"

# The family model must be at least this sure before an alert gets a name. In the
# lab, every wrongly named alert had <= 0.09 here and every correct type averaged
# >= 0.90; on the CIC-IDS2017 test set 99.99% of caught attacks still get a name.
MIN_NAME_CONFIDENCE = 0.5
UNCLEAR = "Unclear"

SEVERITY = {
    "Bot": "critical", "Rare": "critical",
    "DDoS": "high", "DoS": "high", "BruteForce": "high", "WebAttack": "high",
    "PortScan": "medium", "Unknown": "medium", "Unclear": "medium",
}
FAMILY_DESCRIPTION = {
    "DoS": "Denial of service: overwhelming one server so real users can't reach it",
    "DDoS": "Distributed denial of service: a flood from many machines",
    "PortScan": "Port scan: probing which services a machine exposes",
    "BruteForce": "Password guessing against FTP/SSH logins",
    "WebAttack": "Attack on a web application (brute force, XSS or SQL injection)",
    "Bot": "Infected machine talking to its controller",
    "Rare": "Rare attack seen in training (Infiltration or Heartbleed)",
    "Unclear": "Looks like an attack, but the model can't tell which type: investigate",
    "Unknown": "Unlike normal traffic and unlike any known attack: investigate",
}


@dataclass
class Budget:
    rate: float
    clf_threshold: float
    ae_threshold: float
    expected_false_alarms_per_day: float
    expected_detection_rate: float


class Detector:
    def __init__(self, path: Path = DETECTOR_FILE):
        if not Path(path).exists():
            raise FileNotFoundError(f"{path} not found. Run: python scripts/build_detector.py")
        b = joblib.load(path)
        self.version: str = b["version"]
        self.features: list[str] = b["features"]
        self.binary = b["binary"]
        self.family = b["family"]
        self.family_classes = np.asarray(b["family_classes"])
        self.autoencoder = b["autoencoder"]
        self.benign_median: dict = b["benign_median"]
        self.benign_p99: dict = b["benign_p99"]
        self.default_budget: float = b["default_budget"]
        self.budgets = {
            float(r): Budget(float(r), v["clf_threshold"], v["ae_threshold"],
                             v["test_false_alarms_per_day"], v["test_detection_rate"])
            for r, v in b["budgets"].items()
        }
        self.budget_details = b["budgets"]
        self.trained_on: str = b["trained_on"]
        self._attack_cols = np.flatnonzero(self.family_classes != "Benign")

    # ------------------------------------------------------------------ #
    def budget(self, rate: float | None) -> Budget:
        rate = self.default_budget if rate is None else float(rate)
        if rate not in self.budgets:
            raise ValueError(f"Unknown budget {rate}. Choose one of {sorted(self.budgets)}")
        return self.budgets[rate]

    def detect(self, flows: pd.DataFrame, budget: float | None = None,
               explain: bool = True, top_k: int = 5, max_explain: int | None = 100) -> pd.DataFrame:
        """Score flows. Raises MissingFeaturesError if required columns are absent.

        Scoring runs at ~10k flows/s; explaining an alert costs ~6 ms, so only
        the first `max_explain` alerts of each kind are explained (None = all).
        The rest have `explained = False`; call explain() on them when needed.
        """
        bud = self.budget(budget)
        X, meta, issue = to_model_columns(flows, self.features)

        p_attack = self.binary.predict_proba(X)[:, 1]
        ae_score = self.autoencoder.score(X)
        fam_p = self.family.predict_proba(X)
        # Name the attack only when the family model is sure; otherwise say so.
        fam_attack_p = fam_p[:, self._attack_cols]
        fam_conf = fam_attack_p.max(1)
        fam_attack = np.where(fam_conf >= MIN_NAME_CONFIDENCE,
                              self.family_classes[self._attack_cols][fam_attack_p.argmax(1)], UNCLEAR)

        is_attack = p_attack >= bud.clf_threshold
        is_anomaly = ~is_attack & (ae_score >= bud.ae_threshold)
        verdict = np.where(is_attack, "attack", np.where(is_anomaly, "anomaly", "benign"))
        family = np.where(is_attack, fam_attack, np.where(is_anomaly, "Unknown", ""))

        out = meta.reindex(columns=[c for c in META_COLUMNS if c in meta.columns]).copy()
        out["verdict"] = verdict
        out["family"] = family
        out["severity"] = [SEVERITY.get(f, "") for f in family]
        out["attack_probability"] = p_attack.round(4)
        out["anomaly_ratio"] = (ae_score / bud.ae_threshold).round(3)  # >= 1 means anomalous
        out["data_issue"] = issue.to_numpy()
        out["reasons"] = [[] for _ in range(len(out))]
        out["explained"] = verdict == "benign"  # benign flows need no reasons

        if explain:
            cap = None if max_explain is None else max_explain
            col_r, col_e = out.columns.get_loc("reasons"), out.columns.get_loc("explained")
            for rows, kind in ((np.flatnonzero(is_attack)[:cap], "shap"),
                               (np.flatnonzero(is_anomaly)[:cap], "error")):
                for row, reasons in zip(rows, self._explain_rows(X.iloc[rows], kind, top_k)):
                    out.iat[row, col_r] = reasons
                    out.iat[row, col_e] = True
        return out

    def explain(self, flows: pd.DataFrame, budget: float | None = None, top_k: int = 5) -> list[list[dict]]:
        """Reasons for specific flows (e.g. an alert a user clicked on)."""
        res = self.detect(flows, budget=budget, explain=True, top_k=top_k, max_explain=None)
        return res["reasons"].tolist()

    def _explain_rows(self, X: pd.DataFrame, kind: str, top_k: int) -> list[list[dict]]:
        if len(X) == 0:
            return []
        if kind == "shap":
            weights = shap_values(self.binary, X)
        else:
            # Features the autoencoder rebuilt worst, preferring those whose value
            # is genuinely far from normal (|z| > 2 against benign training data)
            # over ones that are merely hard to reconstruct.
            err = self.autoencoder.feature_errors(X)
            z = np.abs(self.autoencoder._prep(X))
            weights = err * np.where(z > 2, 1.0, 0.01)
        return [self._reasons(X.iloc[i], weights[i], top_k, kind) for i in range(len(X))]

    def _reasons(self, x: pd.Series, weights: np.ndarray, k: int, kind: str) -> list[dict]:
        order = np.argsort(-np.abs(weights))[:k]
        reasons = []
        for i in order:
            f = self.features[i]
            v, med = float(x.iloc[i]), float(self.benign_median[f])
            reasons.append({
                "feature": f,
                "value": v,
                "normal_median": med,
                "weight": float(weights[i]),
                "kind": kind,
                "text": describe(f, v, med, float(self.benign_p99[f]), kind, float(weights[i])),
            })
        return reasons

    def info(self) -> dict:
        return {
            "version": self.version,
            "trained_on": self.trained_on,
            "n_features": len(self.features),
            "default_budget": self.default_budget,
            "budgets": {
                r: {"expected_false_alarms_per_day": round(b.expected_false_alarms_per_day, 1),
                    "expected_detection_rate_known_attacks": round(b.expected_detection_rate, 4)}
                for r, b in sorted(self.budgets.items())
            },
            "families": FAMILY_DESCRIPTION,
        }


def _fmt(v: float) -> str:
    if v == 0:
        return "0"
    if abs(v) >= 1e6:
        return f"{v:,.0f}"
    if abs(v) >= 100:
        return f"{v:,.0f}"
    return f"{v:.3g}"


def describe(feature: str, value: float, median: float, p99: float, kind: str, weight: float) -> str:
    """One readable line, e.g. 'Bwd Packet Length Std is 0 (normal ~412)'."""
    if value > p99:
        rel = "far above normal"
    elif median > 0 and value > 3 * median:
        rel = "above normal"
    elif median > 0 and value < median / 3:
        rel = "below normal"
    else:
        rel = "around normal"
    if kind == "shap":
        direction = "points to attack" if weight > 0 else "points to benign"
    else:
        direction = "unusual"
    return f"{feature} = {_fmt(value)} (normal ~{_fmt(median)}, {rel}); {direction}"
