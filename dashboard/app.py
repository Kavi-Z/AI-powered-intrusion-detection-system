"""Streamlit dashboard for the intrusion detector.

Run (from the project folder, with the venv active):
    streamlit run dashboard/app.py

Modes
  Replay  streams held-out test flows (never used for training) through the
          detector, as if they were live traffic. Because the true label is
          known, the dashboard also shows what was caught and what was missed.
  Upload  analyses a CSV exported by CICFlowMeter from your own traffic.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import altair as alt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from ids.config import DATA_DIR, PROCESSED_DIR  # noqa: E402
from ids.engine import FAMILY_DESCRIPTION, Detector  # noqa: E402
from ids.features import MissingFeaturesError  # noqa: E402

REPLAY_FILE = PROCESSED_DIR / "replay_sample.parquet"
LIVE_TAIL = 20_000         # most recent live results shown
KEEP_ROWS = 60_000        # results kept in memory during replay
KEEP_ALERT_FEATURES = 5_000

# Fixed family -> colour (categorical palette, fixed order; never re-coloured by rank)
FAMILIES = ["DoS", "DDoS", "PortScan", "BruteForce", "WebAttack", "Bot", "Rare", "Unknown", "Unclear"]
PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647", "#8a8f98"]
FAMILY_SCALE = alt.Scale(domain=FAMILIES, range=PALETTE)
SEVERITY_ICON = {"critical": "🔴 critical", "high": "🟠 high", "medium": "🟡 medium"}

st.set_page_config(page_title="AI Intrusion Detection", page_icon="🛡️", layout="wide")


# --------------------------------------------------------------------------- #
@st.cache_resource
def load_detector() -> Detector:
    return Detector()


@st.cache_data
def load_replay() -> pd.DataFrame:
    return pd.read_parquet(REPLAY_FILE)


def load_live_results(path: Path, tail: int = LIVE_TAIL) -> pd.DataFrame:
    """Last `tail` verdicts written by scripts/live_capture.py."""
    import json
    from collections import deque

    with open(path, encoding="utf-8") as fh:
        lines = deque(fh, maxlen=tail)
    if not lines:
        return pd.DataFrame()
    res = pd.DataFrame([json.loads(x) for x in lines])
    res["time"] = pd.to_datetime(res["time"]).dt.floor("s")
    if "reasons" not in res:
        res["reasons"] = None
    res["reasons"] = res["reasons"].apply(lambda r: r if isinstance(r, list) else [])
    res["family"] = res["family"].fillna("")
    return res


def budget_label(det: Detector, rate: float) -> str:
    return f"{rate:.2%}  (~{det.budgets[rate].expected_false_alarms_per_day:,.0f} false alarms/day)"


def init_state():
    defaults = {"pos": 0, "running": False, "results": pd.DataFrame(), "alert_X": pd.DataFrame(),
                "ticks": 0, "started": None, "processed": 0}
    for k, v in defaults.items():
        st.session_state.setdefault(k, v)


def reset_replay():
    for k in ("pos", "results", "alert_X", "ticks", "started", "processed"):
        st.session_state.pop(k, None)
    st.session_state.running = False
    init_state()


# --------------------------------------------------------------------------- #
def replay_step(det: Detector, data: pd.DataFrame, batch: int, budget: float):
    s = st.session_state
    start = s.pos % len(data)
    chunk = data.iloc[start:start + batch]
    if len(chunk) < batch:  # wrap around
        chunk = pd.concat([chunk, data.iloc[: batch - len(chunk)]])
    s.pos = start + batch

    res = det.detect(chunk, budget=budget, explain=True, max_explain=20)
    res.index = chunk.index
    res["time"] = pd.Timestamp.now().floor("s")
    res["true_label"] = chunk["Label"].astype(str).to_numpy()
    res["true_family"] = chunk["Family"].astype(str).to_numpy()
    res["flow_ref"] = chunk.index.to_numpy()

    alerts = res[res["verdict"] != "benign"]
    s.results = pd.concat([s.results, res], ignore_index=True).tail(KEEP_ROWS)
    if len(alerts):
        s.alert_X = pd.concat([s.alert_X, chunk.loc[alerts.index, det.features]]).tail(KEEP_ALERT_FEATURES)
    s.ticks += 1
    s.processed += len(chunk)
    s.started = s.started or time.time()


def kpis(res: pd.DataFrame, replay: bool, elapsed: float | None = None):
    alerts = res[res["verdict"] != "benign"]
    n_flows = int((res["verdict"] != "rule").sum())
    cols = st.columns(6 if replay else 4)
    cols[0].metric("Flows analysed", f"{n_flows:,}")
    cols[1].metric("Known-attack alerts", f"{(res['verdict'] == 'attack').sum():,}")
    cols[2].metric("Unknown anomalies", f"{(res['verdict'] == 'anomaly').sum():,}")
    if replay:
        truth_attack = res["true_family"] != "Benign"
        caught = (res["verdict"] != "benign") & truth_attack
        false_alarm = (res["verdict"] != "benign") & ~truth_attack
        cols[3].metric("Attacks caught", f"{caught.sum() / max(truth_attack.sum(), 1):.1%}",
                       help="Share of truly malicious flows that raised an alert (replay only)")
        cols[4].metric("False alarms", f"{false_alarm.sum():,}",
                       help="Benign flows that raised an alert (replay only)")
        cols[5].metric("Flows / second", f"{len(res) / elapsed:,.0f}" if elapsed else "–")
    elif (res["verdict"] == "rule").any():
        cols[3].metric("Rule alerts", f"{(res['verdict'] == 'rule').sum():,}",
                       help="Cross-flow rules: port scans and password guessing")
    else:
        cols[3].metric("Alert rate", f"{len(alerts) / max(n_flows, 1):.2%}")


def charts(res: pd.DataFrame, over_time: bool):
    alerts = res[res["verdict"] != "benign"]
    if alerts.empty:
        st.info("No alerts yet.")
        return
    left, right = st.columns([2, 1]) if over_time else (None, st.container())
    by_fam = alerts.groupby("family").size().reindex(FAMILIES).dropna().reset_index(name="alerts")
    if over_time:
        t = alerts.groupby(["time", "family"]).size().reset_index(name="alerts")
        left.altair_chart(
            alt.Chart(t, title="Alerts over time").mark_bar(cornerRadiusTopLeft=2, cornerRadiusTopRight=2)
            .encode(x=alt.X("time:T", title=None, axis=alt.Axis(format="%H:%M:%S", labelOverlap=True)), y=alt.Y("alerts:Q", title="Alerts"),
                    color=alt.Color("family:N", scale=FAMILY_SCALE, title="Family"),
                    order=alt.Order("family:N"),
                    tooltip=["time:T", "family:N", "alerts:Q"])
            .properties(height=260),
            width="stretch",
        )
    right.altair_chart(
        alt.Chart(by_fam, title="Alerts by family")
        .mark_bar(cornerRadiusTopRight=3, cornerRadiusBottomRight=3, height=16)
        .encode(y=alt.Y("family:N", sort=FAMILIES, title=None, axis=alt.Axis(labelOverlap=False)),
                x=alt.X("alerts:Q", title="Alerts"),
                color=alt.Color("family:N", scale=FAMILY_SCALE, legend=None),
                tooltip=["family:N", "alerts:Q"])
        .properties(height=260),
        width="stretch",
    )


def alert_table(res: pd.DataFrame, replay: bool, key: str):
    alerts = res[res["verdict"] != "benign"].iloc[::-1].head(300)
    if alerts.empty:
        return None
    show = pd.DataFrame({
        "time": alerts["time"].dt.strftime("%H:%M:%S") if "time" in alerts else alerts.get("timestamp", ""),
        "verdict": alerts["verdict"],
        "family": alerts["family"],
        "severity": alerts["severity"].map(SEVERITY_ICON),
        "attack prob.": alerts["attack_probability"],
        "anomaly ratio": alerts["anomaly_ratio"],
    }, index=alerts.index)
    for c in ("src_ip", "src_port", "dst_ip", "dst_port"):
        if c in alerts:
            show[c] = alerts[c]
    if replay:
        show["true label"] = alerts["true_label"]
        show["correct?"] = np.where(alerts["true_family"] == "Benign", "❌ false alarm",
                                    np.where(alerts["true_family"] == alerts["family"], "✅",
                                             "⚠️ attack, other family"))
    st.caption("Latest alerts (newest first). **Tick the box at the left of a row**: the reasons it was flagged appear below the table.")
    ev = st.dataframe(show, width="stretch", height=320, hide_index=True,
                      on_select="rerun", selection_mode="single-row", key=key)
    rows = ev.selection.rows if ev and ev.selection else []
    return alerts.iloc[rows[0]] if rows else None


def alert_detail(det: Detector, alert: pd.Series, features: pd.DataFrame | None, budget: float):
    st.subheader(f"{alert['family']} · {SEVERITY_ICON.get(alert['severity'], '')}")
    st.write(FAMILY_DESCRIPTION.get(alert["family"], ""))
    if alert["verdict"] == "rule":
        st.write("Raised by a cross-flow rule: a pattern across many flows that no single flow shows.")
        for r in alert["reasons"]:
            st.markdown(f"- {r['text']}")
        return
    if alert["verdict"] == "attack":
        st.write(f"Attack probability **{alert['attack_probability']:.1%}**: the attack/benign "
                 "classifier recognised a known attack pattern.")
    else:
        st.write(f"Anomaly ratio **{alert['anomaly_ratio']:.1f}×** the alarm threshold: the "
                 "autoencoder (trained on normal traffic only) could not reproduce this flow.")
    reasons = alert["reasons"]
    if (not alert.get("explained", True) or not reasons) and features is not None:
        reasons = det.explain(features.to_frame().T, budget=budget)[0]
    if not reasons:
        st.caption("No explanation available.")
        return
    st.markdown("**Why it was flagged** (strongest first)")
    for r in reasons:
        st.markdown(f"- {r['text']}")
    df = pd.DataFrame(reasons)
    if alert["verdict"] == "attack":
        df["direction"] = np.where(df["weight"] > 0, "towards attack", "towards benign")
        chart = alt.Chart(df).mark_bar(height=14).encode(
            y=alt.Y("feature:N", sort=None, title=None, axis=alt.Axis(labelLimit=260)), x=alt.X("weight:Q", title="SHAP contribution"),
            color=alt.Color("direction:N", scale=alt.Scale(domain=["towards attack", "towards benign"],
                                                            range=["#ec4647", "#257de0"]), title=None),
            tooltip=["feature", "value", "normal_median", "weight"])
    else:
        chart = alt.Chart(df).mark_bar(height=14, color="#ec4647").encode(
            y=alt.Y("feature:N", sort=None, title=None, axis=alt.Axis(labelLimit=260)), x=alt.X("weight:Q", title="How unusual"),
            tooltip=["feature", "value", "normal_median"])
    st.altair_chart(chart.properties(height=40 * len(df) + 30), width="stretch")


def model_card(det: Detector):
    with st.expander("About this model: what it can and can't do"):
        st.markdown(f"**Version** {det.version} · {det.trained_on} · {len(det.features)} flow features")
        rows = [{"alarm budget": f"{r:.2%}",
                 "expected false alarms / day": round(b.expected_false_alarms_per_day),
                 "known attacks caught (test set)": f"{b.expected_detection_rate:.2%}"}
                for r, b in sorted(det.budgets.items())]
        st.table(pd.DataFrame(rows))
        st.markdown(
            "- **Strong** on attack types it was trained on (DoS, DDoS, port scans, brute force, "
            "web attacks, bots).\n"
            "- **Limited** on brand-new attack types: in leave-one-out tests it caught 26–40% of "
            "unseen families on average; unseen brute force and bot traffic were not caught.\n"
            "- Trained on one lab network (CIC-IDS2017, 2017). Validate on your own traffic and "
            "use it **alongside** a signature IDS such as Suricata or Snort, not instead of one.\n"
            "- False alarms per day assume ~372k benign flows/day, like the training network.")


# --------------------------------------------------------------------------- #
def main():
    init_state()
    det = load_detector()

    st.sidebar.title("🛡️ AI Intrusion Detection")
    mode = st.sidebar.radio("Source", ["Replay (demo)", "Live capture", "Upload CICFlowMeter CSV"])
    rates = sorted(det.budgets)
    budget = st.sidebar.select_slider("Alarm budget", options=rates, value=det.default_budget,
                                      format_func=lambda r: budget_label(det, r),
                                      help="Share of normal flows allowed to raise an alarm. Higher "
                                           "catches more attacks but costs more false alarms.")

    st.title("Network intrusion detection")
    if mode.startswith("Replay"):
        data = load_replay()
        batch = st.sidebar.slider("Flows per second", 100, 3000, 500, step=100)
        c1, c2, c3 = st.sidebar.columns(3)
        if c1.button("▶ Start", width="stretch"):
            st.session_state.running = True
        if c2.button("⏸ Pause", width="stretch"):
            st.session_state.running = False
        if c3.button("↺ Reset", width="stretch"):
            reset_replay()
        st.sidebar.caption(f"Replaying {len(data):,} held-out test flows "
                           f"({data['IsAttack'].mean():.0%} attacks) never seen in training.")

        @st.fragment(run_every=1.0 if st.session_state.running else None)
        def live():
            s = st.session_state
            if s.running:
                replay_step(det, data, batch, budget)
            if s.results.empty:
                st.info("Press **▶ Start** in the sidebar to stream traffic through the detector.")
                return
            elapsed = time.time() - s.started if s.started else None
            kpis(s.results, replay=True, elapsed=elapsed)
            charts(s.results, over_time=True)
            alert = alert_table(s.results, replay=True, key="replay_table")
            if alert is not None:
                feats = s.alert_X.loc[alert["flow_ref"]] if alert["flow_ref"] in s.alert_X.index else None
                if isinstance(feats, pd.DataFrame):
                    feats = feats.iloc[-1]
                with st.container(border=True):
                    alert_detail(det, alert, feats, budget)

        live()
    elif mode.startswith("Live"):
        folders = sorted({p.parent.name for p in DATA_DIR.glob("*/results.jsonl")} | {"live"})
        folder = st.sidebar.selectbox("Results folder", folders, index=folders.index("live"),
                                      help="The --out folder of live_capture.py (data/<folder>)")
        results_file = DATA_DIR / folder / "results.jsonl"
        st.sidebar.caption("Shows results written by `scripts/live_capture.py`, refreshed every 3 s. "
                           "The alarm budget is set when starting the capture (`--budget`).")

        @st.fragment(run_every=3.0)
        def live_view():
            if not results_file.exists():
                st.info("No live results yet. Start the capture in a terminal (needs Npcap):")
                st.code('python scripts/live_capture.py --iface "Wi-Fi"', language="powershell")
                return
            res = load_live_results(results_file)
            if res.empty:
                st.info("Capture is running but no flows have finished yet (flows end on FIN or after 120 s).")
                return
            st.caption(f"Most recent {len(res):,} flows · last update {res['time'].max():%H:%M:%S}")
            kpis(res, replay=False)
            charts(res, over_time=True)
            alert = alert_table(res, replay=False, key="live_table")
            if alert is not None:
                with st.container(border=True):
                    alert_detail(det, alert, None, budget)

        live_view()
    else:
        up = st.sidebar.file_uploader("CICFlowMeter CSV", type=["csv"])
        if up is None:
            st.info("Upload a CSV exported by CICFlowMeter (Java) or the Python `cicflowmeter` package. "
                    "Column names from either tool are recognised.")
        else:
            df = pd.read_csv(up, encoding="latin-1", low_memory=False)
            try:
                with st.spinner(f"Analysing {len(df):,} flows..."):
                    res = det.detect(df, budget=budget, explain=True, max_explain=200)
            except MissingFeaturesError as e:
                st.error(f"This file is missing {len(e.missing)} feature(s) the model needs:")
                st.code("\n".join(e.missing))
                return
            if res["data_issue"].any():
                st.warning(f"{res['data_issue'].sum():,} flows had missing or infinite values (set to 0).")
            kpis(res, replay=False)
            charts(res, over_time=False)
            alert = alert_table(res, replay=False, key="upload_table")
            if alert is not None:
                X = df.iloc[[int(alert.name)]] if isinstance(alert.name, (int, np.integer)) else None
                with st.container(border=True):
                    alert_detail(det, alert, None, budget) if X is None else _detail_from_raw(det, alert, X, budget)
            st.download_button("Download results (CSV)", res.drop(columns="reasons").to_csv(index=False),
                               file_name="ids_results.csv")
    model_card(det)


def _detail_from_raw(det: Detector, alert: pd.Series, raw_row: pd.DataFrame, budget: float):
    if not alert.get("explained", True) or not alert["reasons"]:
        alert = alert.copy()
        alert["reasons"] = det.explain(raw_row, budget=budget)[0]
        alert["explained"] = True
    alert_detail(det, alert, None, budget)


if __name__ == "__main__":
    main()
