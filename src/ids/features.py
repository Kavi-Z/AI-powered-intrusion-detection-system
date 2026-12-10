"""Accept flow features under the names real tools use.

The models were trained on this dataset's column names. Live traffic comes
from a flow extractor, which spells the same features differently:

  * CICFlowMeter (Java), also used by the original CIC-IDS2017 CSVs:
        "Total Length of Fwd Packets", "Init_Win_bytes_forward", ...
  * cicflowmeter (Python package, `pip install cicflowmeter`):
        "totlen_fwd_pkts", "init_fwd_win_byts", ...

`to_model_columns()` renames whatever it recognises, keeps identifying
columns (IPs, ports, timestamp) as metadata, and reports what's missing.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

# Original CIC-IDS2017 CSV / CICFlowMeter-Java names that differ from ours
_JAVA = {
    "Total Length of Fwd Packets": "Fwd Packets Length Total",
    "Total Length of Bwd Packets": "Bwd Packets Length Total",
    "Min Packet Length": "Packet Length Min",
    "Max Packet Length": "Packet Length Max",
    "Average Packet Size": "Avg Packet Size",
    "Init_Win_bytes_forward": "Init Fwd Win Bytes",
    "Init_Win_bytes_backward": "Init Bwd Win Bytes",
    "act_data_pkt_fwd": "Fwd Act Data Packets",
    "min_seg_size_forward": "Fwd Seg Size Min",
    "Total Fwd Packet": "Total Fwd Packets",
    "Total Bwd packets": "Total Backward Packets",
    "Total Length of Fwd Packet": "Fwd Packets Length Total",
    "Total Length of Bwd Packet": "Bwd Packets Length Total",
    "FWD Init Win Bytes": "Init Fwd Win Bytes",
    "Bwd Init Win Bytes": "Init Bwd Win Bytes",
    "Fwd Segment Size Avg": "Avg Fwd Segment Size",
    "Bwd Segment Size Avg": "Avg Bwd Segment Size",
    "Packet Length Average": "Avg Packet Size",
    "Fwd Bytes/Bulk Avg": "Fwd Avg Bytes/Bulk",
    "Fwd Packet/Bulk Avg": "Fwd Avg Packets/Bulk",
    "Fwd Bulk Rate Avg": "Fwd Avg Bulk Rate",
    "Bwd Bytes/Bulk Avg": "Bwd Avg Bytes/Bulk",
    "Bwd Packet/Bulk Avg": "Bwd Avg Packets/Bulk",
    "Bwd Bulk Rate Avg": "Bwd Avg Bulk Rate",
}

# Python `cicflowmeter` package (snake_case)
_PY = {
    "protocol": "Protocol", "flow_duration": "Flow Duration",
    "tot_fwd_pkts": "Total Fwd Packets", "tot_bwd_pkts": "Total Backward Packets",
    "totlen_fwd_pkts": "Fwd Packets Length Total", "totlen_bwd_pkts": "Bwd Packets Length Total",
    "fwd_pkt_len_max": "Fwd Packet Length Max", "fwd_pkt_len_min": "Fwd Packet Length Min",
    "fwd_pkt_len_mean": "Fwd Packet Length Mean", "fwd_pkt_len_std": "Fwd Packet Length Std",
    "bwd_pkt_len_max": "Bwd Packet Length Max", "bwd_pkt_len_min": "Bwd Packet Length Min",
    "bwd_pkt_len_mean": "Bwd Packet Length Mean", "bwd_pkt_len_std": "Bwd Packet Length Std",
    "flow_byts_s": "Flow Bytes/s", "flow_pkts_s": "Flow Packets/s",
    "flow_iat_mean": "Flow IAT Mean", "flow_iat_std": "Flow IAT Std",
    "flow_iat_max": "Flow IAT Max", "flow_iat_min": "Flow IAT Min",
    "fwd_iat_tot": "Fwd IAT Total", "fwd_iat_mean": "Fwd IAT Mean", "fwd_iat_std": "Fwd IAT Std",
    "fwd_iat_max": "Fwd IAT Max", "fwd_iat_min": "Fwd IAT Min",
    "bwd_iat_tot": "Bwd IAT Total", "bwd_iat_mean": "Bwd IAT Mean", "bwd_iat_std": "Bwd IAT Std",
    "bwd_iat_max": "Bwd IAT Max", "bwd_iat_min": "Bwd IAT Min",
    "fwd_psh_flags": "Fwd PSH Flags", "bwd_psh_flags": "Bwd PSH Flags",
    "fwd_urg_flags": "Fwd URG Flags", "bwd_urg_flags": "Bwd URG Flags",
    "fwd_header_len": "Fwd Header Length", "bwd_header_len": "Bwd Header Length",
    "fwd_pkts_s": "Fwd Packets/s", "bwd_pkts_s": "Bwd Packets/s",
    "pkt_len_min": "Packet Length Min", "pkt_len_max": "Packet Length Max",
    "pkt_len_mean": "Packet Length Mean", "pkt_len_std": "Packet Length Std",
    "pkt_len_var": "Packet Length Variance",
    "fin_flag_cnt": "FIN Flag Count", "syn_flag_cnt": "SYN Flag Count", "rst_flag_cnt": "RST Flag Count",
    "psh_flag_cnt": "PSH Flag Count", "ack_flag_cnt": "ACK Flag Count", "urg_flag_cnt": "URG Flag Count",
    "cwe_flag_count": "CWE Flag Count", "ece_flag_cnt": "ECE Flag Count",
    "down_up_ratio": "Down/Up Ratio", "pkt_size_avg": "Avg Packet Size",
    "fwd_seg_size_avg": "Avg Fwd Segment Size", "bwd_seg_size_avg": "Avg Bwd Segment Size",
    "fwd_byts_b_avg": "Fwd Avg Bytes/Bulk", "fwd_pkts_b_avg": "Fwd Avg Packets/Bulk",
    "fwd_blk_rate_avg": "Fwd Avg Bulk Rate", "bwd_byts_b_avg": "Bwd Avg Bytes/Bulk",
    "bwd_pkts_b_avg": "Bwd Avg Packets/Bulk", "bwd_blk_rate_avg": "Bwd Avg Bulk Rate",
    "subflow_fwd_pkts": "Subflow Fwd Packets", "subflow_fwd_byts": "Subflow Fwd Bytes",
    "subflow_bwd_pkts": "Subflow Bwd Packets", "subflow_bwd_byts": "Subflow Bwd Bytes",
    "init_fwd_win_byts": "Init Fwd Win Bytes", "init_bwd_win_byts": "Init Bwd Win Bytes",
    "fwd_act_data_pkts": "Fwd Act Data Packets", "fwd_seg_size_min": "Fwd Seg Size Min",
    "active_mean": "Active Mean", "active_std": "Active Std", "active_max": "Active Max",
    "active_min": "Active Min", "idle_mean": "Idle Mean", "idle_std": "Idle Std",
    "idle_max": "Idle Max", "idle_min": "Idle Min",
}

# Identifying columns kept alongside each result (never used by the models)
_META = {
    "src_ip": "src_ip", "source ip": "src_ip", "src ip": "src_ip",
    "dst_ip": "dst_ip", "destination ip": "dst_ip", "dst ip": "dst_ip",
    "src_port": "src_port", "source port": "src_port", "src port": "src_port",
    "dst_port": "dst_port", "destination port": "dst_port", "dst port": "dst_port",
    "timestamp": "timestamp", "flow id": "flow_id", "flow_id": "flow_id",
}
META_COLUMNS = ["flow_id", "timestamp", "src_ip", "src_port", "dst_ip", "dst_port"]


def _key(name: str) -> str:
    return re.sub(r"\s+", " ", str(name)).strip().lower()


def _build_lookup(model_features: list[str]) -> dict[str, str]:
    lookup = {_key(f): f for f in model_features}
    for table in (_JAVA, _PY):
        for alias, target in table.items():
            lookup.setdefault(_key(alias), target)
    return lookup


class MissingFeaturesError(ValueError):
    def __init__(self, missing: list[str]):
        self.missing = missing
        super().__init__(f"{len(missing)} required feature(s) missing: {missing[:10]}"
                         + (" ..." if len(missing) > 10 else ""))


def to_model_columns(df: pd.DataFrame, model_features: list[str]) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    """Return (features in model order, metadata, data_issue flag per row).

    Cleaning matches training: non-numeric -> NaN, inf/NaN -> 0, negatives -> 0.
    Rows that needed the inf/NaN fix are flagged so a dashboard can show it.
    """
    lookup = _build_lookup(model_features)
    rename, meta = {}, {}
    for col in df.columns:
        k = _key(col)
        if k in _META:
            meta[col] = _META[k]
        elif k in lookup and lookup[k] in model_features and lookup[k] not in rename.values():
            rename[col] = lookup[k]

    missing = [f for f in model_features if f not in rename.values()]
    if missing:
        raise MissingFeaturesError(missing)

    X = df[list(rename)].rename(columns=rename)[model_features]
    X = X.apply(pd.to_numeric, errors="coerce").astype(np.float64)
    bad = ~np.isfinite(X.to_numpy()).all(axis=1)
    X = X.replace([np.inf, -np.inf], np.nan).fillna(0).clip(lower=0).astype(np.float32)

    M = df[list(meta)].rename(columns=meta) if meta else pd.DataFrame(index=df.index)
    M = M.loc[:, ~M.columns.duplicated()]
    return X, M, pd.Series(bad, index=df.index, name="data_issue")
