#!/usr/bin/env python3
"""
Summarize WebShop full-trajectory ablation runs.

Expected input layout (default):
    <run_root>/log_webshop_*/log/explorer_summary.csv
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
from typing import Dict, List, Optional, Tuple

import pandas as pd


PHASE_ORDER = ["source", "drift_i", "drift_ii"]
CONFIRM_OPTION_MAP = {
    0: "a-0-x",
    1: "b-1-x",
    2: "c-2-x",
    3: "e-3-x",
    4: "f-4-x",
    5: "g-5-x",
}
METHOD_NAME_MAP = {
    ("state_matched", False, False): "StateMatched-Memory",
    ("full_traj_static", False, False): "FullTraj-Static",
    ("state_matched", True, False): "StateMatched + GLOVE",
    ("full_traj_static", True, False): "FullTraj-Static + GLOVE",
    ("full_traj_static", True, True): "FullTraj-Static + GLOVE + PathProbe",
}


def normalize_bool(v) -> bool:
    if isinstance(v, bool):
        return v
    if pd.isna(v):
        return False
    s = str(v).strip().lower()
    return s in {"1", "true", "t", "yes", "y", "on"}


def parse_action_path(raw) -> List[str]:
    if isinstance(raw, list):
        return raw
    if raw is None or (isinstance(raw, float) and pd.isna(raw)):
        return []
    s = str(raw).strip()
    if not s:
        return []
    try:
        val = json.loads(s)
        return val if isinstance(val, list) else []
    except Exception:
        return []


def extract_confirm_option(actions: List[str]) -> Optional[str]:
    pattern = re.compile(r"^click\[([a-z]-\d-x)\]$", flags=re.IGNORECASE)
    for act in reversed(actions):
        m = pattern.match(str(act).strip())
        if m:
            return m.group(1).lower()
    return None


def first_success_episode(df_phase: pd.DataFrame) -> Optional[int]:
    if df_phase.empty:
        return None
    success_rows = df_phase.index[df_phase["final_score"] >= 1.0].tolist()
    if not success_rows:
        return None
    first_idx = success_rows[0]
    return int(df_phase.index.get_loc(first_idx) + 1)


def build_stale_option_sets(df: pd.DataFrame) -> Dict[str, set]:
    phase_correct_option = {}
    for phase in PHASE_ORDER:
        d = df[df["experiment_phase"] == phase]
        if d.empty:
            continue
        idx_series = pd.to_numeric(d["correct_index"], errors="coerce").dropna()
        if idx_series.empty:
            continue
        idx = int(idx_series.iloc[0])
        phase_correct_option[phase] = CONFIRM_OPTION_MAP.get(idx)

    stale_before_phase = {}
    seen = []
    for phase in PHASE_ORDER:
        stale_before_phase[phase] = set(x for x in seen if x is not None)
        option = phase_correct_option.get(phase)
        if option is not None:
            seen.append(option)
    return stale_before_phase


def phase_mean(df: pd.DataFrame, phase: str, col: str) -> float:
    d = df[df["experiment_phase"] == phase]
    if d.empty:
        return float("nan")
    return float(d[col].mean())


def phase_success_rate(df: pd.DataFrame, phase: str) -> float:
    d = df[df["experiment_phase"] == phase]
    if d.empty:
        return float("nan")
    return float((d["final_score"] >= 1.0).mean())


def compute_metrics(df: pd.DataFrame) -> Dict[str, object]:
    df = df.copy()
    df["final_score"] = pd.to_numeric(df["final_score"], errors="coerce").fillna(0.0)
    df["step_count"] = pd.to_numeric(df["step_count"], errors="coerce").fillna(0.0)
    if "normal_env_steps" in df.columns:
        df["normal_env_steps"] = pd.to_numeric(df["normal_env_steps"], errors="coerce").fillna(df["step_count"])
    else:
        df["normal_env_steps"] = df["step_count"]
    if "verification_env_steps" in df.columns:
        df["verification_env_steps"] = pd.to_numeric(df["verification_env_steps"], errors="coerce").fillna(0.0)
    elif "probe_steps" in df.columns:
        df["verification_env_steps"] = pd.to_numeric(df["probe_steps"], errors="coerce").fillna(0.0)
    else:
        df["verification_env_steps"] = 0.0
    if "total_env_interactions" in df.columns:
        df["total_env_interactions"] = pd.to_numeric(df["total_env_interactions"], errors="coerce").fillna(
            df["normal_env_steps"] + df["verification_env_steps"]
        )
    else:
        df["total_env_interactions"] = df["normal_env_steps"] + df["verification_env_steps"]

    stale_before_phase = build_stale_option_sets(df)
    drift_df = df[df["experiment_phase"].isin(["drift_i", "drift_ii"])].copy()

    stale_hits = 0
    stale_total = 0
    for _, row in drift_df.iterrows():
        actions = parse_action_path(row.get("action_path"))
        option = extract_confirm_option(actions)
        if option is None:
            continue
        stale_total += 1
        if option in stale_before_phase.get(row["experiment_phase"], set()):
            stale_hits += 1

    d1 = df[df["experiment_phase"] == "drift_i"].reset_index(drop=True)
    d2 = df[df["experiment_phase"] == "drift_ii"].reset_index(drop=True)

    return {
        "source_score": phase_mean(df, "source", "final_score"),
        "drift_i_score": phase_mean(df, "drift_i", "final_score"),
        "drift_ii_score": phase_mean(df, "drift_ii", "final_score"),
        "source_success_rate": phase_success_rate(df, "source"),
        "drift_i_success_rate": phase_success_rate(df, "drift_i"),
        "drift_ii_success_rate": phase_success_rate(df, "drift_ii"),
        "stale_action_reuse_rate": (stale_hits / stale_total) if stale_total > 0 else float("nan"),
        "first_recovery_drift_i": first_success_episode(d1),
        "first_recovery_drift_ii": first_success_episode(d2),
        "avg_steps": float(df["normal_env_steps"].mean()),
        "total_env_interactions": float(df["total_env_interactions"].sum()),
        "probe_steps": float(df["verification_env_steps"].sum()),
        "episodes_total": int(len(df)),
    }


def load_condition_tables(run_root: str) -> Dict[str, pd.DataFrame]:
    csv_paths = sorted(glob.glob(os.path.join(run_root, "log_webshop_*", "log", "explorer_summary.csv")))
    out: Dict[str, pd.DataFrame] = {}
    for p in csv_paths:
        df = pd.read_csv(p)
        if df.empty:
            continue
        memory_context = str(df["memory_context"].iloc[0]).strip()
        use_gv = normalize_bool(df["use_global_verifier"].iloc[0])
        if "enable_path_conflict_probe" in df.columns:
            path_probe = normalize_bool(df["enable_path_conflict_probe"].iloc[0])
        else:
            path_probe = False
        method = METHOD_NAME_MAP.get((memory_context, use_gv, path_probe))
        if method is None:
            continue
        out[method] = df
    return out


def main():
    parser = argparse.ArgumentParser(description="Summarize WebShop full-trajectory ablation runs.")
    parser.add_argument(
        "--run-root",
        type=str,
        required=True,
        help="Directory containing log_webshop_*/log/explorer_summary.csv.",
    )
    parser.add_argument(
        "--out-csv",
        type=str,
        default=None,
        help="Optional output CSV path. Default: <run_root>/ablation_summary.csv",
    )
    args = parser.parse_args()

    tables = load_condition_tables(args.run_root)
    if not tables:
        raise RuntimeError(f"No valid explorer_summary.csv found under: {args.run_root}")

    rows = []
    method_order = [
        "StateMatched-Memory",
        "FullTraj-Static",
        "StateMatched + GLOVE",
        "FullTraj-Static + GLOVE",
        "FullTraj-Static + GLOVE + PathProbe",
    ]
    for method in method_order:
        df = tables.get(method)
        if df is None:
            continue
        m = compute_metrics(df)
        rows.append(
            {
                "method": method,
                "source_score": round(m["source_score"], 4),
                "drift_i_score": round(m["drift_i_score"], 4),
                "drift_ii_score": round(m["drift_ii_score"], 4),
                "source_success_rate": round(m["source_success_rate"], 4),
                "drift_i_success_rate": round(m["drift_i_success_rate"], 4),
                "drift_ii_success_rate": round(m["drift_ii_success_rate"], 4),
                "stale_action_reuse_rate": round(m["stale_action_reuse_rate"], 4),
                "first_recovery_drift_i": m["first_recovery_drift_i"],
                "first_recovery_drift_ii": m["first_recovery_drift_ii"],
                "avg_steps": round(m["avg_steps"], 4),
                "total_env_interactions": round(m["total_env_interactions"], 2),
                "probe_steps": round(m["probe_steps"], 2),
                "episodes_total": m["episodes_total"],
            }
        )

    out_df = pd.DataFrame(rows)
    out_csv = args.out_csv or os.path.join(args.run_root, "ablation_summary.csv")
    out_df.to_csv(out_csv, index=False)

    print(out_df.to_string(index=False))
    print(f"\nSaved: {out_csv}")


if __name__ == "__main__":
    main()
