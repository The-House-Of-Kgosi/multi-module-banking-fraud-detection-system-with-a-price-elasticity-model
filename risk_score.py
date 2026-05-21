"""
src/risk_score.py
-----------------
Composite account-level fraud risk scoring for The Hollow Ledger.

Merges all four module outputs into a single risk score per account.
Produces a ranked alert queue for investigation prioritisation.
"""

import pandas as pd
import numpy as np


DEFAULT_CONFIG = {
    "weights": {
        "structuring": 0.30,
        "velocity":    0.25,
        "geo":         0.20,
        "network":     0.25,
    },
    "thresholds": {
        "low":      25,
        "medium":   50,
        "high":     72,
        "critical": 88,
    },
}


def run(structuring_df, velocity_df, geo_df, network_df,
        accounts_df, config: dict = None) -> pd.DataFrame:
    cfg = {**DEFAULT_CONFIG, **(config or {})}
    w   = cfg["weights"]

    # Merge module scores
    merged = _safe_merge(structuring_df, "account_id", "structuring_risk_score")
    for df, col in [
        (velocity_df, "velocity_risk_score"),
        (geo_df,      "geo_risk_score"),
        (network_df,  "network_risk_score"),
    ]:
        if df is not None and not df.empty and col in df.columns:
            merged = merged.merge(df[["account_id", col]], on="account_id", how="outer")

    for col in ["structuring_risk_score", "velocity_risk_score",
                "geo_risk_score", "network_risk_score"]:
        if col not in merged.columns:
            merged[col] = 0.0
        merged[col] = merged[col].fillna(0.0)

    merged["composite_risk_score"] = (
        merged["structuring_risk_score"] * w["structuring"]
        + merged["velocity_risk_score"]  * w["velocity"]
        + merged["geo_risk_score"]        * w["geo"]
        + merged["network_risk_score"]    * w["network"]
    ).round(1).clip(0, 100)

    merged["risk_tier"]       = merged["composite_risk_score"].apply(
        lambda s: _classify(s, cfg["thresholds"])
    )
    merged["fleet_percentile"]= merged["composite_risk_score"].rank(pct=True).mul(100).round(1)

    # Attach account metadata
    meta = ["account_type", "holder_name", "home_city", "avg_monthly_balance",
            "expected_salary", "is_business"]
    meta = [c for c in meta if c in accounts_df.columns]
    merged = merged.merge(
        accounts_df[meta].reset_index(), on="account_id", how="left"
    )

    merged = merged.sort_values("composite_risk_score", ascending=False).reset_index(drop=True)
    merged.insert(0, "rank", range(1, len(merged) + 1))
    return merged


def evaluate(risk_df: pd.DataFrame, ground_truth: dict,
             threshold: float = 30.0) -> dict:
    if not ground_truth:
        return {}
    all_accounts  = set(risk_df["account_id"])
    true_fraud    = set(ground_truth.keys()) & all_accounts
    flagged       = set(risk_df.loc[risk_df["composite_risk_score"] >= threshold, "account_id"])

    tp = len(flagged & true_fraud)
    fp = len(flagged - true_fraud)
    fn = len(true_fraud - flagged)
    tn = len(all_accounts - flagged - true_fraud)
    p  = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    r  = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * p * r / (p + r) if (p + r) > 0 else 0.0

    return {
        "true_positives":  tp, "false_positives": fp,
        "false_negatives": fn, "true_negatives":  tn,
        "precision":       round(p,  3),
        "recall":          round(r,  3),
        "f1":              round(f1, 3),
        "flagged":         len(flagged),
        "fraud_accounts":  len(true_fraud),
        "threshold":       threshold,
    }


def portfolio_summary(risk_df: pd.DataFrame) -> dict:
    tiers = risk_df["risk_tier"].value_counts().to_dict()
    return {
        "total_accounts":      len(risk_df),
        "critical":            tiers.get("critical", 0),
        "high":                tiers.get("high",     0),
        "medium":              tiers.get("medium",   0),
        "low":                 tiers.get("low",      0),
        "avg_composite_score": round(risk_df["composite_risk_score"].mean(), 1),
        "top_account":         risk_df.iloc[0]["account_id"] if len(risk_df) else None,
    }


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _classify(score, thresholds):
    if score >= thresholds["critical"]:  return "critical"
    if score >= thresholds["high"]:      return "high"
    if score >= thresholds["medium"]:    return "medium"
    return "low"


def _safe_merge(df, id_col, score_col):
    if df is None or df.empty:
        return pd.DataFrame(columns=[id_col, score_col])
    cols = [id_col] + ([score_col] if score_col in df.columns else [])
    return df[cols].copy()
