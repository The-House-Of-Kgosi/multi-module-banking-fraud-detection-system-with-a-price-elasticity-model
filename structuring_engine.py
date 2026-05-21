"""
src/structuring_engine.py
--------------------------
Detects deliberate transaction structuring to evade SARB reporting thresholds.

Under South Africa's Financial Intelligence Centre Act (FICA), cash
transactions at or above R24 999 must be reported. Structuring — deliberately
splitting deposits to stay below this threshold — is a criminal offence.

Checks:
  1. Sub-threshold clustering   — multiple deposits just below R24 999 in a window
  2. Round-number concentration — % of deposits ending in clean amounts
  3. Multi-branch same-day      — same-day deposits across different branches
  4. Rapid sequential deposits  — inter-deposit time below plausible travel time
  5. Deposit velocity anomaly   — Z-score on daily deposit count
"""

import math
import numpy as np
import pandas as pd
from scipy import stats


SARB_THRESHOLD = 24999.0

DEFAULT_CONFIG = {
    "structuring_window_hours":    24,
    "structuring_min_deposits":    3,        # Min deposits to flag as structuring
    "structuring_lower_bound":     15000.0,  # Min amount to be in the "hot zone"
    "round_number_threshold":      0.40,     # Flag if > 40% of deposits are round numbers
    "multi_branch_min":            2,        # Min different branches in one day
    "rapid_deposit_minutes":       90,       # Flag if consecutive deposits < 90 min apart
    "velocity_z_threshold":        2.5,
}

FLAG_WEIGHTS = {
    "flag_sub_threshold_clustering": 35,
    "flag_round_number":             20,
    "flag_multi_branch":             20,
    "flag_rapid_sequential":         15,
    "flag_deposit_velocity":         10,
}


def run(txn_df: pd.DataFrame, config: dict = None) -> pd.DataFrame:
    cfg = {**DEFAULT_CONFIG, **(config or {})}

    # Filter to cash deposits only
    deposits = txn_df[txn_df["transaction_type"] == "cash_deposit"].copy()
    if deposits.empty:
        return pd.DataFrame()

    print("  [Structuring] Running sub-threshold clustering check...")
    results = _check_sub_threshold(deposits, cfg)

    print("  [Structuring] Running round-number concentration check...")
    results = _check_round_numbers(results, deposits, cfg)

    print("  [Structuring] Running multi-branch same-day check...")
    results = _check_multi_branch(results, deposits, cfg)

    print("  [Structuring] Running rapid sequential deposit check...")
    results = _check_rapid_sequential(results, deposits, cfg)

    print("  [Structuring] Running deposit velocity anomaly check...")
    results = _check_velocity_anomaly(results, deposits, cfg)

    results = _compute_score(results)
    return results


# ---------------------------------------------------------------------------
# Detection checks
# ---------------------------------------------------------------------------

def _check_sub_threshold(deposits, cfg) -> pd.DataFrame:
    """
    Flag accounts with 3+ deposits in the SARB hot zone (R15k–R24 999)
    within a rolling 24-hour window.
    """
    lower   = cfg["structuring_lower_bound"]
    upper   = SARB_THRESHOLD
    window  = cfg["structuring_window_hours"]
    min_dep = cfg["structuring_min_deposits"]

    hot = deposits[(deposits["amount"] >= lower) & (deposits["amount"] < upper)].copy()
    hot = hot.sort_values(["account_id", "timestamp"])

    records = []
    for account_id, group in hot.groupby("account_id"):
        timestamps = group["timestamp"].values
        amounts    = group["amount"].values
        max_in_window = 0
        max_sum       = 0.0

        for i in range(len(timestamps)):
            window_end = timestamps[i] + np.timedelta64(window, "h")
            mask       = (timestamps >= timestamps[i]) & (timestamps <= window_end)
            count      = mask.sum()
            total      = amounts[mask].sum()
            if count > max_in_window:
                max_in_window = int(count)
                max_sum       = float(total)

        records.append({
            "account_id":                 account_id,
            "max_deposits_in_window":     max_in_window,
            "max_window_sum":             round(max_sum, 2),
            "flag_sub_threshold_clustering": max_in_window >= min_dep,
        })

    return pd.DataFrame(records)


def _check_round_numbers(results, deposits, cfg) -> pd.DataFrame:
    """Flag accounts where a high proportion of cash deposits end in 000 or 500."""
    threshold = cfg["round_number_threshold"]

    def is_round(amount):
        return amount % 500 == 0 or amount % 1000 == 0

    agg = deposits.groupby("account_id").apply(
        lambda g: pd.Series({
            "total_deposits":  len(g),
            "round_deposits":  g["amount"].apply(is_round).sum(),
        })
    ).reset_index()
    agg["round_number_rate"]  = agg["round_deposits"] / agg["total_deposits"]
    agg["flag_round_number"]  = agg["round_number_rate"] > threshold

    return results.merge(
        agg[["account_id", "round_number_rate", "flag_round_number"]],
        on="account_id", how="left"
    )


def _check_multi_branch(results, deposits, cfg) -> pd.DataFrame:
    """Flag accounts making deposits at multiple branches on the same calendar day."""
    min_branches = cfg["multi_branch_min"]

    deposits = deposits.copy()
    deposits["date"] = deposits["timestamp"].dt.date

    agg = deposits.groupby(["account_id", "date"])["branch_name"].nunique().reset_index()
    agg = agg.rename(columns={"branch_name": "branches_in_day"})
    max_branches = agg.groupby("account_id")["branches_in_day"].max().reset_index()
    max_branches["flag_multi_branch"] = max_branches["branches_in_day"] >= min_branches

    return results.merge(
        max_branches.rename(columns={"branches_in_day": "max_branches_per_day"}),
        on="account_id", how="left"
    )


def _check_rapid_sequential(results, deposits, cfg) -> pd.DataFrame:
    """Flag accounts with consecutive deposits less than N minutes apart."""
    rapid_min = cfg["rapid_deposit_minutes"]

    records = []
    for account_id, group in deposits.groupby("account_id"):
        group = group.sort_values("timestamp")
        ts    = group["timestamp"].values
        if len(ts) < 2:
            records.append({"account_id": account_id, "min_deposit_gap_min": None,
                            "flag_rapid_sequential": False})
            continue
        gaps = [(ts[i+1] - ts[i]).astype("timedelta64[m]").astype(float)
                for i in range(len(ts)-1)]
        min_gap = min(gaps)
        records.append({
            "account_id":          account_id,
            "min_deposit_gap_min": round(min_gap, 1),
            "flag_rapid_sequential": min_gap < rapid_min,
        })

    return results.merge(pd.DataFrame(records), on="account_id", how="left")


def _check_velocity_anomaly(results, deposits, cfg) -> pd.DataFrame:
    """Flag accounts whose daily deposit count is a Z-score outlier."""
    z_thresh = cfg["velocity_z_threshold"]

    deposits = deposits.copy()
    deposits["date"] = deposits["timestamp"].dt.date
    daily = deposits.groupby(["account_id", "date"]).size().reset_index(name="daily_count")
    avg_daily = daily.groupby("account_id")["daily_count"].mean().reset_index()
    avg_daily.columns = ["account_id", "avg_daily_deposits"]

    if len(avg_daily) < 3:
        avg_daily["flag_deposit_velocity"] = False
        return results.merge(avg_daily, on="account_id", how="left")

    z = stats.zscore(avg_daily["avg_daily_deposits"], nan_policy="omit")
    avg_daily["flag_deposit_velocity"] = np.abs(z) > z_thresh

    return results.merge(avg_daily, on="account_id", how="left")


# ---------------------------------------------------------------------------
# Composite score
# ---------------------------------------------------------------------------

def _compute_score(df) -> pd.DataFrame:
    score = pd.Series(0.0, index=df.index)
    for col, weight in FLAG_WEIGHTS.items():
        if col in df.columns:
            score += df[col].fillna(False).astype(float) * weight
    df["structuring_risk_score"] = score.round(1).clip(0, 100)
    return df.sort_values("structuring_risk_score", ascending=False).reset_index(drop=True)
