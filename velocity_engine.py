"""
src/velocity_engine.py
-----------------------
Account behaviour and velocity anomaly detection.

Checks:
  1. Dormant account reactivation  — gap in activity then sudden high-value transactions
  2. Balance spike + rapid outflow  — large credit followed immediately by full outflow
  3. After-hours bulk transfers     — high-value transfers outside working hours
  4. New payee + large amount       — first payment to a beneficiary above threshold
  5. Intraday balance cycling       — funds cycling in and out within the same day
  6. Salary round-trip              — payroll credit immediately transferred out in full
"""

import numpy as np
import pandas as pd
from scipy import stats


DEFAULT_CONFIG = {
    "dormant_days":              60,      # Days of inactivity = dormant
    "dormant_reactivation_amt":  10000.0, # Min amount after reactivation to flag
    "spike_outflow_hours":       6,       # Hours to check for outflow after spike
    "spike_ratio":               0.85,    # Outflow ≥ 85% of spike = flag
    "after_hours_start":         20,      # 20:00
    "after_hours_end":           5,       # 05:00
    "after_hours_min_amount":    20000.0,
    "new_payee_threshold":       30000.0,
    "cycling_ratio":             0.80,    # Same-day out ≥ 80% of in = cycling
    "salary_roundtrip_hours":    6,       # Hours after salary credit
    "salary_roundtrip_ratio":    0.90,    # Outflow ≥ 90% of salary = roundtrip
}

FLAG_WEIGHTS = {
    "flag_dormant_reactivation": 25,
    "flag_balance_spike_outflow": 25,
    "flag_after_hours_bulk":      20,
    "flag_new_payee_large":       15,
    "flag_intraday_cycling":      10,
    "flag_salary_roundtrip":       5,
}


def run(txn_df: pd.DataFrame, accounts_df: pd.DataFrame,
        beneficiaries_df: pd.DataFrame, config: dict = None) -> pd.DataFrame:
    cfg = {**DEFAULT_CONFIG, **(config or {})}

    print("  [Velocity] Checking dormant account reactivation...")
    dormant = _check_dormant_reactivation(txn_df, cfg)

    print("  [Velocity] Checking balance spike + rapid outflow...")
    spike = _check_spike_outflow(txn_df, cfg)

    print("  [Velocity] Checking after-hours bulk transfers...")
    afterhours = _check_after_hours(txn_df, cfg)

    print("  [Velocity] Checking new payee + large amount...")
    new_payee = _check_new_payee(txn_df, beneficiaries_df, cfg)

    print("  [Velocity] Checking intraday balance cycling...")
    cycling = _check_intraday_cycling(txn_df, cfg)

    print("  [Velocity] Checking salary round-trip...")
    roundtrip = _check_salary_roundtrip(txn_df, accounts_df, cfg)

    result = _merge_and_score([dormant, spike, afterhours, new_payee,
                               cycling, roundtrip])
    return result


# ---------------------------------------------------------------------------
# Detection checks
# ---------------------------------------------------------------------------

def _check_dormant_reactivation(txn_df, cfg) -> pd.DataFrame:
    """Flag accounts that were inactive for N days then received high-value credits."""
    dormant_days   = cfg["dormant_days"]
    min_amt        = cfg["dormant_reactivation_amt"]

    records = []
    for account_id, group in txn_df.groupby("account_id"):
        group = group.sort_values("timestamp")
        ts    = group["timestamp"].values
        amts  = group.loc[group["direction"] == "in", "amount"].values

        if len(ts) < 2:
            records.append({"account_id": account_id, "flag_dormant_reactivation": False})
            continue

        max_gap_days = 0
        flag         = False
        for i in range(1, len(ts)):
            gap_days = (ts[i] - ts[i-1]).astype("timedelta64[D]").astype(float)
            if gap_days > dormant_days:
                # Check if the transaction after the gap is high-value
                post_gap_txn = group.iloc[i]
                if post_gap_txn["direction"] == "in" and post_gap_txn["amount"] >= min_amt:
                    flag = True
                max_gap_days = max(max_gap_days, float(gap_days))

        records.append({
            "account_id":              account_id,
            "max_inactivity_days":     round(max_gap_days, 0),
            "flag_dormant_reactivation": flag,
        })

    return pd.DataFrame(records)


def _check_spike_outflow(txn_df, cfg) -> pd.DataFrame:
    """
    Flag accounts where a large inflow is followed within N hours by
    an outflow of >= spike_ratio of the inflow amount.
    """
    window_hours = cfg["spike_outflow_hours"]
    ratio        = cfg["spike_ratio"]
    threshold    = 20000.0  # Only care about large spikes

    records = []
    for account_id, group in txn_df.groupby("account_id"):
        group    = group.sort_values("timestamp")
        credits  = group[group["direction"] == "in"]
        debits   = group[group["direction"] == "out"]
        flag     = False

        for _, credit in credits.iterrows():
            if credit["amount"] < threshold:
                continue
            window_end = credit["timestamp"] + pd.Timedelta(hours=window_hours)
            out_in_window = debits[
                (debits["timestamp"] > credit["timestamp"])
                & (debits["timestamp"] <= window_end)
            ]
            if out_in_window.empty:
                continue
            outflow_total = out_in_window["amount"].sum()
            if outflow_total >= credit["amount"] * ratio:
                flag = True
                break

        records.append({
            "account_id":              account_id,
            "flag_balance_spike_outflow": flag,
        })

    return pd.DataFrame(records)


def _check_after_hours(txn_df, cfg) -> pd.DataFrame:
    """Flag accounts with high-value transfers after hours."""
    ah_start  = cfg["after_hours_start"]
    ah_end    = cfg["after_hours_end"]
    min_amt   = cfg["after_hours_min_amount"]

    df        = txn_df.copy()
    df["hour"]= df["timestamp"].dt.hour
    df["is_after_hours"] = (df["hour"] >= ah_start) | (df["hour"] < ah_end)
    df["is_transfer"]    = df["transaction_type"] == "transfer_out"

    agg = df[df["is_after_hours"] & df["is_transfer"] & (df["amount"] >= min_amt)].groupby(
        "account_id"
    ).agg(
        n_after_hours_bulk=("transaction_id", "count"),
        total_after_hours_value=("amount", "sum"),
    ).reset_index()
    agg["flag_after_hours_bulk"] = agg["n_after_hours_bulk"] > 0

    return agg


def _check_new_payee(txn_df, beneficiaries_df, cfg) -> pd.DataFrame:
    """Flag accounts making a large first payment to a new beneficiary."""
    threshold = cfg["new_payee_threshold"]

    # Find first payments
    first_pay = beneficiaries_df.copy()
    first_pay = first_pay[first_pay["total_payments"] == 1]

    # Join with transactions to get amounts
    transfers = txn_df[txn_df["transaction_type"] == "transfer_out"].copy()

    agg = transfers[transfers["amount"] >= threshold].groupby("account_id").agg(
        n_large_new_payee_transfers=("transaction_id", "count"),
    ).reset_index()
    agg["flag_new_payee_large"] = agg["n_large_new_payee_transfers"] > 0

    return agg


def _check_intraday_cycling(txn_df, cfg) -> pd.DataFrame:
    """
    Flag accounts where same-day outflows are >= cycling_ratio of same-day inflows.
    Funds-in-funds-out on the same day is a money mule / layering signal.
    """
    ratio = cfg["cycling_ratio"]

    df       = txn_df.copy()
    df["date"]= df["timestamp"].dt.date

    daily = df.groupby(["account_id", "date"]).apply(
        lambda g: pd.Series({
            "daily_in":  g.loc[g["direction"] == "in",  "amount"].sum(),
            "daily_out": g.loc[g["direction"] == "out", "amount"].sum(),
        })
    ).reset_index()

    daily["cycling_ratio"] = np.where(
        daily["daily_in"] > 0,
        daily["daily_out"] / daily["daily_in"],
        0.0,
    )
    daily["is_cycling"] = daily["cycling_ratio"] >= ratio

    agg = daily.groupby("account_id").agg(
        n_cycling_days=("is_cycling", "sum"),
        avg_cycling_ratio=("cycling_ratio", "mean"),
    ).reset_index()
    agg["flag_intraday_cycling"] = agg["n_cycling_days"] >= 3

    return agg


def _check_salary_roundtrip(txn_df, accounts_df, cfg) -> pd.DataFrame:
    """
    Flag accounts where payroll credits are immediately transferred out in full.
    """
    window_hours = cfg["salary_roundtrip_hours"]
    ratio        = cfg["salary_roundtrip_ratio"]

    payroll = txn_df[txn_df["reference"].str.contains("PAYROLL", na=False)].copy()
    if payroll.empty:
        return pd.DataFrame(columns=["account_id", "flag_salary_roundtrip"])

    records = []
    for account_id, group in txn_df.groupby("account_id"):
        payroll_credits = payroll[payroll["account_id"] == account_id]
        flag = False

        for _, credit in payroll_credits.iterrows():
            window_end = credit["timestamp"] + pd.Timedelta(hours=window_hours)
            outflows = group[
                (group["direction"] == "out")
                & (group["timestamp"] > credit["timestamp"])
                & (group["timestamp"] <= window_end)
            ]
            if outflows.empty:
                continue
            if outflows["amount"].sum() >= credit["amount"] * ratio:
                flag = True
                break

        records.append({"account_id": account_id, "flag_salary_roundtrip": flag})

    return pd.DataFrame(records)


# ---------------------------------------------------------------------------
# Merge and score
# ---------------------------------------------------------------------------

def _merge_and_score(flag_dfs) -> pd.DataFrame:
    result = None
    for df in flag_dfs:
        if df is None or df.empty or "account_id" not in df.columns:
            continue
        result = df if result is None else result.merge(df, on="account_id", how="outer")

    if result is None or result.empty:
        return pd.DataFrame()

    result = result.fillna(0)
    score  = pd.Series(0.0, index=result.index)
    for col, weight in FLAG_WEIGHTS.items():
        if col in result.columns:
            score += result[col].astype(float) * weight

    result["velocity_risk_score"] = score.round(1).clip(0, 100)
    return result.sort_values("velocity_risk_score", ascending=False).reset_index(drop=True)
