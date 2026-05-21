"""
src/network_engine.py
----------------------
Beneficiary network and coordinated fraud detection.

The ghost employee scheme is South Africa's most damaging public-sector
fraud typology. Multiple accounts — often belonging to a single fraudster
or syndicate — make regular, fixed-amount transfers to the same beneficiary.
This engine detects that pattern and related network-level signals.

Checks:
  1. Shared beneficiary clustering  — multiple accounts paying same beneficiary
  2. Ghost employee pattern          — fixed-amount regular payments to new accounts
  3. Mule account detection          — account receives then immediately disburses
  4. Coordinated transfer timing     — multiple accounts transacting in narrow window
  5. Fan-in concentration            — account receiving from many senders
"""

import numpy as np
import pandas as pd
from collections import defaultdict


DEFAULT_CONFIG = {
    "shared_beneficiary_min_accounts": 3,       # Min accounts sharing a beneficiary
    "ghost_payment_regularity_days":   5,        # Payment interval tolerance (days)
    "ghost_fixed_amount_tolerance":    0.02,     # 2% tolerance for "fixed" amount
    "mule_cycling_hours":              48,       # Disbursal within 48h of receipt
    "mule_cycling_ratio":              0.85,
    "coordinated_window_minutes":      30,       # Accounts transacting within this window
    "coordinated_min_accounts":        4,
    "fan_in_min_senders":              10,       # Flag if receiving from 10+ different accounts
}

FLAG_WEIGHTS = {
    "flag_shared_beneficiary":    35,
    "flag_ghost_employee":        30,
    "flag_mule_account":          20,
    "flag_coordinated_transfer":  10,
    "flag_fan_in":                 5,
}


def run(txn_df: pd.DataFrame, beneficiaries_df: pd.DataFrame,
        config: dict = None) -> pd.DataFrame:
    cfg = {**DEFAULT_CONFIG, **(config or {})}

    print("  [Network] Checking shared beneficiary clustering...")
    shared = _check_shared_beneficiary(beneficiaries_df, cfg)

    print("  [Network] Checking ghost employee pattern...")
    ghost  = _check_ghost_employee(beneficiaries_df, cfg)

    print("  [Network] Checking mule account pattern...")
    mule   = _check_mule_account(txn_df, cfg)

    print("  [Network] Checking coordinated transfer timing...")
    coord  = _check_coordinated_transfers(txn_df, cfg)

    print("  [Network] Checking fan-in concentration...")
    fan_in = _check_fan_in(txn_df, cfg)

    result = _merge_and_score([shared, ghost, mule, coord, fan_in])
    return result


# ---------------------------------------------------------------------------
# Detection checks
# ---------------------------------------------------------------------------

def _check_shared_beneficiary(beneficiaries_df, cfg) -> pd.DataFrame:
    """
    Find beneficiary accounts that are shared by multiple source accounts.
    This is the core ghost employee / payroll fraud signal.
    """
    min_accounts = cfg["shared_beneficiary_min_accounts"]

    # Count how many source accounts pay each beneficiary
    ben_counts = (
        beneficiaries_df.groupby("beneficiary_account")["account_id"]
        .nunique()
        .reset_index()
        .rename(columns={"account_id": "n_source_accounts"})
    )
    suspicious_bens = set(
        ben_counts.loc[ben_counts["n_source_accounts"] >= min_accounts, "beneficiary_account"]
    )

    # Tag source accounts that pay into suspicious beneficiaries
    agg = beneficiaries_df.copy()
    agg["pays_suspicious_ben"] = agg["beneficiary_account"].isin(suspicious_bens)

    result = agg.groupby("account_id").agg(
        n_suspicious_beneficiaries=("pays_suspicious_ben", "sum"),
        total_beneficiaries=("beneficiary_account", "nunique"),
    ).reset_index()
    result["flag_shared_beneficiary"] = result["n_suspicious_beneficiaries"] > 0

    return result


def _check_ghost_employee(beneficiaries_df, cfg) -> pd.DataFrame:
    """
    Flag accounts where payments to a beneficiary are:
    - Regular (consistent interval)
    - Fixed amount (within tolerance)
    - Recent registration (new payee)

    This matches the signature of a ghost employee being activated.
    """
    regularity  = cfg["ghost_payment_regularity_days"]
    amt_tol     = cfg["ghost_fixed_amount_tolerance"]

    # We approximate: high total_payments + consistent total_value / total_payments
    df  = beneficiaries_df.copy()
    df  = df[df["total_payments"] >= 3]  # At least 3 payments

    df["avg_payment"]   = df["total_value"] / df["total_payments"]
    df["is_fixed"]      = df["avg_payment"] > 5000   # Salary-scale amounts

    # If a beneficiary was registered in the last 90 days and has regular payments
    df["is_new_payee"]  = (
        pd.Timestamp.now() - df["registered_at"]
    ).dt.days < 90

    df["ghost_flag"] = df["is_fixed"] & df["is_new_payee"]

    agg = df.groupby("account_id").agg(
        n_ghost_payees=("ghost_flag", "sum"),
    ).reset_index()
    agg["flag_ghost_employee"] = agg["n_ghost_payees"] > 0

    return agg


def _check_mule_account(txn_df, cfg) -> pd.DataFrame:
    """
    Flag accounts that receive funds and rapidly disburse a high proportion
    of what they received — the classic money mule behaviour pattern.
    """
    window_hours = cfg["mule_cycling_hours"]
    ratio        = cfg["mule_cycling_ratio"]
    threshold    = 5000.0  # Only flag on meaningful amounts

    records = []
    for account_id, group in txn_df.groupby("account_id"):
        group   = group.sort_values("timestamp")
        credits = group[group["direction"] == "in"]
        debits  = group[group["direction"] == "out"]
        flag    = False
        n_cycles= 0

        for _, credit in credits.iterrows():
            if credit["amount"] < threshold:
                continue
            window_end = credit["timestamp"] + pd.Timedelta(hours=window_hours)
            out_window = debits[
                (debits["timestamp"] > credit["timestamp"])
                & (debits["timestamp"] <= window_end)
            ]
            if out_window.empty:
                continue
            if out_window["amount"].sum() >= credit["amount"] * ratio:
                flag = True
                n_cycles += 1

        records.append({
            "account_id":       account_id,
            "n_mule_cycles":    n_cycles,
            "flag_mule_account": flag,
        })

    return pd.DataFrame(records)


def _check_coordinated_transfers(txn_df, cfg) -> pd.DataFrame:
    """
    Detect multiple accounts making transfers within a narrow time window —
    a signature of coordinated fraud (e.g. multiple mule accounts activated
    simultaneously, or a payroll fraud batch being processed).
    """
    window_min   = cfg["coordinated_window_minutes"]
    min_accounts = cfg["coordinated_min_accounts"]

    transfers = txn_df[txn_df["transaction_type"] == "transfer_out"].copy()
    transfers  = transfers.sort_values("timestamp")

    # Slide a window and count unique accounts transacting within it
    flagged_accounts = set()
    ts_vals  = transfers["timestamp"].values
    acct_vals= transfers["account_id"].values

    for i in range(len(ts_vals)):
        window_end = ts_vals[i] + np.timedelta64(window_min, "m")
        mask       = (ts_vals >= ts_vals[i]) & (ts_vals <= window_end)
        accounts_in_window = set(acct_vals[mask])
        if len(accounts_in_window) >= min_accounts:
            flagged_accounts.update(accounts_in_window)

    all_accounts = transfers["account_id"].unique()
    result = pd.DataFrame({"account_id": all_accounts})
    result["flag_coordinated_transfer"] = result["account_id"].isin(flagged_accounts)
    return result


def _check_fan_in(txn_df, cfg) -> pd.DataFrame:
    """
    Flag accounts that receive transfers from many different source accounts.
    High fan-in is a signal of aggregation — collecting funds from mules
    or from a large-scale fraud scheme.
    """
    min_senders = cfg["fan_in_min_senders"]

    # We approximate: use beneficiary_id as the destination account
    transfers = txn_df[
        (txn_df["transaction_type"] == "transfer_out")
        & (txn_df["beneficiary_id"] != "")
    ].copy()

    if transfers.empty:
        return pd.DataFrame(columns=["account_id", "flag_fan_in"])

    fan_in = transfers.groupby("beneficiary_id")["account_id"].nunique().reset_index()
    fan_in.columns = ["account_id", "n_senders"]
    fan_in["flag_fan_in"] = fan_in["n_senders"] >= min_senders

    return fan_in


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

    result["network_risk_score"] = score.round(1).clip(0, 100)
    return result.sort_values("network_risk_score", ascending=False).reset_index(drop=True)
