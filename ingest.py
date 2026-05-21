"""
src/ingest.py
-------------
Data loading and validation for The Hollow Ledger.
"""

import os
import sys
import pandas as pd


def load_accounts(path="data/raw/accounts.csv") -> pd.DataFrame:
    _check(path)
    df = pd.read_csv(path, dtype=str)
    df["home_lat"]            = pd.to_numeric(df["home_lat"],            errors="coerce")
    df["home_lon"]            = pd.to_numeric(df["home_lon"],            errors="coerce")
    df["avg_monthly_balance"] = pd.to_numeric(df["avg_monthly_balance"], errors="coerce")
    df["expected_salary"]     = pd.to_numeric(df["expected_salary"],     errors="coerce")
    df["opened_date"]         = pd.to_datetime(df["opened_date"],        errors="coerce")
    df["is_business"]         = df["is_business"].map(
        {"True": True, "False": False}
    ).fillna(False)
    df = df.dropna(subset=["account_id"])
    return df.set_index("account_id")


def load_transactions(path="data/raw/transactions.csv") -> pd.DataFrame:
    _check(path)
    df = pd.read_csv(path, dtype=str)
    df["timestamp"]    = pd.to_datetime(df["timestamp"],    errors="coerce")
    df["amount"]       = pd.to_numeric(df["amount"],        errors="coerce")
    df["branch_lat"]   = pd.to_numeric(df["branch_lat"],    errors="coerce")
    df["branch_lon"]   = pd.to_numeric(df["branch_lon"],    errors="coerce")
    df["balance_after"]= pd.to_numeric(df["balance_after"], errors="coerce")
    df = df.dropna(subset=["transaction_id", "account_id", "timestamp", "amount"])
    return df.sort_values(["account_id", "timestamp"]).reset_index(drop=True)


def load_card_activity(path="data/raw/card_activity.csv") -> pd.DataFrame:
    _check(path)
    df = pd.read_csv(path, dtype=str)
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    df["amount"]    = pd.to_numeric(df["amount"],     errors="coerce")
    df["lat"]       = pd.to_numeric(df["lat"],        errors="coerce")
    df["lon"]       = pd.to_numeric(df["lon"],        errors="coerce")
    df["approved"]  = df["approved"].map({"True": True, "False": False}).fillna(True)
    df = df.dropna(subset=["activity_id", "account_id", "timestamp"])
    return df.sort_values(["account_id", "timestamp"]).reset_index(drop=True)


def load_beneficiaries(path="data/raw/beneficiaries.csv") -> pd.DataFrame:
    _check(path)
    df = pd.read_csv(path, dtype=str)
    df["registered_at"]   = pd.to_datetime(df["registered_at"],   errors="coerce")
    df["first_payment_at"]= pd.to_datetime(df["first_payment_at"],errors="coerce")
    df["total_payments"]  = pd.to_numeric(df["total_payments"],   errors="coerce")
    df["total_value"]     = pd.to_numeric(df["total_value"],      errors="coerce")
    df = df.dropna(subset=["registration_id", "account_id"])
    return df


def load_ground_truth(path="data/raw/fraud_ground_truth.csv") -> dict:
    if not os.path.exists(path):
        return {}
    df = pd.read_csv(path)
    return {
        row["account_id"]: set(row["fraud_types"].split("|"))
        for _, row in df.iterrows()
    }


def load_all(raw_dir="data/raw") -> dict:
    return {
        "accounts":      load_accounts(      os.path.join(raw_dir, "accounts.csv")),
        "transactions":  load_transactions(  os.path.join(raw_dir, "transactions.csv")),
        "card_activity": load_card_activity( os.path.join(raw_dir, "card_activity.csv")),
        "beneficiaries": load_beneficiaries( os.path.join(raw_dir, "beneficiaries.csv")),
    }


def _check(path):
    if not os.path.exists(path):
        print(f"[ERROR] File not found: {path}")
        print("        Run simulate_data.py first.")
        sys.exit(1)
