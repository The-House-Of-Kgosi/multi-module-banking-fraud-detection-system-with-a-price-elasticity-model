"""
tests/test_structuring_engine.py
"""
import sys, os, pytest
import pandas as pd
import numpy as np
from datetime import datetime, timedelta

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import structuring_engine


def make_deposits(account_id, amounts, timestamps, branch="Branch 1", city="Johannesburg"):
    rows = []
    for i, (amt, ts) in enumerate(zip(amounts, timestamps)):
        rows.append({
            "transaction_id":  f"TXN-{i:05d}",
            "account_id":      account_id,
            "timestamp":       ts,
            "transaction_type":"cash_deposit",
            "amount":          amt,
            "direction":       "in",
            "channel":         "branch",
            "branch_name":     branch,
            "branch_city":     city,
            "branch_lat":      -26.2041,
            "branch_lon":      28.0473,
            "beneficiary_id":  "",
            "balance_after":   10000.0,
            "reference":       "CASH DEP",
        })
    return pd.DataFrame(rows)


class TestSubThresholdClustering:
    def test_three_deposits_below_threshold_flagged(self):
        base = datetime(2024, 1, 1, 9, 0)
        txns = make_deposits("ACC-000001",
            amounts=[22000, 23500, 24500],
            timestamps=[base, base + timedelta(hours=2), base + timedelta(hours=4)]
        )
        result = structuring_engine._check_sub_threshold(txns, {
            "structuring_window_hours": 24,
            "structuring_min_deposits": 3,
            "structuring_lower_bound":  15000.0,
        })
        row = result[result["account_id"] == "ACC-000001"]
        assert row["flag_sub_threshold_clustering"].values[0] is True

    def test_single_deposit_not_flagged(self):
        base = datetime(2024, 1, 1, 9, 0)
        txns = make_deposits("ACC-000001", [22000], [base])
        result = structuring_engine._check_sub_threshold(txns, {
            "structuring_window_hours": 24,
            "structuring_min_deposits": 3,
            "structuring_lower_bound":  15000.0,
        })
        row = result[result["account_id"] == "ACC-000001"]
        assert not row["flag_sub_threshold_clustering"].values[0]

    def test_deposits_above_threshold_not_counted(self):
        # Deposits above SARB threshold should not be counted
        base = datetime(2024, 1, 1, 9, 0)
        txns = make_deposits("ACC-000001",
            amounts=[25500, 26000, 27000],   # All above threshold
            timestamps=[base, base + timedelta(hours=1), base + timedelta(hours=2)]
        )
        result = structuring_engine._check_sub_threshold(txns, {
            "structuring_window_hours": 24,
            "structuring_min_deposits": 3,
            "structuring_lower_bound":  15000.0,
        })
        row = result[result["account_id"] == "ACC-000001"]
        assert not row["flag_sub_threshold_clustering"].values[0]

    def test_deposits_spread_across_days_not_flagged(self):
        # Same amounts but spread over 5 days — not structuring
        base = datetime(2024, 1, 1, 9, 0)
        txns = make_deposits("ACC-000001",
            amounts=[22000, 23000, 24000],
            timestamps=[base, base + timedelta(days=2), base + timedelta(days=4)]
        )
        result = structuring_engine._check_sub_threshold(txns, {
            "structuring_window_hours": 24,
            "structuring_min_deposits": 3,
            "structuring_lower_bound":  15000.0,
        })
        row = result[result["account_id"] == "ACC-000001"]
        assert not row["flag_sub_threshold_clustering"].values[0]


class TestRoundNumbers:
    def test_all_round_deposits_flagged(self):
        base = datetime(2024, 1, 1, 9, 0)
        txns = make_deposits("ACC-000001",
            amounts=[10000, 15000, 20000, 5000],
            timestamps=[base + timedelta(days=i) for i in range(4)]
        )
        initial = structuring_engine._check_sub_threshold(txns, {
            "structuring_window_hours": 24, "structuring_min_deposits": 3,
            "structuring_lower_bound": 5000.0,
        })
        result = structuring_engine._check_round_numbers(initial, txns,
                                                          {"round_number_threshold": 0.4})
        row = result[result["account_id"] == "ACC-000001"]
        assert row["flag_round_number"].values[0] is True

    def test_irregular_amounts_not_flagged(self):
        base = datetime(2024, 1, 1, 9, 0)
        txns = make_deposits("ACC-000001",
            amounts=[10234.56, 8761.23, 12349.99, 9875.01],
            timestamps=[base + timedelta(days=i) for i in range(4)]
        )
        initial = structuring_engine._check_sub_threshold(txns, {
            "structuring_window_hours": 24, "structuring_min_deposits": 3,
            "structuring_lower_bound": 5000.0,
        })
        result = structuring_engine._check_round_numbers(initial, txns,
                                                          {"round_number_threshold": 0.4})
        row = result[result["account_id"] == "ACC-000001"]
        assert not row["flag_round_number"].values[0]


class TestMultiBranch:
    def test_multi_branch_same_day_flagged(self):
        base = datetime(2024, 1, 15, 9, 0)
        txns = pd.DataFrame([
            {"transaction_id": "T1", "account_id": "ACC-000001",
             "timestamp": base, "transaction_type": "cash_deposit",
             "amount": 20000, "direction": "in", "channel": "branch",
             "branch_name": "Branch A", "branch_city": "Johannesburg",
             "branch_lat": -26.2, "branch_lon": 28.0,
             "beneficiary_id": "", "balance_after": 50000, "reference": "CASH"},
            {"transaction_id": "T2", "account_id": "ACC-000001",
             "timestamp": base + timedelta(hours=3), "transaction_type": "cash_deposit",
             "amount": 21000, "direction": "in", "channel": "branch",
             "branch_name": "Branch B", "branch_city": "Pretoria",
             "branch_lat": -25.7, "branch_lon": 28.2,
             "beneficiary_id": "", "balance_after": 71000, "reference": "CASH"},
        ])
        initial = pd.DataFrame([{"account_id": "ACC-000001"}])
        result = structuring_engine._check_multi_branch(initial, txns,
                                                         {"multi_branch_min": 2})
        row = result[result["account_id"] == "ACC-000001"]
        assert row["flag_multi_branch"].values[0] is True
