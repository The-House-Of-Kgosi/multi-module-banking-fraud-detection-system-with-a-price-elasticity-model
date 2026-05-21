"""
tests/test_risk_score.py
"""
import sys, os, pytest
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import risk_score


def make_accounts():
    return pd.DataFrame([{
        "account_id": "ACC-000001", "account_type": "cheque",
        "holder_name": "Test User", "home_city": "Johannesburg",
        "avg_monthly_balance": 15000.0, "expected_salary": 20000.0,
        "is_business": False,
    }]).set_index("account_id")


class TestClassify:
    def test_low(self):    assert risk_score._classify(10, risk_score.DEFAULT_CONFIG["thresholds"]) == "low"
    def test_medium(self): assert risk_score._classify(60, risk_score.DEFAULT_CONFIG["thresholds"]) == "medium"
    def test_high(self):   assert risk_score._classify(75, risk_score.DEFAULT_CONFIG["thresholds"]) == "high"
    def test_critical(self): assert risk_score._classify(92, risk_score.DEFAULT_CONFIG["thresholds"]) == "critical"


class TestCompositeScore:
    def _run(self, s, v, g, n):
        struct = pd.DataFrame([{"account_id": "ACC-000001", "structuring_risk_score": s}])
        vel    = pd.DataFrame([{"account_id": "ACC-000001", "velocity_risk_score": v}])
        geo    = pd.DataFrame([{"account_id": "ACC-000001", "geo_risk_score": g}])
        net    = pd.DataFrame([{"account_id": "ACC-000001", "network_risk_score": n}])
        return risk_score.run(struct, vel, geo, net, make_accounts())

    def test_all_zero_gives_zero(self):
        result = self._run(0, 0, 0, 0)
        assert result.iloc[0]["composite_risk_score"] == pytest.approx(0.0, abs=0.1)

    def test_all_hundred_gives_hundred(self):
        result = self._run(100, 100, 100, 100)
        assert result.iloc[0]["composite_risk_score"] == pytest.approx(100.0, abs=0.1)

    def test_weights_sum_to_one(self):
        w = risk_score.DEFAULT_CONFIG["weights"]
        assert sum(w.values()) == pytest.approx(1.0, abs=1e-6)

    def test_structuring_weight(self):
        # Only structuring = 100, rest = 0 → composite ≈ 0.30 × 100 = 30
        result = self._run(100, 0, 0, 0)
        composite = result.iloc[0]["composite_risk_score"]
        assert 25 < composite < 35


class TestEvaluate:
    def test_perfect_detection(self):
        scores = pd.DataFrame([
            {"account_id": "ACC-000001", "composite_risk_score": 90},
            {"account_id": "ACC-000002", "composite_risk_score": 10},
        ])
        gt = {"ACC-000001": {"structuring"}}
        m  = risk_score.evaluate(scores, gt, threshold=50)
        assert m["precision"] == 1.0
        assert m["recall"]    == 1.0
        assert m["f1"]        == 1.0

    def test_false_negative(self):
        scores = pd.DataFrame([
            {"account_id": "ACC-000001", "composite_risk_score": 20},
        ])
        gt = {"ACC-000001": {"structuring"}}
        m  = risk_score.evaluate(scores, gt, threshold=50)
        assert m["recall"] == 0.0
        assert m["fn"] == 1

    def test_empty_ground_truth(self):
        scores = pd.DataFrame([{"account_id": "ACC-000001", "composite_risk_score": 80}])
        assert risk_score.evaluate(scores, {}) == {}
