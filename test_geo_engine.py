"""
tests/test_geo_engine.py
"""
import sys, os, pytest
import pandas as pd
from datetime import datetime, timedelta

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import geo_engine


def make_card_row(account_id, ts, lat, lon, country="ZA", amount=200.0):
    return {
        "activity_id":        f"CARD-{hash(ts)}",
        "account_id":         account_id,
        "card_number_masked": "****-1234",
        "timestamp":          ts,
        "terminal_type":      "pos",
        "merchant_name":      "Test Merchant",
        "city":               "TestCity",
        "lat":                lat,
        "lon":                lon,
        "amount":             amount,
        "country_code":       country,
        "approved":           True,
    }


class TestImpossibleSpeed:
    def test_impossible_speed_flagged(self):
        # Johannesburg to Cape Town (~1400km) in 1 hour = 1400 km/h — impossible
        base = datetime(2024, 1, 10, 10, 0)
        df = pd.DataFrame([
            make_card_row("ACC-000001", base,                        -26.2041, 28.0473),
            make_card_row("ACC-000001", base + timedelta(hours=1),   -33.9249, 18.4241),
        ])
        result = geo_engine._check_impossible_speed(df, {"impossible_speed_kmh": 300})
        row = result[result["account_id"] == "ACC-000001"]
        assert row["flag_impossible_speed"].values[0] is True

    def test_local_travel_not_flagged(self):
        # Sandton to Midrand (~20km) in 30 minutes = 40 km/h — normal
        base = datetime(2024, 1, 10, 10, 0)
        df = pd.DataFrame([
            make_card_row("ACC-000001", base,                           -26.1073, 28.0567),
            make_card_row("ACC-000001", base + timedelta(minutes=30),   -25.9989, 28.1246),
        ])
        result = geo_engine._check_impossible_speed(df, {"impossible_speed_kmh": 300})
        row = result[result["account_id"] == "ACC-000001"]
        assert not row["flag_impossible_speed"].values[0]

    def test_same_location_not_flagged(self):
        base = datetime(2024, 1, 10, 10, 0)
        df = pd.DataFrame([
            make_card_row("ACC-000001", base,                         -26.2041, 28.0473),
            make_card_row("ACC-000001", base + timedelta(minutes=5),  -26.2041, 28.0473),
        ])
        result = geo_engine._check_impossible_speed(df, {"impossible_speed_kmh": 300})
        row = result[result["account_id"] == "ACC-000001"]
        assert not row["flag_impossible_speed"].values[0]


class TestMultiCityHour:
    def test_two_distant_cities_within_hour_flagged(self):
        base = datetime(2024, 1, 10, 14, 0)
        df = pd.DataFrame([
            make_card_row("ACC-000001", base,                        -26.2041, 28.0473),  # Johannesburg
            make_card_row("ACC-000001", base + timedelta(minutes=30),-33.9249, 18.4241),  # Cape Town
        ])
        result = geo_engine._check_multi_city_hour(df, {
            "multi_city_distance_km": 150,
            "multi_city_window_minutes": 60,
        })
        row = result[result["account_id"] == "ACC-000001"]
        assert row["flag_multi_city_hour"].values[0] is True

    def test_nearby_locations_not_flagged(self):
        base = datetime(2024, 1, 10, 14, 0)
        df = pd.DataFrame([
            make_card_row("ACC-000001", base,                         -26.2041, 28.0473),
            make_card_row("ACC-000001", base + timedelta(minutes=20), -26.1073, 28.0567),
        ])
        result = geo_engine._check_multi_city_hour(df, {
            "multi_city_distance_km": 150,
            "multi_city_window_minutes": 60,
        })
        row = result[result["account_id"] == "ACC-000001"]
        assert not row["flag_multi_city_hour"].values[0]


class TestHaversine:
    def test_jhb_to_cape_town(self):
        d = geo_engine._haversine(-26.2041, 28.0473, -33.9249, 18.4241)
        assert 1300 < d < 1500

    def test_zero_distance(self):
        d = geo_engine._haversine(-26.2, 28.0, -26.2, 28.0)
        assert d == pytest.approx(0.0, abs=1e-6)
