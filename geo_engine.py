"""
src/geo_engine.py
-----------------
Geographic impossibility detection for card-present fraud.

When a card is used in two locations that are physically too far apart
to have been reached in the elapsed time, one of the two transactions
is fraudulent — either the card was cloned, or the account was compromised.

Checks:
  1. Impossible travel speed     — Haversine distance / time > max plausible speed
  2. Multi-city same-hour        — card used in cities > 200km apart within 60 minutes
  3. Home branch distance        — transactions far from account's home branch cluster
  4. Foreign + domestic conflict — card used abroad and domestically in same window
"""

import math
import numpy as np
import pandas as pd


DEFAULT_CONFIG = {
    "max_travel_speed_kmh":      900,    # Speed of air travel — impossible to exceed
    "impossible_speed_kmh":      300,    # Flag above this (no road travel achieves this)
    "multi_city_distance_km":    150,    # Two cities this far apart = flag within 1 hour
    "multi_city_window_minutes": 60,
    "home_branch_distance_km":   100,    # Flag transactions N km from home branch
    "home_distance_min_count":   5,      # Min flagged transactions to score account
}

FLAG_WEIGHTS = {
    "flag_impossible_speed":    40,
    "flag_multi_city_hour":     35,
    "flag_far_from_home":       15,
    "flag_foreign_domestic":    10,
}


def run(card_df: pd.DataFrame, accounts_df: pd.DataFrame,
        config: dict = None) -> pd.DataFrame:
    cfg = {**DEFAULT_CONFIG, **(config or {})}

    print("  [Geo] Checking impossible travel speed...")
    speed_flags = _check_impossible_speed(card_df, cfg)

    print("  [Geo] Checking multi-city same-hour activity...")
    city_flags  = _check_multi_city_hour(card_df, cfg)

    print("  [Geo] Checking distance from home branch...")
    home_flags  = _check_home_distance(card_df, accounts_df, cfg)

    print("  [Geo] Checking foreign + domestic conflict...")
    foreign_flags = _check_foreign_domestic(card_df, cfg)

    result = _merge_and_score([speed_flags, city_flags, home_flags, foreign_flags])
    return result


# ---------------------------------------------------------------------------
# Detection checks
# ---------------------------------------------------------------------------

def _check_impossible_speed(card_df, cfg) -> pd.DataFrame:
    """
    For each consecutive pair of card transactions per account, compute
    required travel speed. Flag if above the impossible threshold.
    """
    threshold = cfg["impossible_speed_kmh"]

    records = []
    for account_id, group in card_df.groupby("account_id"):
        group = group.sort_values("timestamp").reset_index(drop=True)
        if len(group) < 2:
            records.append({"account_id": account_id, "flag_impossible_speed": False,
                            "max_implied_speed_kmh": 0.0})
            continue

        max_speed = 0.0
        for i in range(len(group) - 1):
            row1 = group.iloc[i]
            row2 = group.iloc[i + 1]

            dist_km   = _haversine(row1["lat"], row1["lon"], row2["lat"], row2["lon"])
            time_hours= (row2["timestamp"] - row1["timestamp"]).total_seconds() / 3600

            if time_hours <= 0 or dist_km < 1:
                continue

            speed = dist_km / time_hours
            max_speed = max(max_speed, speed)

        records.append({
            "account_id":             account_id,
            "max_implied_speed_kmh":  round(max_speed, 1),
            "flag_impossible_speed":  max_speed > threshold,
        })

    return pd.DataFrame(records)


def _check_multi_city_hour(card_df, cfg) -> pd.DataFrame:
    """Flag accounts where the same card is used in two distant cities within 1 hour."""
    distance_km = cfg["multi_city_distance_km"]
    window_min  = cfg["multi_city_window_minutes"]

    records = []
    for account_id, group in card_df.groupby("account_id"):
        group = group.sort_values("timestamp").reset_index(drop=True)
        flag  = False
        n_conflicts = 0

        for i in range(len(group) - 1):
            row1 = group.iloc[i]
            for j in range(i + 1, len(group)):
                row2 = group.iloc[j]
                time_diff = (row2["timestamp"] - row1["timestamp"]).total_seconds() / 60
                if time_diff > window_min:
                    break
                dist = _haversine(row1["lat"], row1["lon"], row2["lat"], row2["lon"])
                if dist >= distance_km:
                    flag = True
                    n_conflicts += 1

        records.append({
            "account_id":         account_id,
            "n_city_conflicts":   n_conflicts,
            "flag_multi_city_hour": flag,
        })

    return pd.DataFrame(records)


def _check_home_distance(card_df, accounts_df, cfg) -> pd.DataFrame:
    """Flag accounts with many card transactions far from their home branch."""
    distance_km = cfg["home_branch_distance_km"]
    min_count   = cfg["home_distance_min_count"]

    df = card_df.merge(
        accounts_df[["home_lat", "home_lon"]].reset_index(),
        on="account_id", how="left"
    )
    df["dist_from_home"] = df.apply(
        lambda r: _haversine(r["lat"], r["lon"], r["home_lat"], r["home_lon"])
        if pd.notna(r["home_lat"]) else 0,
        axis=1,
    )
    df["far_from_home"] = df["dist_from_home"] > distance_km

    agg = df.groupby("account_id").agg(
        n_far_transactions=("far_from_home", "sum"),
        avg_distance_km=("dist_from_home", "mean"),
    ).reset_index()
    agg["flag_far_from_home"] = agg["n_far_transactions"] >= min_count

    return agg


def _check_foreign_domestic(card_df, cfg) -> pd.DataFrame:
    """Flag accounts with both foreign and domestic card activity in the same day."""
    df       = card_df.copy()
    df["date"]= df["timestamp"].dt.date
    df["is_foreign"] = df["country_code"] != "ZA"

    daily = df.groupby(["account_id", "date"]).agg(
        has_foreign=("is_foreign", "any"),
        has_domestic=("is_foreign", lambda x: (~x).any()),
    ).reset_index()
    daily["conflict"] = daily["has_foreign"] & daily["has_domestic"]

    agg = daily.groupby("account_id").agg(
        n_foreign_domestic_conflicts=("conflict", "sum"),
    ).reset_index()
    agg["flag_foreign_domestic"] = agg["n_foreign_domestic_conflicts"] > 0

    return agg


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

    result["geo_risk_score"] = score.round(1).clip(0, 100)
    return result.sort_values("geo_risk_score", ascending=False).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Utility
# ---------------------------------------------------------------------------

def _haversine(lat1, lon1, lat2, lon2) -> float:
    R = 6371.0
    dlat = math.radians(lat2 - lat1)
    dlon = math.radians(lon2 - lon1)
    a = (math.sin(dlat / 2) ** 2
         + math.cos(math.radians(lat1))
         * math.cos(math.radians(lat2))
         * math.sin(dlon / 2) ** 2)
    return R * 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))
