"""
simulate_data.py
----------------
Synthetic banking data generator for The Hollow Ledger.

Generates realistic South African banking transaction data with
seeded fraud patterns across accounts, cards, and beneficiary networks.

Usage:
    python simulate_data.py --accounts 500 --days 90 --fraud-rate 0.12

Outputs to data/raw/:
    accounts.csv
    transactions.csv
    card_activity.csv
    beneficiaries.csv
    fraud_ground_truth.csv
"""

import argparse
import csv
import math
import os
import random
from datetime import datetime, timedelta

from faker import Faker

fake = Faker("en_ZA")
random.seed(42)

# ---------------------------------------------------------------------------
# South African reference data
# ---------------------------------------------------------------------------

SA_CITIES = [
    {"name": "Johannesburg", "lat": -26.2041, "lon": 28.0473, "province": "GP"},
    {"name": "Pretoria",     "lat": -25.7479, "lon": 28.2293, "province": "GP"},
    {"name": "Cape Town",    "lat": -33.9249, "lon": 18.4241, "province": "WC"},
    {"name": "Durban",       "lat": -29.8587, "lon": 31.0218, "province": "KZN"},
    {"name": "Port Elizabeth","lat": -33.9608, "lon": 25.6022, "province": "EC"},
    {"name": "Bloemfontein", "lat": -29.1210, "lon": 26.2140, "province": "FS"},
    {"name": "East London",  "lat": -33.0153, "lon": 27.9116, "province": "EC"},
    {"name": "Polokwane",    "lat": -23.9045, "lon": 29.4689, "province": "LP"},
    {"name": "Nelspruit",    "lat": -25.4753, "lon": 30.9694, "province": "MP"},
    {"name": "Kimberley",    "lat": -28.7323, "lon": 24.7623, "province": "NC"},
]

BRANCHES = []
for city in SA_CITIES:
    for j in range(3):
        BRANCHES.append({
            "name": f"{city['name']} Branch {j+1}",
            "city": city["name"],
            "lat":  city["lat"] + random.uniform(-0.05, 0.05),
            "lon":  city["lon"] + random.uniform(-0.05, 0.05),
        })

MERCHANTS = [
    {"name": "Woolworths Food",    "type": "pos"},
    {"name": "Pick n Pay",         "type": "pos"},
    {"name": "Checkers",           "type": "pos"},
    {"name": "Shell Garage",       "type": "pos"},
    {"name": "Engen",              "type": "pos"},
    {"name": "Clicks",             "type": "pos"},
    {"name": "Dischem",            "type": "pos"},
    {"name": "Edgars",             "type": "pos"},
    {"name": "Mr Price",           "type": "pos"},
    {"name": "Steers",             "type": "pos"},
    {"name": "KFC",                "type": "pos"},
    {"name": "Standard Bank ATM",  "type": "atm"},
    {"name": "FNB ATM",            "type": "atm"},
    {"name": "Absa ATM",           "type": "atm"},
    {"name": "Nedbank ATM",        "type": "atm"},
]

ACCOUNT_TYPES    = ["cheque", "savings", "business", "transmission"]
FRAUD_TYPES      = [
    "structuring",
    "dormant_reactivation",
    "ghost_employee",
    "geo_impossibility",
    "mule_account",
    "after_hours_bulk",
    "salary_roundtrip",
]

SARB_THRESHOLD   = 24999.0   # Cash reporting threshold
LARGE_TRANSFER   = 50000.0   # Enhanced due diligence trigger


# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------

def haversine_km(lat1, lon1, lat2, lon2):
    R = 6371.0
    dlat = math.radians(lat2 - lat1)
    dlon = math.radians(lon2 - lon1)
    a = (math.sin(dlat / 2) ** 2
         + math.cos(math.radians(lat1))
         * math.cos(math.radians(lat2))
         * math.sin(dlon / 2) ** 2)
    return R * 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))


def sa_id_number():
    year  = random.randint(60, 99)
    month = random.randint(1, 12)
    day   = random.randint(1, 28)
    seq   = random.randint(0, 9999)
    citizenship = 0
    return f"{year:02d}{month:02d}{day:02d}{seq:04d}{citizenship}88"


def random_account_number():
    return f"{random.randint(1000000000, 9999999999)}"


def jitter(val, pct=0.01):
    return val + random.uniform(-pct, pct)


# ---------------------------------------------------------------------------
# Account generator
# ---------------------------------------------------------------------------

def generate_accounts(n):
    accounts = []
    for i in range(n):
        branch      = random.choice(BRANCHES)
        acct_type   = random.choices(
            ACCOUNT_TYPES, weights=[50, 25, 15, 10]
        )[0]
        is_business = acct_type in ("business", "transmission")
        salary      = round(random.uniform(8000, 85000), 2) if not is_business else 0.0
        balance     = round(random.uniform(500, 120000), 2)

        accounts.append({
            "account_id":          f"ACC-{i+1:06d}",
            "account_type":        acct_type,
            "holder_name":         fake.company() if is_business else fake.name(),
            "id_number":           sa_id_number(),
            "home_branch":         branch["name"],
            "home_city":           branch["city"],
            "home_lat":            round(branch["lat"], 6),
            "home_lon":            round(branch["lon"], 6),
            "opened_date":         (datetime.now() - timedelta(days=random.randint(180, 3650))).strftime("%Y-%m-%d"),
            "avg_monthly_balance": balance,
            "expected_salary":     salary,
            "is_business":         is_business,
        })
    return accounts


# ---------------------------------------------------------------------------
# Fraud label assignment
# ---------------------------------------------------------------------------

def assign_fraud(accounts, fraud_rate):
    n_fraud   = int(len(accounts) * fraud_rate)
    fraud_accts = random.sample([a["account_id"] for a in accounts], n_fraud)
    fraud_map = {}
    for aid in fraud_accts:
        n_types = random.randint(1, 2)
        fraud_map[aid] = random.sample(FRAUD_TYPES, n_types)
    return fraud_map


# ---------------------------------------------------------------------------
# Transaction generator
# ---------------------------------------------------------------------------

def generate_transactions(accounts, fraud_map, start_date, n_days):
    txns    = []
    txn_ctr = 1
    acct_map = {a["account_id"]: a for a in accounts}

    for account in accounts:
        aid         = account["account_id"]
        fraud_types = fraud_map.get(aid, [])
        branch      = next(b for b in BRANCHES if b["name"] == account["home_branch"])
        balance     = account["avg_monthly_balance"]

        # Dormant accounts start with no activity for first 60 days
        is_dormant   = "dormant_reactivation" in fraud_types
        dormant_until = start_date + timedelta(days=60) if is_dormant else start_date

        current_date = start_date
        while current_date < start_date + timedelta(days=n_days):
            if current_date < dormant_until:
                current_date += timedelta(days=1)
                continue

            is_weekend   = current_date.weekday() >= 5
            n_txns_today = random.randint(0, 3) if not is_weekend else random.randint(0, 2)

            # Salary credit on 25th of each month
            if current_date.day == 25 and account["expected_salary"] > 0:
                salary_amt = round(account["expected_salary"] * random.uniform(0.97, 1.03), 2)
                balance   += salary_amt
                txn_branch = branch
                txns.append(_make_txn(txn_ctr, aid, current_date.replace(hour=6, minute=0),
                                      "credit", salary_amt, "in", "online",
                                      txn_branch, balance, reference="PAYROLL"))
                txn_ctr += 1

                # Salary round-trip: immediately transfer full salary out
                if "salary_roundtrip" in fraud_types:
                    dest = f"ACC-{random.randint(1, len(accounts)):06d}"
                    balance -= salary_amt
                    txns.append(_make_txn(txn_ctr, aid,
                                          current_date.replace(hour=6, minute=random.randint(5, 30)),
                                          "transfer_out", salary_amt, "out", "online",
                                          txn_branch, balance,
                                          beneficiary_id=dest, reference="TRANSFER"))
                    txn_ctr += 1

            # Structuring: multiple sub-threshold cash deposits
            if "structuring" in fraud_types and random.random() < 0.25:
                n_deposits = random.randint(2, 5)
                for k in range(n_deposits):
                    amt = round(random.uniform(18000, SARB_THRESHOLD - 1), 2)
                    dep_branch = random.choice(BRANCHES)
                    hour   = random.randint(8, 17)
                    minute = random.randint(0, 59)
                    ts     = current_date.replace(hour=hour, minute=minute)
                    balance += amt
                    txns.append(_make_txn(txn_ctr, aid, ts + timedelta(minutes=k * 45),
                                          "cash_deposit", amt, "in", "branch",
                                          dep_branch, balance, reference="CASH DEP"))
                    txn_ctr += 1
                current_date += timedelta(days=1)
                continue

            # After-hours bulk transfer
            if "after_hours_bulk" in fraud_types and random.random() < 0.15:
                amt  = round(random.uniform(LARGE_TRANSFER, 500000), 2)
                hour = random.choice([21, 22, 23, 0, 1, 2])
                dest = f"ACC-{random.randint(1, len(accounts)):06d}"
                balance -= amt
                txns.append(_make_txn(txn_ctr, aid,
                                      current_date.replace(hour=hour, minute=random.randint(0, 59)),
                                      "transfer_out", amt, "out", "online",
                                      branch, balance,
                                      beneficiary_id=dest, reference="BULK TRF"))
                txn_ctr += 1

            # Normal daily transactions
            for _ in range(n_txns_today):
                txn_type  = random.choices(
                    ["debit", "transfer_out", "cash_withdrawal", "cash_deposit"],
                    weights=[50, 25, 15, 10]
                )[0]
                amt       = round(random.uniform(50, 5000), 2)
                direction = "out" if "out" in txn_type or txn_type == "debit" else "in"
                channel   = random.choice(["atm", "pos", "online", "mobile", "branch"])
                hour      = random.randint(7, 20)
                ts        = current_date.replace(hour=hour, minute=random.randint(0, 59))
                txn_branch = branch if random.random() > 0.3 else random.choice(BRANCHES)
                beneficiary = (f"ACC-{random.randint(1, len(accounts)):06d}"
                               if txn_type == "transfer_out" else "")

                if direction == "out":
                    balance = max(0, balance - amt)
                else:
                    balance += amt

                txns.append(_make_txn(txn_ctr, aid, ts, txn_type, amt, direction,
                                      channel, txn_branch, balance,
                                      beneficiary_id=beneficiary))
                txn_ctr += 1

            current_date += timedelta(days=1)

    return txns


def _make_txn(ctr, account_id, ts, txn_type, amount, direction, channel,
              branch, balance, beneficiary_id="", reference=""):
    return {
        "transaction_id":  f"TXN-{ctr:09d}",
        "account_id":      account_id,
        "timestamp":       ts.strftime("%Y-%m-%d %H:%M:%S"),
        "transaction_type": txn_type,
        "amount":          round(amount, 2),
        "direction":       direction,
        "channel":         channel,
        "branch_name":     branch["name"],
        "branch_city":     branch["city"],
        "branch_lat":      round(branch["lat"], 6),
        "branch_lon":      round(branch["lon"], 6),
        "beneficiary_id":  beneficiary_id,
        "balance_after":   round(balance, 2),
        "reference":       reference or f"REF-{random.randint(100000,999999)}",
    }


# ---------------------------------------------------------------------------
# Card activity generator
# ---------------------------------------------------------------------------

def generate_card_activity(accounts, fraud_map, start_date, n_days):
    activities = []
    act_ctr    = 1

    for account in accounts:
        aid         = account["account_id"]
        fraud_types = fraud_map.get(aid, [])
        home_city   = account["home_city"]
        home_city_data = next((c for c in SA_CITIES if c["name"] == home_city), SA_CITIES[0])

        current_date = start_date
        while current_date < start_date + timedelta(days=n_days):
            n_card_txns = random.randint(0, 4)
            prev_lat    = home_city_data["lat"]
            prev_lon    = home_city_data["lon"]
            prev_ts     = current_date.replace(hour=8, minute=0)

            for k in range(n_card_txns):
                merchant    = random.choice(MERCHANTS)
                city_data   = home_city_data if random.random() > 0.15 else random.choice(SA_CITIES)
                lat         = jitter(city_data["lat"], 0.03)
                lon         = jitter(city_data["lon"], 0.03)
                hour        = random.randint(7, 21)
                ts          = current_date.replace(hour=hour, minute=random.randint(0, 59))

                # Geo impossibility: card used in two distant cities within same hour
                if "geo_impossibility" in fraud_types and k == 1 and random.random() < 0.3:
                    far_city = random.choice([c for c in SA_CITIES if c["name"] != home_city])
                    lat      = jitter(far_city["lat"], 0.02)
                    lon      = jitter(far_city["lon"], 0.02)
                    ts       = prev_ts + timedelta(minutes=random.randint(15, 45))
                    dist_km  = haversine_km(prev_lat, prev_lon, lat, lon)
                    # Only flag if distance is genuinely impossible (> 200km in < 1 hour)
                    if dist_km < 200:
                        city_data = home_city_data

                activities.append({
                    "activity_id":        f"CARD-{act_ctr:08d}",
                    "account_id":         aid,
                    "card_number_masked": f"****-****-****-{random.randint(1000,9999)}",
                    "timestamp":          ts.strftime("%Y-%m-%d %H:%M:%S"),
                    "terminal_type":      merchant["type"],
                    "merchant_name":      merchant["name"],
                    "city":               city_data["name"],
                    "lat":                round(lat, 6),
                    "lon":                round(lon, 6),
                    "amount":             round(random.uniform(20, 3000), 2),
                    "country_code":       "ZA",
                    "approved":           random.random() > 0.02,
                })
                prev_lat = lat
                prev_lon = lon
                prev_ts  = ts
                act_ctr += 1

            current_date += timedelta(days=1)

    return activities


# ---------------------------------------------------------------------------
# Beneficiary generator
# ---------------------------------------------------------------------------

def generate_beneficiaries(accounts, fraud_map, start_date, n_days):
    beneficiaries = []
    reg_ctr       = 1
    n_accounts    = len(accounts)

    # Ghost employee scheme: multiple accounts share the same beneficiary
    ghost_beneficiary_accounts = {}
    ghost_accounts = [
        a["account_id"] for a in accounts
        if "ghost_employee" in fraud_map.get(a["account_id"], [])
    ]
    if ghost_accounts:
        shared_beneficiary = random_account_number()
        for aid in ghost_accounts:
            ghost_beneficiary_accounts[aid] = shared_beneficiary

    for account in accounts:
        aid         = account["account_id"]
        fraud_types = fraud_map.get(aid, [])
        n_bens      = random.randint(1, 8)

        for j in range(n_bens):
            reg_date   = start_date + timedelta(days=random.randint(0, n_days - 5))
            first_pay  = reg_date + timedelta(days=random.randint(1, 10))
            n_payments = random.randint(1, 20)
            total_val  = round(random.uniform(500, 50000), 2)

            # Ghost employee: use the shared beneficiary account
            if "ghost_employee" in fraud_types and j == 0:
                ben_acct = ghost_beneficiary_accounts.get(aid, random_account_number())
                ben_name = "Mokoena T"
                # Fixed-amount, regular payments
                total_val  = round(random.uniform(8000, 25000), 2) * n_payments
                n_payments = random.randint(3, 12)
            else:
                ben_acct = random_account_number()
                ben_name = fake.name()

            beneficiaries.append({
                "registration_id":   f"BEN-{reg_ctr:08d}",
                "account_id":        aid,
                "beneficiary_account": ben_acct,
                "beneficiary_name":  ben_name,
                "registered_at":     reg_date.strftime("%Y-%m-%d %H:%M:%S"),
                "first_payment_at":  first_pay.strftime("%Y-%m-%d %H:%M:%S"),
                "total_payments":    n_payments,
                "total_value":       round(total_val, 2),
            })
            reg_ctr += 1

    return beneficiaries


# ---------------------------------------------------------------------------
# CSV writer
# ---------------------------------------------------------------------------

def write_csv(path, rows, fieldnames):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"  Written: {path} ({len(rows)} rows)")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="The Hollow Ledger — data simulator")
    parser.add_argument("--accounts",   type=int,   default=500,  help="Number of accounts")
    parser.add_argument("--days",       type=int,   default=90,   help="Simulation days")
    parser.add_argument("--fraud-rate", type=float, default=0.12, help="Fraud prevalence")
    args = parser.parse_args()

    start_date = datetime(2024, 1, 1)

    print(f"\nThe Hollow Ledger — Data Simulator")
    print(f"Accounts: {args.accounts} | Days: {args.days} | Fraud rate: {args.fraud_rate:.0%}\n")

    print("Generating accounts...")
    accounts = generate_accounts(args.accounts)

    print("Assigning fraud labels...")
    fraud_map = assign_fraud(accounts, args.fraud_rate)
    print(f"  Fraud accounts: {len(fraud_map)}")
    for aid, types in list(fraud_map.items())[:5]:
        print(f"    {aid}: {', '.join(types)}")

    print("\nGenerating transactions...")
    transactions = generate_transactions(accounts, fraud_map, start_date, args.days)

    print("Generating card activity...")
    card_activity = generate_card_activity(accounts, fraud_map, start_date, args.days)

    print("Generating beneficiaries...")
    beneficiaries = generate_beneficiaries(accounts, fraud_map, start_date, args.days)

    print("\nWriting CSV files...")
    write_csv("data/raw/accounts.csv",      accounts,      list(accounts[0].keys()))
    write_csv("data/raw/transactions.csv",  transactions,  list(transactions[0].keys()))
    write_csv("data/raw/card_activity.csv", card_activity, list(card_activity[0].keys()))
    write_csv("data/raw/beneficiaries.csv", beneficiaries, list(beneficiaries[0].keys()))

    truth = [{"account_id": aid, "fraud_types": "|".join(types)}
             for aid, types in fraud_map.items()]
    write_csv("data/raw/fraud_ground_truth.csv", truth, ["account_id", "fraud_types"])

    print(f"\nSimulation complete.")
    print(f"  Accounts:     {len(accounts)}")
    print(f"  Transactions: {len(transactions)}")
    print(f"  Card events:  {len(card_activity)}")
    print(f"  Beneficiaries:{len(beneficiaries)}")
    print(f"  Fraud accounts:{len(fraud_map)}")


if __name__ == "__main__":
    main()
