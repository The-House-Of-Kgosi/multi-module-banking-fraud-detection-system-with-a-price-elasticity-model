"""
run_pipeline.py
---------------
End-to-end pipeline for The Hollow Ledger.

Usage:
    python run_pipeline.py
    python run_pipeline.py --no-dashboard
    python run_pipeline.py --eval-threshold 35
"""

import argparse
import json
import os
import sys
import time

CONFIG = {
    "structuring": {
        "structuring_window_hours":  24,
        "structuring_min_deposits":  3,
        "structuring_lower_bound":   15000.0,
        "round_number_threshold":    0.40,
        "multi_branch_min":          2,
        "rapid_deposit_minutes":     90,
        "velocity_z_threshold":      2.5,
    },
    "velocity": {
        "dormant_days":              60,
        "dormant_reactivation_amt":  10000.0,
        "spike_outflow_hours":       6,
        "spike_ratio":               0.85,
        "after_hours_start":         20,
        "after_hours_end":           5,
        "after_hours_min_amount":    20000.0,
        "new_payee_threshold":       30000.0,
        "cycling_ratio":             0.80,
        "salary_roundtrip_hours":    6,
        "salary_roundtrip_ratio":    0.90,
    },
    "geo": {
        "max_travel_speed_kmh":      900,
        "impossible_speed_kmh":      300,
        "multi_city_distance_km":    150,
        "multi_city_window_minutes": 60,
        "home_branch_distance_km":   100,
        "home_distance_min_count":   5,
    },
    "network": {
        "shared_beneficiary_min_accounts": 3,
        "ghost_payment_regularity_days":   5,
        "ghost_fixed_amount_tolerance":    0.02,
        "mule_cycling_hours":              48,
        "mule_cycling_ratio":              0.85,
        "coordinated_window_minutes":      30,
        "coordinated_min_accounts":        4,
        "fan_in_min_senders":              10,
    },
    "risk": {
        "weights":    {"structuring": 0.30, "velocity": 0.25, "geo": 0.20, "network": 0.25},
        "thresholds": {"low": 25, "medium": 50, "high": 72, "critical": 88},
    },
}


def run(build_dashboard=True, eval_threshold=30.0):
    t0 = time.time()
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))
    import ingest, structuring_engine, velocity_engine, geo_engine, network_engine, risk_score

    _banner("THE HOLLOW LEDGER — Detection Pipeline")

    _step("Loading data")
    data         = ingest.load_all()
    accounts     = data["accounts"]
    transactions = data["transactions"]
    card         = data["card_activity"]
    beneficiaries= data["beneficiaries"]
    print(f"  Accounts:      {len(accounts)}")
    print(f"  Transactions:  {len(transactions)}")
    print(f"  Card events:   {len(card)}")
    print(f"  Beneficiaries: {len(beneficiaries)}")

    _step("Running structuring engine")
    struct_res = structuring_engine.run(transactions, config=CONFIG["structuring"])
    _save(struct_res, "data/processed/structuring_flags.csv")

    _step("Running velocity & behaviour engine")
    vel_res = velocity_engine.run(transactions, accounts, beneficiaries,
                                  config=CONFIG["velocity"])
    _save(vel_res, "data/processed/velocity_flags.csv")

    _step("Running geographic impossibility engine")
    geo_res = geo_engine.run(card, accounts, config=CONFIG["geo"])
    _save(geo_res, "data/processed/geo_flags.csv")

    _step("Running network & beneficiary engine")
    net_res = network_engine.run(transactions, beneficiaries, config=CONFIG["network"])
    _save(net_res, "data/processed/network_flags.csv")

    _step("Computing composite risk scores")
    scores  = risk_score.run(struct_res, vel_res, geo_res, net_res, accounts,
                             config=CONFIG["risk"])
    _save(scores, "data/processed/risk_scores.csv")

    _step("Portfolio summary")
    summary = risk_score.portfolio_summary(scores)
    print(f"  Total accounts:    {summary['total_accounts']}")
    print(f"  Critical:          {summary['critical']}")
    print(f"  High risk:         {summary['high']}")
    print(f"  Medium risk:       {summary['medium']}")
    print(f"  Low risk:          {summary['low']}")
    print(f"  Avg risk score:    {summary['avg_composite_score']}")
    print(f"  Top flagged acct:  {summary['top_account']}")

    ground_truth = ingest.load_ground_truth()
    if ground_truth:
        _step("Evaluating detection accuracy")
        m = risk_score.evaluate(scores, ground_truth, threshold=eval_threshold)
        print(f"  Threshold:   {m['threshold']}")
        print(f"  Fraud accts: {m['fraud_accounts']}")
        print(f"  Flagged:     {m['flagged']}")
        print(f"  Precision:   {m['precision']:.3f}")
        print(f"  Recall:      {m['recall']:.3f}")
        print(f"  F1 Score:    {m['f1']:.3f}")
        print(f"  TP:{m['true_positives']}  FP:{m['false_positives']}  FN:{m['false_negatives']}")

    if build_dashboard:
        _step("Building dashboard")
        _build_dashboard(scores, summary)
        print("  Dashboard: dashboard/index.html")

    print(f"\n  Pipeline complete in {time.time() - t0:.1f}s\n")


def _build_dashboard(scores, summary):
    os.makedirs("dashboard", exist_ok=True)

    tier_counts = [
        summary["critical"], summary["high"],
        summary["medium"],   summary["low"],
    ]

    # Score distribution
    buckets       = [f"{i}–{i+10}" for i in range(0, 100, 10)]
    bucket_counts = [
        int(((scores["composite_risk_score"] >= i)
             & (scores["composite_risk_score"] < i + 10)).sum())
        for i in range(0, 100, 10)
    ]

    # Top 12 accounts
    top12     = scores.head(12)
    top_ids   = top12["account_id"].tolist()
    top_scores= top12["composite_risk_score"].tolist()
    top_tiers = top12["risk_tier"].tolist()

    COLOR_MAP = {
        "critical": "#e05252",
        "high":     "#d4933a",
        "medium":   "#4a9fd4",
        "low":      "#3aad6e",
    }

    # Module score breakdown for top 12 — radar-style bar
    mod_labels = ["Structuring", "Velocity", "Geo", "Network"]

    table_rows = ""
    for _, row in scores.head(25).iterrows():
        tc = f"tier-{row.get('risk_tier','low')}"
        table_rows += f"""<tr>
          <td class="rank">#{int(row.get('rank',0))}</td>
          <td class="mono">{row['account_id']}</td>
          <td>{row.get('holder_name','')[:22]}</td>
          <td>{row.get('account_type','')}</td>
          <td>{row.get('home_city','')}</td>
          <td>{row.get('structuring_risk_score',0):.0f}</td>
          <td>{row.get('velocity_risk_score',0):.0f}</td>
          <td>{row.get('geo_risk_score',0):.0f}</td>
          <td>{row.get('network_risk_score',0):.0f}</td>
          <td><strong>{row.get('composite_risk_score',0):.0f}</strong></td>
          <td><span class="tier-badge {tc}">{row.get('risk_tier','').upper()}</span></td>
        </tr>"""

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>The Hollow Ledger — Fraud Intelligence Dashboard</title>
<script src="https://cdnjs.cloudflare.com/ajax/libs/Chart.js/4.4.0/chart.umd.min.js"></script>
<style>
  :root {{
    --bg:#080c10; --surface:#0f1923; --surface2:#162030;
    --border:#1a2d40; --text:#cfe0f0; --muted:#4a6a85;
    --gold:#C9A84C; --red:#e05252; --amber:#d4933a;
    --green:#3aad6e; --blue:#4a9fd4;
  }}
  *{{box-sizing:border-box;margin:0;padding:0;}}
  body{{background:var(--bg);color:var(--text);font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif;font-size:14px;line-height:1.5;}}
  .header{{background:var(--surface);border-bottom:1px solid var(--border);padding:28px 36px;display:flex;justify-content:space-between;align-items:flex-start;}}
  .header h1{{font-size:24px;font-weight:600;letter-spacing:-0.02em;}}
  .header h1 span{{color:var(--gold);}}
  .header p{{color:var(--muted);font-size:12px;margin-top:8px;max-width:560px;line-height:1.6;}}
  .header-meta{{font-size:11px;color:var(--muted);text-align:right;line-height:2;}}
  .container{{max-width:1440px;margin:0 auto;padding:28px 36px;}}
  .label{{font-size:10px;font-weight:600;letter-spacing:0.1em;color:var(--muted);text-transform:uppercase;margin-bottom:12px;}}
  .metrics{{display:grid;grid-template-columns:repeat(6,1fr);gap:10px;margin-bottom:24px;}}
  .metric{{background:var(--surface);border:1px solid var(--border);border-radius:8px;padding:16px;}}
  .metric-val{{font-size:26px;font-weight:600;margin-top:6px;}}
  .red{{color:var(--red);}} .amber{{color:var(--amber);}} .blue{{color:var(--blue);}} .gold{{color:var(--gold);}}
  .charts{{display:grid;grid-template-columns:1fr 1fr 1fr;gap:16px;margin-bottom:24px;}}
  .card{{background:var(--surface);border:1px solid var(--border);border-radius:10px;padding:22px;}}
  table{{width:100%;border-collapse:collapse;font-size:12px;}}
  th{{font-size:10px;text-transform:uppercase;letter-spacing:0.06em;color:var(--muted);padding:8px 10px;text-align:left;border-bottom:1px solid var(--border);font-weight:500;white-space:nowrap;}}
  td{{padding:9px 10px;border-bottom:1px solid rgba(26,45,64,0.7);}}
  tr:hover td{{background:rgba(255,255,255,0.02);}}
  .rank{{color:var(--muted);font-size:11px;}}
  .mono{{font-family:monospace;color:var(--gold);font-size:11px;}}
  .tier-badge{{font-size:10px;font-weight:600;padding:2px 8px;border-radius:4px;letter-spacing:.04em;}}
  .tier-critical{{background:rgba(224,82,82,.18);color:#e05252;}}
  .tier-high{{background:rgba(212,147,58,.18);color:#d4933a;}}
  .tier-medium{{background:rgba(74,159,212,.18);color:#4a9fd4;}}
  .tier-low{{background:rgba(58,173,110,.18);color:#3aad6e;}}
  footer{{text-align:center;padding:28px;color:var(--muted);font-size:11px;border-top:1px solid var(--border);margin-top:8px;}}
</style>
</head>
<body>
<div class="header">
  <div>
    <h1>The <span>Hollow Ledger</span></h1>
    <p>Banking transaction fraud detection — structuring, dormant reactivation, ghost employee schemes, geographic impossibility, and money mule network detection across the full account portfolio.</p>
  </div>
  <div class="header-meta">
    <div>KM Mokoena · The House of Kgosi</div>
    <div>github.com/The-House-Of-Kgosi</div>
    <div>South Africa · FICA / SARB Context</div>
  </div>
</div>
<div class="container">
  <div class="metrics">
    <div class="metric"><div class="label">Total accounts</div><div class="metric-val">{summary['total_accounts']}</div></div>
    <div class="metric"><div class="label">Critical</div><div class="metric-val red">{summary['critical']}</div></div>
    <div class="metric"><div class="label">High risk</div><div class="metric-val amber">{summary['high']}</div></div>
    <div class="metric"><div class="label">Medium risk</div><div class="metric-val blue">{summary['medium']}</div></div>
    <div class="metric"><div class="label">Low risk</div><div class="metric-val">{summary['low']}</div></div>
    <div class="metric"><div class="label">Top flagged</div><div class="metric-val gold" style="font-size:15px;margin-top:10px">{summary['top_account'] or '—'}</div></div>
  </div>
  <div class="charts">
    <div class="card"><div class="label">Risk tier distribution</div><canvas id="tierChart" height="190"></canvas></div>
    <div class="card"><div class="label">Score distribution</div><canvas id="distChart" height="190"></canvas></div>
    <div class="card"><div class="label">Top 12 accounts by risk</div><canvas id="topChart" height="190"></canvas></div>
  </div>
  <div class="card">
    <div class="label" style="margin-bottom:16px">Account risk leaderboard — top 25</div>
    <div style="overflow-x:auto">
    <table>
      <thead><tr>
        <th>Rank</th><th>Account</th><th>Holder</th><th>Type</th><th>City</th>
        <th>Structuring</th><th>Velocity</th><th>Geo</th><th>Network</th>
        <th>Composite</th><th>Tier</th>
      </tr></thead>
      <tbody>{table_rows}</tbody>
    </table>
    </div>
  </div>
</div>
<footer>The Hollow Ledger · Built by KM Mokoena · github.com/The-House-Of-Kgosi · MIT Licence</footer>
<script>
new Chart(document.getElementById('tierChart'),{{
  type:'doughnut',
  data:{{labels:['Critical','High','Medium','Low'],
        datasets:[{{data:{json.dumps(tier_counts)},backgroundColor:['#e05252','#d4933a','#4a9fd4','#3aad6e'],borderWidth:0}}]}},
  options:{{plugins:{{legend:{{labels:{{color:'#4a6a85',font:{{size:11}}}}}}}},cutout:'62%'}}
}});
new Chart(document.getElementById('distChart'),{{
  type:'bar',
  data:{{labels:{json.dumps(buckets)},
        datasets:[{{data:{json.dumps(bucket_counts)},backgroundColor:'#C9A84C',borderRadius:4}}]}},
  options:{{plugins:{{legend:{{display:false}}}},scales:{{
    x:{{ticks:{{color:'#4a6a85',font:{{size:10}}}},grid:{{color:'#1a2d40'}}}},
    y:{{ticks:{{color:'#4a6a85'}},grid:{{color:'#1a2d40'}}}}
  }}}}
}});
new Chart(document.getElementById('topChart'),{{
  type:'bar',
  data:{{labels:{json.dumps([s[:12] for s in top_ids])},
        datasets:[{{data:{json.dumps(top_scores)},
                   backgroundColor:{json.dumps([COLOR_MAP.get(t,'#4a9fd4') for t in top_tiers])},
                   borderRadius:4}}]}},
  options:{{indexAxis:'y',plugins:{{legend:{{display:false}}}},scales:{{
    x:{{ticks:{{color:'#4a6a85'}},grid:{{color:'#1a2d40'}},max:100}},
    y:{{ticks:{{color:'#4a6a85',font:{{size:10}}}},grid:{{display:false}}}}
  }}}}
}});
</script>
</body></html>"""

    with open("dashboard/index.html", "w", encoding="utf-8") as f:
        f.write(html)


def _banner(t): print(f"\n{'='*60}\n  {t}\n{'='*60}")
def _step(t):   print(f"\n[{t}]")
def _save(df, path):
    if df is None or (hasattr(df, "empty") and df.empty):
        print(f"  (no data: {path})")
        return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df.to_csv(path, index=False)
    print(f"  Saved: {path} ({len(df)} rows)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-dashboard",   action="store_true")
    parser.add_argument("--eval-threshold", type=float, default=30.0)
    args = parser.parse_args()
    run(build_dashboard=not args.no_dashboard, eval_threshold=args.eval_threshold)
