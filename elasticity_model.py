"""
Price Elasticity Simulator — Elasticity Model
===============================================
Computes price elasticity of demand coefficients using log-log (double-log)
OLS regression per product category.

Model specification:
    ln(Q) = α + β·ln(P) + ε

Where β is the price elasticity coefficient. A β of -1.8 means a 1% price
increase predicts a 1.8% decline in unit volume.

This is the industry-standard approach for demand elasticity estimation.
Coefficients are accompanied by confidence intervals and model fit statistics
so the quality of each estimate is transparent.
"""

import pandas as pd
import numpy as np
import statsmodels.api as sm
from scipy import stats
import warnings
warnings.filterwarnings("ignore")


# ── Data preparation ──────────────────────────────────────────────────────────

def load_and_aggregate(path="transactions.csv"):
    """
    Aggregate transactions to monthly category-level observations.
    Log-log regression requires price variation over time — monthly
    aggregation gives us enough observations while smoothing daily noise.
    """
    df = pd.read_csv(path, parse_dates=["date"])

    # Unit price = invoice_price / qty (per-unit effective price after discount)
    df["unit_price"] = df["invoice_price"] / df["qty"]
    df["month"]      = df["date"].dt.to_period("M")

    # Aggregate to month × category
    agg = (df.groupby(["month", "category"])
             .agg(
                 total_qty      = ("qty",        "sum"),
                 avg_unit_price = ("unit_price",  "mean"),
                 avg_list_price = ("list_price",  lambda x: (x / df.loc[x.index, "qty"]).mean()),
                 total_revenue  = ("net_revenue", "sum"),
                 total_cogs     = ("cogs",        "sum"),
                 transactions   = ("transaction_id", "count"),
             )
             .reset_index())

    # Drop months with fewer than 3 transactions (insufficient signal)
    agg = agg[agg["transactions"] >= 3].copy()

    # Log transforms — core of the double-log model
    agg["ln_qty"]        = np.log(agg["total_qty"])
    agg["ln_price"]      = np.log(agg["avg_unit_price"])
    agg["month_numeric"] = agg["month"].apply(lambda m: m.year * 12 + m.month)

    return df, agg


# ── Log-log regression ────────────────────────────────────────────────────────

def run_elasticity_regression(agg_data, category):
    """
    OLS log-log regression for a single category.
    Returns coefficient, confidence interval, p-value, R², and observations.
    Includes a time trend control to isolate price effects from secular volume growth.
    """
    sub = agg_data[agg_data["category"] == category].dropna().copy()

    if len(sub) < 8:
        return None  # insufficient data

    # Normalize time trend to [0,1]
    sub["time_trend"] = (sub["month_numeric"] - sub["month_numeric"].min()) / \
                         (sub["month_numeric"].max() - sub["month_numeric"].min() + 1e-9)

    X = sm.add_constant(sub[["ln_price", "time_trend"]])
    y = sub["ln_qty"]

    try:
        model = sm.OLS(y, X).fit()
    except Exception:
        return None

    beta        = model.params["ln_price"]
    ci          = model.conf_int(alpha=0.05).loc["ln_price"]
    p_value     = model.pvalues["ln_price"]
    r_squared   = model.rsquared
    n_obs       = int(model.nobs)

    # Elasticity interpretation
    if beta < -2.0:
        elasticity_label = "Highly Elastic"
        pricing_implication = "Customers are very price-sensitive. Price increases will likely reduce total revenue."
    elif beta < -1.0:
        elasticity_label = "Elastic"
        pricing_implication = "Volume loss will outpace price gain. Revenue impact depends on margin structure."
    elif beta < -0.5:
        elasticity_label = "Moderately Elastic"
        pricing_implication = "Some volume sensitivity. Moderate price increases may improve revenue if margin holds."
    elif beta < 0:
        elasticity_label = "Inelastic"
        pricing_implication = "Customers are relatively price-insensitive. Price increases likely improve both revenue and margin."
    else:
        elasticity_label = "Anomalous (Giffen-like)"
        pricing_implication = "Positive coefficient suggests demand increases with price — review data quality."

    return {
        "category":              category,
        "elasticity":            round(beta, 4),
        "ci_lower":              round(ci.iloc[0], 4),
        "ci_upper":              round(ci.iloc[1], 4),
        "p_value":               round(p_value, 4),
        "r_squared":             round(r_squared, 4),
        "n_observations":        n_obs,
        "elasticity_label":      elasticity_label,
        "pricing_implication":   pricing_implication,
        "significant":           p_value < 0.05,
        "avg_unit_price":        round(sub["avg_unit_price"].mean(), 2),
        "avg_monthly_qty":       round(sub["total_qty"].mean(), 1),
        "avg_monthly_revenue":   round(sub["total_revenue"].mean(), 2),
    }


def compute_all_elasticities(path="transactions.csv"):
    """
    Run regression for all categories. Returns a dict of results and the
    aggregated dataset for downstream use.
    """
    df, agg = load_and_aggregate(path)
    categories = agg["category"].unique()

    results = {}
    for cat in categories:
        result = run_elasticity_regression(agg, cat)
        if result:
            results[cat] = result

    return results, df, agg


# ── Scenario simulation ───────────────────────────────────────────────────────

def simulate_price_change(elasticity_result, price_change_pct, base_margin_pct):
    """
    Given an elasticity coefficient, simulate the revenue and margin
    consequences of a price change.

    Uses the arc elasticity formula:
        %ΔQ = elasticity × %ΔP

    Returns a dict of base vs scenario metrics.
    """
    e     = elasticity_result["elasticity"]
    p0    = elasticity_result["avg_unit_price"]
    q0    = elasticity_result["avg_monthly_qty"]
    r0    = elasticity_result["avg_monthly_revenue"]

    delta_p_pct = price_change_pct / 100

    # Predicted volume change
    delta_q_pct = e * delta_p_pct

    # New price and quantity
    p1 = p0 * (1 + delta_p_pct)
    q1 = q0 * (1 + delta_q_pct)

    # Revenue and margin
    # Scale revenue proportionally (net = list × net_pct, preserved structurally)
    revenue_scale = (p1 * q1) / (p0 * q0) if (p0 * q0) > 0 else 1
    r1 = r0 * revenue_scale

    # Margin: price increase flows to margin, volume loss reduces absolute GP
    # Simple model: COGS per unit is fixed, so margin_pct changes with price
    cogs_per_unit_pct = 1 - base_margin_pct
    new_margin_pct = 1 - (cogs_per_unit_pct / (1 + delta_p_pct))
    new_margin_pct = max(0, min(1, new_margin_pct))

    gp0 = r0 * base_margin_pct
    gp1 = r1 * new_margin_pct

    return {
        "base_price":           round(p0, 2),
        "new_price":            round(p1, 2),
        "price_change_pct":     round(price_change_pct, 2),
        "base_qty":             round(q0, 1),
        "new_qty":              round(q1, 1),
        "qty_change_pct":       round(delta_q_pct * 100, 2),
        "base_revenue":         round(r0, 2),
        "new_revenue":          round(r1, 2),
        "revenue_change_pct":   round((r1 / r0 - 1) * 100, 2) if r0 > 0 else 0,
        "base_margin_pct":      round(base_margin_pct * 100, 2),
        "new_margin_pct":       round(new_margin_pct * 100, 2),
        "base_gross_profit":    round(gp0, 2),
        "new_gross_profit":     round(gp1, 2),
        "gp_change_pct":        round((gp1 / gp0 - 1) * 100, 2) if gp0 > 0 else 0,
        "revenue_positive":     r1 > r0,
        "gp_positive":          gp1 > gp0,
        "verdict":              _verdict(r1, r0, gp1, gp0),
    }


def _verdict(r1, r0, gp1, gp0):
    if gp1 > gp0 and r1 > r0:
        return ("WIN", "Both revenue and gross profit improve. Price increase is well-supported.")
    elif gp1 > gp0 and r1 <= r0:
        return ("MIXED", "Revenue declines but gross profit improves. Acceptable if capacity utilisation is not a concern.")
    elif gp1 <= gp0 and r1 > r0:
        return ("MIXED", "Revenue grows but gross profit erodes. Volume gain is not covering margin compression.")
    else:
        return ("AVOID", "Both revenue and gross profit decline. Price increase destroys value at this elasticity.")


# ── Competitive price ladder ──────────────────────────────────────────────────

def build_price_ladder(elasticity_results, df):
    """
    Constructs a competitive price positioning map.
    Competitor prices are synthetic but anchored to realistic market spreads
    around the observed average transaction price per category.
    """
    np.random.seed(7)

    COMPETITORS = ["Apex Industrial", "CoreSupply", "MeridianParts", "TradePath", "VectorSource"]

    ladder = []
    for cat, res in elasticity_results.items():
        our_price = res["avg_unit_price"]
        e         = res["elasticity"]

        # Optimal pricing band derived from elasticity
        # Revenue-maximising markup over cost: P* = P_cost / (1 + 1/e)
        # Simplified: the band where revenue is within 2% of maximum
        if e < -1:
            optimal_premium_pct_upper = abs(1 / (1 + e)) * 100 * 0.8  # conservative
            optimal_premium_pct_lower = optimal_premium_pct_upper * 0.3
        else:
            optimal_premium_pct_upper = 15.0
            optimal_premium_pct_lower = 0.0

        band_lower = our_price * (1 - optimal_premium_pct_lower / 100)
        band_upper = our_price * (1 + optimal_premium_pct_upper / 100)

        # Generate competitor prices — clustered around our price with spread
        comp_prices = {}
        for comp in COMPETITORS:
            spread   = np.random.uniform(-0.18, 0.22)
            comp_prices[comp] = round(our_price * (1 + spread), 2)

        row = {
            "category":          cat,
            "our_price":         round(our_price, 2),
            "elasticity":        e,
            "band_lower":        round(band_lower, 2),
            "band_upper":        round(band_upper, 2),
            "market_low":        min(comp_prices.values()),
            "market_high":       max(comp_prices.values()),
            "market_median":     round(np.median(list(comp_prices.values())), 2),
            "our_vs_median_pct": round((our_price / np.median(list(comp_prices.values())) - 1) * 100, 1),
        }
        row.update({f"price_{c.replace(' ','')}": v for c, v in comp_prices.items()})
        ladder.append(row)

    return pd.DataFrame(ladder), COMPETITORS


# ── Revenue surface ───────────────────────────────────────────────────────────

def build_revenue_surface(elasticity_result, base_margin_pct,
                           price_range=(-20, 30), volume_range=(-40, 10)):
    """
    For the scenario planner: precompute a grid of (price_change, volume_change)
    combinations and the resulting gross profit delta. Used to draw iso-profit
    contours on the dashboard.
    """
    e   = elasticity_result["elasticity"]
    r0  = elasticity_result["avg_monthly_revenue"]
    gp0 = r0 * base_margin_pct

    p_changes = np.linspace(price_range[0], price_range[1], 60)
    results   = []

    for dp in p_changes:
        sim = simulate_price_change(elasticity_result, dp, base_margin_pct)
        results.append({
            "price_change_pct":  dp,
            "qty_change_pct":    sim["qty_change_pct"],
            "revenue_change_pct":sim["revenue_change_pct"],
            "gp_change_pct":     sim["gp_change_pct"],
            "new_gross_profit":  sim["new_gross_profit"],
            "verdict":           sim["verdict"][0],
        })

    return pd.DataFrame(results)


# ── Main ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import os
    DATA = os.path.join(os.path.dirname(__file__), "transactions.csv")

    print("Running elasticity regressions...\n")
    results, df, agg = compute_all_elasticities(DATA)

    print(f"{'Category':<22} {'Elasticity':>12} {'CI Lower':>10} {'CI Upper':>10} "
          f"{'p-value':>9} {'R²':>7} {'N':>5} {'Label'}")
    print("─" * 95)
    for cat, r in results.items():
        sig = "*" if r["significant"] else " "
        print(f"{cat:<22} {r['elasticity']:>12.4f} {r['ci_lower']:>10.4f} {r['ci_upper']:>10.4f} "
              f"{r['p_value']:>9.4f} {r['r_squared']:>7.4f} {r['n_observations']:>5}  "
              f"{r['elasticity_label']}{sig}")

    print("\n* = statistically significant at p < 0.05\n")

    print("Scenario simulation — Filtration, +8% price:")
    if "Filtration" in results:
        sim = simulate_price_change(results["Filtration"], 8.0, 0.22)
        for k, v in sim.items():
            print(f"  {k:<25} {v}")

    ladder, comps = build_price_ladder(results, df)
    print(f"\nPrice ladder built for {len(ladder)} categories")
    print(ladder[["category","our_price","market_median","our_vs_median_pct","band_lower","band_upper"]])
