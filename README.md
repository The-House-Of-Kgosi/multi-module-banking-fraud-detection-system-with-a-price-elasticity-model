# ◈ Price Elasticity Simulator

> *If we raise prices by 8% and lose 4% of units, are we better off? Here's the live calculator.*

An interactive pricing analytics tool that estimates price elasticity of demand from transaction history and simulates the revenue and margin consequences of any price change — in real time.

---

## The Problem

Most pricing decisions are made without quantitative demand models. The sales team raises prices by "what feels right" or matches a competitor. The question "if we raise prices 8%, how many units do we lose?" rarely gets a data-driven answer.

This project answers it — using log-log regression on transaction data to estimate how price-sensitive each product category actually is, then building an interactive simulator on top of those estimates.

---

## Methodology

### Log-Log (Double-Log) Regression

The core model specification:

```
ln(Q) = α + β·ln(P) + γ·trend + ε
```

Where **β is the price elasticity coefficient** — directly interpretable as the percentage change in quantity for a 1% change in price. A β of −0.84 means a 10% price increase predicts an 8.4% volume decline.

The time trend control isolates price effects from secular volume growth, which would otherwise confound the price-quantity relationship in a growing business.

### Why this model?
- β is elasticity by construction — no post-hoc transformation needed
- Captures non-linear demand curves (more realistic than linear models)
- Standard approach in academic pricing literature and applied economics

### Honest limitations
- Endogeneity: prices aren't randomly assigned — discount decisions are correlated with expected demand
- Constant elasticity assumption across the price range
- Statistical significance varies by category — Industrial Pumps is the strongest estimate
- Simulation is deterministic — a probability distribution around the forecast would be the next step

Full methodology in `methodology.ipynb`.

---

## Regression Results

| Category | β (Elasticity) | 95% CI | p-value | R² | Classification |
|----------|---------------|--------|---------|-----|----------------|
| Industrial Pumps | −0.84 | [−1.45, −0.23] | 0.009 | 0.92 | Moderately Elastic ✓ |
| Control Systems | −0.19 | [−2.07, 1.69] | 0.836 | 0.93 | Inelastic |
| Consumables | −0.32 | [−2.79, 2.15] | 0.792 | 0.83 | Inelastic |
| Filtration | +0.54 | [−0.81, 1.89] | 0.423 | 0.89 | Anomalous |

✓ = statistically significant at p < 0.05. High R² is primarily driven by the time trend; β is the isolated price effect.

---

## Dashboard Panels

### 1. Elasticity Coefficients
Forest plot showing regression coefficients with 95% confidence intervals for all product categories. Distinguishes statistically significant estimates from directional ones.

### 2. Scenario Planner
Interactive sliders — select a category and move the price change slider from −20% to +30%. Dashboard updates in real time:
- Predicted volume change (via elasticity coefficient)
- Revenue change vs baseline
- Gross profit change (accounting for margin structure)
- WIN / MIXED / AVOID verdict

### 3. Price Ladder
Competitive positioning chart overlaid with the elasticity-derived optimal pricing band. Shows where our average unit price sits relative to the competitive range and the revenue-maximising zone implied by the estimated elasticity.

---

## Tech Stack

| Layer | Tools |
|-------|-------|
| Elasticity model | Python, statsmodels (OLS), NumPy, Pandas |
| Dashboard | Plotly Dash |
| Visualisation | Plotly Graph Objects |
| Methodology | Jupyter Notebook, Matplotlib |

---

## Project Structure

```
price_elasticity_simulator/
├── elasticity_model.py     # Log-log regression, scenario simulation, price ladder builder
├── app.py                  # Dash dashboard — three analytical panels
├── methodology.ipynb       # Full methodology derivation and static charts
├── transactions.csv        # Source data (shared with Profit Leak Detective)
└── README.md
```

---

## Running the Project

```bash
pip install dash plotly pandas numpy statsmodels scikit-learn jupyter

# Dashboard (interactive)
python app.py
# → http://localhost:8051

# Methodology notebook
jupyter notebook methodology.ipynb
```

---

## Key Insight

The answer to "are we better off after an 8% price increase?" depends on three things simultaneously: the elasticity coefficient, the base margin structure, and whether you're optimising revenue or gross profit. They don't always point in the same direction.

The simulator makes all three visible at once.

---

## Substack

This project is part of the **Fault Lines** series — quantitative analysis of structural commercial and economic dynamics.

Read the accompanying post: *[link when published]*

---

## Author

**KM Mokoena** · SQL Analyst & Data Practitioner  
[github.com/The-House-Of-Kgosi](https://github.com/The-House-Of-Kgosi)
