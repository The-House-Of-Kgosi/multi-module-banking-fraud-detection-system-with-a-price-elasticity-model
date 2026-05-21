"""
Price Elasticity Simulator — Dashboard
========================================
Three analytical panels:
  1. Elasticity Coefficients — log-log regression results with model quality indicators
  2. Scenario Planner — interactive sliders for price change simulation
  3. Price Ladder — competitive positioning against elasticity-derived optimal band
"""

import dash
from dash import dcc, html, Input, Output, callback_context
import plotly.graph_objects as go
import plotly.express as px
import pandas as pd
import numpy as np
import sys, os

sys.path.insert(0, os.path.dirname(__file__))
from elasticity_model import (
    compute_all_elasticities, simulate_price_change,
    build_price_ladder, build_revenue_surface
)

# ── Load models ───────────────────────────────────────────────────────────────

DATA_PATH = os.path.join(os.path.dirname(__file__), "transactions.csv")
ELASTICITY, df, agg = compute_all_elasticities(DATA_PATH)
CATEGORIES = list(ELASTICITY.keys())

# Category base margins (from transaction data)
CAT_MARGINS = {}
for cat in CATEGORIES:
    sub = df[df["category"] == cat]
    if len(sub) > 0:
        gp     = sub["gross_profit"].sum()
        rev    = sub["net_revenue"].sum()
        CAT_MARGINS[cat] = round(gp / rev, 4) if rev > 0 else 0.22

PRICE_LADDER_DF, COMPETITORS = build_price_ladder(ELASTICITY, df)

# ── Palette ───────────────────────────────────────────────────────────────────

BG       = "#0D0F14"
SURFACE  = "#13161E"
SURFACE2 = "#1A1E2A"
SURFACE3 = "#20253A"
BORDER   = "#252A38"
GOLD     = "#C9A84C"
GOLD_DIM = "#8A6E30"
CRIMSON  = "#C0392B"
TEAL     = "#1ABC9C"
SLATE    = "#7F8C9A"
WHITE    = "#F0F2F5"
WARN     = "#E67E22"
VIOLET   = "#8E44AD"

CATEGORY_COLORS = {
    "Industrial Pumps": TEAL,
    "Filtration":       GOLD,
    "Control Systems":  VIOLET,
    "Consumables":      WARN,
}

FONT_MONO = "'IBM Plex Mono', monospace"
FONT_SANS = "'IBM Plex Sans', sans-serif"

# ── Reusable styles ───────────────────────────────────────────────────────────

CARD = {
    "background": SURFACE,
    "border": f"1px solid {BORDER}",
    "borderRadius": "10px",
    "padding": "28px",
    "marginBottom": "20px",
}
SECTION_LABEL = {
    "fontFamily": FONT_MONO,
    "fontSize": "10px",
    "color": GOLD,
    "letterSpacing": "0.14em",
    "textTransform": "uppercase",
    "marginBottom": "4px",
}
SECTION_SUB = {
    "fontFamily": FONT_SANS,
    "fontSize": "13px",
    "color": SLATE,
    "marginBottom": "22px",
    "lineHeight": "1.6",
}
MONO_VALUE = {
    "fontFamily": FONT_MONO,
    "fontSize": "28px",
    "fontWeight": "700",
}


# ── Chart builders ────────────────────────────────────────────────────────────

def build_elasticity_chart():
    """Forest plot — elasticity coefficients with 95% CI."""
    cats   = list(ELASTICITY.keys())
    e_vals = [ELASTICITY[c]["elasticity"]  for c in cats]
    ci_lo  = [ELASTICITY[c]["ci_lower"]    for c in cats]
    ci_hi  = [ELASTICITY[c]["ci_upper"]    for c in cats]
    r2     = [ELASTICITY[c]["r_squared"]   for c in cats]
    sig    = [ELASTICITY[c]["significant"] for c in cats]
    labels = [ELASTICITY[c]["elasticity_label"] for c in cats]

    colors = [TEAL if s else SLATE for s in sig]

    fig = go.Figure()

    # CI bars
    for i, (cat, lo, hi, e, s, lbl) in enumerate(zip(cats, ci_lo, ci_hi, e_vals, sig, labels)):
        fig.add_trace(go.Scatter(
            x=[lo, hi], y=[cat, cat],
            mode="lines",
            line={"color": TEAL if s else BORDER, "width": 3},
            showlegend=False,
            hoverinfo="skip",
        ))
        fig.add_trace(go.Scatter(
            x=[e], y=[cat],
            mode="markers",
            marker={
                "size": 14,
                "color": TEAL if s else SLATE,
                "symbol": "diamond" if s else "circle",
                "line": {"color": BG, "width": 2},
            },
            name=cat,
            showlegend=False,
            hovertemplate=(
                f"<b>{cat}</b><br>"
                f"Elasticity: {e:.4f}<br>"
                f"95% CI: [{lo:.3f}, {hi:.3f}]<br>"
                f"Label: {lbl}<br>"
                f"Significant: {'Yes ✓' if s else 'No'}<extra></extra>"
            ),
        ))

    # Reference line at -1 (unit elasticity)
    fig.add_vline(x=-1.0, line_dash="dash", line_color=WARN, line_width=1,
                  annotation_text="Unit elastic (β = −1)", annotation_font={"color": WARN, "size": 10},
                  annotation_position="top right")
    fig.add_vline(x=0, line_dash="dot", line_color=BORDER, line_width=1)

    # R² annotations on right
    for i, (cat, r) in enumerate(zip(cats, r2)):
        fig.add_annotation(
            x=max(ci_hi) + 0.3, y=cat,
            text=f"R²={r:.3f}",
            showarrow=False,
            font={"family": FONT_MONO, "size": 10, "color": SLATE},
            xanchor="left",
        )

    fig.update_layout(
        paper_bgcolor=BG, plot_bgcolor=BG,
        font={"family": FONT_SANS, "color": WHITE},
        margin={"t": 20, "b": 40, "l": 20, "r": 80},
        height=260,
        xaxis={
            "gridcolor": BORDER, "zeroline": False,
            "tickfont": {"size": 11, "color": SLATE},
            "title": {"text": "Price Elasticity Coefficient (β)", "font": {"color": SLATE, "size": 11}},
        },
        yaxis={"tickfont": {"size": 12, "color": WHITE}, "gridcolor": BORDER},
        hovermode="closest",
    )
    return fig


def build_scenario_waterfall(sim):
    """Three-bar grouped chart: revenue and GP base vs scenario."""
    metrics = ["Unit Volume", "Revenue", "Gross Profit"]
    base    = [sim["base_qty"],    sim["base_revenue"],    sim["base_gross_profit"]]
    new     = [sim["new_qty"],     sim["new_revenue"],     sim["new_gross_profit"]]
    deltas  = [sim["qty_change_pct"], sim["revenue_change_pct"], sim["gp_change_pct"]]

    bar_colors_new = []
    for d in deltas:
        if d > 0:
            bar_colors_new.append(TEAL)
        elif d < -5:
            bar_colors_new.append(CRIMSON)
        else:
            bar_colors_new.append(WARN)

    fig = go.Figure()
    fig.add_trace(go.Bar(
        name="Baseline",
        x=metrics,
        y=base,
        marker={"color": SURFACE3, "line": {"color": BORDER, "width": 1}},
        text=[f"{v:,.0f}" for v in base],
        textposition="outside",
        textfont={"color": SLATE, "size": 10, "family": FONT_MONO},
    ))
    fig.add_trace(go.Bar(
        name="Scenario",
        x=metrics,
        y=new,
        marker={"color": bar_colors_new, "line": {"color": BG, "width": 1}},
        text=[f"{v:,.0f}<br>({d:+.1f}%)" for v, d in zip(new, deltas)],
        textposition="outside",
        textfont={"color": WHITE, "size": 10, "family": FONT_MONO},
    ))

    fig.update_layout(
        paper_bgcolor=BG, plot_bgcolor=BG,
        font={"family": FONT_SANS, "color": WHITE},
        barmode="group",
        bargap=0.3, bargroupgap=0.08,
        margin={"t": 30, "b": 40, "l": 20, "r": 20},
        height=340,
        legend={
            "bgcolor": SURFACE2, "bordercolor": BORDER, "borderwidth": 1,
            "font": {"size": 11}, "orientation": "h",
            "x": 0, "y": 1.08,
        },
        xaxis={"gridcolor": BORDER, "tickfont": {"size": 12, "color": WHITE}},
        yaxis={"gridcolor": BORDER, "tickfont": {"size": 10, "color": SLATE}, "visible": False},
        showlegend=True,
    )
    return fig


def build_revenue_curve(category):
    """Revenue and GP as function of price change % — the full curve."""
    if category not in ELASTICITY:
        return go.Figure()

    res = ELASTICITY[category]
    margin = CAT_MARGINS.get(category, 0.22)
    surface = build_revenue_surface(res, margin)

    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=surface["price_change_pct"],
        y=surface["revenue_change_pct"],
        name="Revenue Δ%",
        mode="lines",
        line={"color": TEAL, "width": 2.5},
        hovertemplate="Price Δ: %{x:.1f}%<br>Revenue Δ: %{y:.2f}%<extra></extra>",
    ))
    fig.add_trace(go.Scatter(
        x=surface["price_change_pct"],
        y=surface["gp_change_pct"],
        name="Gross Profit Δ%",
        mode="lines",
        line={"color": GOLD, "width": 2.5, "dash": "dot"},
        hovertemplate="Price Δ: %{x:.1f}%<br>GP Δ: %{y:.2f}%<extra></extra>",
    ))

    fig.add_hline(y=0, line_dash="solid", line_color=BORDER, line_width=1)
    fig.add_vline(x=0, line_dash="dot",   line_color=BORDER, line_width=1)

    fig.update_layout(
        paper_bgcolor=BG, plot_bgcolor=BG,
        font={"family": FONT_SANS, "color": WHITE},
        margin={"t": 20, "b": 40, "l": 20, "r": 20},
        height=260,
        legend={
            "bgcolor": SURFACE2, "bordercolor": BORDER, "borderwidth": 1,
            "font": {"size": 11},
        },
        xaxis={
            "gridcolor": BORDER,
            "ticksuffix": "%",
            "tickfont": {"size": 11, "color": SLATE},
            "title": {"text": "Price Change %", "font": {"color": SLATE, "size": 11}},
            "zeroline": False,
        },
        yaxis={
            "gridcolor": BORDER,
            "ticksuffix": "%",
            "tickfont": {"size": 11, "color": SLATE},
            "title": {"text": "Change vs Baseline", "font": {"color": SLATE, "size": 11}},
            "zeroline": False,
        },
        hovermode="x unified",
    )
    return fig


def build_price_ladder_chart(category):
    """
    Dot-plot price ladder: our price vs competitors, overlaid with
    the elasticity-derived optimal pricing band.
    """
    row = PRICE_LADDER_DF[PRICE_LADDER_DF["category"] == category]
    if row.empty:
        return go.Figure()
    row = row.iloc[0]

    our_price   = row["our_price"]
    band_lo     = row["band_lower"]
    band_hi     = row["band_upper"]
    our_vs_med  = row["our_vs_median_pct"]

    comp_prices = {c: row[f"price_{c.replace(' ','')}"] for c in COMPETITORS}
    all_prices  = list(comp_prices.values()) + [our_price]
    x_min       = min(all_prices) * 0.88
    x_max       = max(all_prices) * 1.12

    fig = go.Figure()

    # Optimal band shading
    fig.add_vrect(
        x0=band_lo, x1=band_hi,
        fillcolor=TEAL, opacity=0.08,
        layer="below", line_width=0,
    )
    fig.add_vline(x=band_lo, line_dash="dash", line_color=TEAL, line_width=1,
                  annotation_text="Band Low", annotation_font={"color": TEAL, "size": 9},
                  annotation_position="top left")
    fig.add_vline(x=band_hi, line_dash="dash", line_color=TEAL, line_width=1,
                  annotation_text="Band High", annotation_font={"color": TEAL, "size": 9},
                  annotation_position="top right")

    # Competitor dots
    y_positions = list(range(len(COMPETITORS)))
    comp_names  = list(comp_prices.keys())
    comp_vals   = list(comp_prices.values())

    fig.add_trace(go.Scatter(
        x=comp_vals,
        y=comp_names,
        mode="markers+text",
        name="Competitors",
        marker={"size": 12, "color": SLATE, "symbol": "circle",
                "line": {"color": BG, "width": 2}},
        text=[f"${v:,.0f}" for v in comp_vals],
        textposition="top center",
        textfont={"size": 9, "color": SLATE, "family": FONT_MONO},
        hovertemplate="%{y}: $%{x:,.2f}<extra></extra>",
    ))

    # Our price — prominent
    fig.add_trace(go.Scatter(
        x=[our_price],
        y=["◈ Our Price"],
        mode="markers+text",
        name="Our Price",
        marker={"size": 18, "color": GOLD, "symbol": "diamond",
                "line": {"color": BG, "width": 2}},
        text=[f"${our_price:,.0f}"],
        textposition="top center",
        textfont={"size": 11, "color": GOLD, "family": FONT_MONO},
        hovertemplate=f"Our avg unit price: ${our_price:,.2f}<extra></extra>",
    ))

    # Market median reference
    fig.add_vline(x=row["market_median"], line_dash="dot", line_color=SLATE, line_width=1,
                  annotation_text=f"Market median ${row['market_median']:,.0f}",
                  annotation_font={"color": SLATE, "size": 9},
                  annotation_position="bottom right")

    fig.update_layout(
        paper_bgcolor=BG, plot_bgcolor=BG,
        font={"family": FONT_SANS, "color": WHITE},
        margin={"t": 30, "b": 30, "l": 20, "r": 20},
        height=310,
        legend={
            "bgcolor": SURFACE2, "bordercolor": BORDER, "borderwidth": 1,
            "font": {"size": 11},
        },
        xaxis={
            "gridcolor": BORDER, "tickprefix": "$",
            "tickfont": {"size": 10, "color": SLATE},
            "range": [x_min, x_max],
            "title": {"text": "Average Unit Price", "font": {"color": SLATE, "size": 11}},
        },
        yaxis={"tickfont": {"size": 11, "color": WHITE}, "gridcolor": BORDER},
        hovermode="closest",
    )
    return fig


# ── KPI blocks ────────────────────────────────────────────────────────────────

def kpi(label, value, color=WHITE, sub=None):
    children = [
        html.Div(label, style={"fontSize": "10px", "color": SLATE,
                                "fontFamily": FONT_MONO, "letterSpacing": "0.1em",
                                "textTransform": "uppercase", "marginBottom": "6px"}),
        html.Div(value, style={"fontSize": "22px", "fontWeight": "700",
                                "color": color, "fontFamily": FONT_MONO, "lineHeight": "1.1"}),
    ]
    if sub:
        children.append(html.Div(sub, style={
            "fontSize": "11px", "color": SLATE, "marginTop": "5px", "fontFamily": FONT_SANS
        }))
    return html.Div(children, style={
        "background": SURFACE2,
        "border": f"1px solid {BORDER}",
        "borderRadius": "8px",
        "padding": "16px 20px",
        "flex": "1", "minWidth": "140px",
    })


def verdict_badge(verdict_tuple):
    label, text = verdict_tuple
    color_map = {"WIN": TEAL, "MIXED": WARN, "AVOID": CRIMSON}
    color = color_map.get(label, SLATE)
    return html.Div([
        html.Span(f"◈ {label}", style={
            "fontFamily": FONT_MONO, "fontSize": "13px", "fontWeight": "700",
            "color": color, "marginRight": "12px",
        }),
        html.Span(text, style={"fontSize": "12px", "color": SLATE, "fontFamily": FONT_SANS}),
    ], style={
        "padding": "12px 18px",
        "background": SURFACE2,
        "border": f"1px solid {color}",
        "borderRadius": "8px",
        "marginTop": "14px",
    })


# ── App layout ────────────────────────────────────────────────────────────────

app = dash.Dash(
    __name__,
    external_stylesheets=[
        "https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;600&family=IBM+Plex+Sans:wght@300;400;600&display=swap"
    ],
    title="Price Elasticity Simulator",
    suppress_callback_exceptions=True,
)

# Default simulation
_default_cat = CATEGORIES[2] if len(CATEGORIES) > 2 else CATEGORIES[0]  # Industrial Pumps
_default_margin = CAT_MARGINS.get(_default_cat, 0.22)
_default_sim = simulate_price_change(ELASTICITY[_default_cat], 8.0, _default_margin)

app.layout = html.Div(style={
    "backgroundColor": BG,
    "minHeight": "100vh",
    "padding": "32px 40px",
    "fontFamily": FONT_SANS,
    "color": WHITE,
    "maxWidth": "1400px",
    "margin": "0 auto",
}, children=[

    # Header
    html.Div([
        html.Div([
            html.Span("◈ ", style={"color": GOLD, "fontSize": "22px"}),
            html.Span("PRICE ELASTICITY SIMULATOR", style={
                "fontFamily": FONT_MONO, "fontSize": "22px",
                "fontWeight": "600", "letterSpacing": "0.15em", "color": WHITE,
            }),
        ]),
        html.Div(
            "If we raise prices by 8% and lose 4% of units, are we better off? Here's the live calculator.",
            style={"fontFamily": FONT_SANS, "fontSize": "14px", "color": SLATE,
                   "marginTop": "6px", "fontStyle": "italic"}
        ),
    ], style={"marginBottom": "28px", "borderBottom": f"1px solid {BORDER}", "paddingBottom": "20px"}),

    # ── Section 1: Elasticity Coefficients ──
    html.Div([
        html.Div("01 / ELASTICITY COEFFICIENTS", style=SECTION_LABEL),
        html.Div(
            "Log-log (double-log) OLS regression: ln(Q) = α + β·ln(P) + γ·trend + ε. "
            "β is the price elasticity coefficient. Diamonds (◈) indicate statistical significance at p < 0.05. "
            "Confidence intervals shown at 95%. A time trend control isolates price effects from secular volume growth.",
            style=SECTION_SUB,
        ),
        dcc.Graph(id="elasticity-forest", figure=build_elasticity_chart(),
                  config={"displayModeBar": False}),
        html.Div([
            html.Div([
                html.Div([
                    html.Span(f"{ELASTICITY[c]['elasticity']:+.3f}", style={
                        "fontFamily": FONT_MONO, "fontSize": "18px", "fontWeight": "700",
                        "color": CATEGORY_COLORS.get(c, SLATE),
                    }),
                    html.Div(c, style={"fontSize": "10px", "color": SLATE, "fontFamily": FONT_MONO,
                                       "letterSpacing": "0.06em", "marginTop": "2px"}),
                    html.Div(ELASTICITY[c]["elasticity_label"], style={
                        "fontSize": "10px", "color": TEAL if ELASTICITY[c]["significant"] else BORDER,
                        "marginTop": "4px",
                    }),
                ], style={
                    "padding": "14px 18px",
                    "background": SURFACE2,
                    "border": f"1px solid {CATEGORY_COLORS.get(c, BORDER)}",
                    "borderRadius": "8px",
                    "flex": "1", "minWidth": "140px",
                })
                for c in CATEGORIES
            ], style={"display": "flex", "gap": "12px", "flexWrap": "wrap", "marginTop": "18px"}),
        ]),
    ], style=CARD),

    # ── Section 2: Scenario Planner ──
    html.Div([
        html.Div("02 / SCENARIO PLANNER", style=SECTION_LABEL),
        html.Div(
            "Select a product category and move the price change slider. Revenue, volume, and gross profit "
            "update in real time using the estimated elasticity coefficient.",
            style=SECTION_SUB,
        ),

        # Controls row
        html.Div([
            html.Div([
                html.Div("Category", style={"fontSize": "10px", "color": SLATE,
                                             "fontFamily": FONT_MONO, "marginBottom": "8px",
                                             "letterSpacing": "0.08em"}),
                dcc.Dropdown(
                    id="scenario-category",
                    options=[{"label": c, "value": c} for c in CATEGORIES],
                    value=_default_cat,
                    clearable=False,
                    style={"width": "240px", "fontSize": "13px"},
                ),
            ], style={"flex": "0 0 auto"}),

            html.Div([
                html.Div(id="slider-label", style={
                    "fontSize": "10px", "color": SLATE, "fontFamily": FONT_MONO,
                    "letterSpacing": "0.08em", "marginBottom": "8px",
                }),
                dcc.Slider(
                    id="price-change-slider",
                    min=-20, max=30, step=0.5, value=8,
                    marks={i: {"label": f"{i:+.0f}%",
                               "style": {"color": SLATE, "fontSize": "10px", "fontFamily": FONT_MONO}}
                           for i in range(-20, 31, 5)},
                    tooltip={"placement": "bottom", "always_visible": False},
                ),
            ], style={"flex": "1", "minWidth": "300px"}),
        ], style={"display": "flex", "gap": "32px", "alignItems": "flex-start",
                  "marginBottom": "24px", "flexWrap": "wrap"}),

        # KPI row
        html.Div(id="scenario-kpis", style={"display": "flex", "gap": "12px",
                                              "marginBottom": "20px", "flexWrap": "wrap"}),

        # Verdict
        html.Div(id="scenario-verdict"),

        # Charts row
        html.Div([
            html.Div([
                html.Div("Baseline vs scenario comparison",
                          style={"fontFamily": FONT_MONO, "fontSize": "10px",
                                  "color": SLATE, "letterSpacing": "0.06em", "marginBottom": "12px"}),
                dcc.Graph(id="scenario-bars", config={"displayModeBar": False}),
            ], style={"flex": "1", "minWidth": "360px"}),

            html.Div([
                html.Div("Revenue and GP response across all price points",
                          style={"fontFamily": FONT_MONO, "fontSize": "10px",
                                  "color": SLATE, "letterSpacing": "0.06em", "marginBottom": "12px"}),
                dcc.Graph(id="revenue-curve", config={"displayModeBar": False}),
            ], style={"flex": "1", "minWidth": "360px"}),
        ], style={"display": "flex", "gap": "20px", "flexWrap": "wrap"}),

        # Elasticity note
        html.Div(id="elasticity-note", style={
            "marginTop": "14px",
            "padding": "12px 18px",
            "background": SURFACE2,
            "borderLeft": f"3px solid {GOLD}",
            "borderRadius": "0 6px 6px 0",
            "fontSize": "12px",
            "color": SLATE,
            "fontFamily": FONT_SANS,
            "lineHeight": "1.6",
        }),
    ], style=CARD),

    # ── Section 3: Price Ladder ──
    html.Div([
        html.Div("03 / PRICE LADDER", style=SECTION_LABEL),
        html.Div(
            "Competitive price positioning mapped against the elasticity-derived optimal pricing band (shaded). "
            "The band represents the price range where revenue is within the elasticity-implied maximum. "
            "Competitor prices are representative market estimates.",
            style=SECTION_SUB,
        ),
        html.Div([
            html.Span("Category: ", style={"color": SLATE, "fontSize": "11px", "fontFamily": FONT_MONO}),
            dcc.RadioItems(
                id="ladder-category",
                options=[{"label": c, "value": c} for c in CATEGORIES],
                value=_default_cat,
                inline=True,
                labelStyle={"marginRight": "18px", "fontSize": "12px",
                             "fontFamily": FONT_MONO, "color": WHITE, "cursor": "pointer"},
                inputStyle={"marginRight": "6px", "accentColor": GOLD},
            ),
        ], style={"marginBottom": "16px"}),

        html.Div([
            html.Div([
                dcc.Graph(id="price-ladder-chart", config={"displayModeBar": False}),
            ], style={"flex": "2", "minWidth": "400px"}),

            html.Div(id="ladder-summary", style={"flex": "1", "minWidth": "240px"}),
        ], style={"display": "flex", "gap": "24px", "alignItems": "flex-start", "flexWrap": "wrap"}),
    ], style=CARD),

    # Footer
    html.Div(
        "KM Mokoena · Price Elasticity Simulator · github.com/The-House-Of-Kgosi",
        style={
            "textAlign": "center", "color": SLATE, "fontSize": "11px",
            "fontFamily": FONT_MONO, "padding": "24px 0 8px",
            "borderTop": f"1px solid {BORDER}", "letterSpacing": "0.08em",
        }
    ),
])


# ── Callbacks ─────────────────────────────────────────────────────────────────

@app.callback(
    Output("slider-label", "children"),
    Output("scenario-kpis", "children"),
    Output("scenario-verdict", "children"),
    Output("scenario-bars", "figure"),
    Output("revenue-curve", "figure"),
    Output("elasticity-note", "children"),
    Input("scenario-category", "value"),
    Input("price-change-slider", "value"),
)
def update_scenario(category, price_change):
    if category not in ELASTICITY:
        return [dash.no_update] * 6

    res    = ELASTICITY[category]
    margin = CAT_MARGINS.get(category, 0.22)
    sim    = simulate_price_change(res, price_change, margin)
    e      = res["elasticity"]

    slider_label = f"Price change: {price_change:+.1f}%   →   Predicted volume Δ: {sim['qty_change_pct']:+.2f}%"

    kpis = [
        kpi("Price Δ", f"{price_change:+.1f}%",
            TEAL if price_change > 0 else CRIMSON),
        kpi("Volume Δ", f"{sim['qty_change_pct']:+.2f}%",
            TEAL if sim["qty_change_pct"] > 0 else CRIMSON,
            f"β = {e:.3f}"),
        kpi("Revenue Δ", f"{sim['revenue_change_pct']:+.1f}%",
            TEAL if sim["revenue_positive"] else CRIMSON,
            f"${sim['new_revenue']:,.0f}"),
        kpi("Gross Profit Δ", f"{sim['gp_change_pct']:+.1f}%",
            TEAL if sim["gp_positive"] else CRIMSON,
            f"${sim['new_gross_profit']:,.0f}"),
        kpi("New Margin %", f"{sim['new_margin_pct']:.1f}%",
            TEAL if sim["new_margin_pct"] > sim["base_margin_pct"] else WARN,
            f"was {sim['base_margin_pct']:.1f}%"),
    ]

    verdict  = verdict_badge(sim["verdict"])
    bars     = build_scenario_waterfall(sim)
    curve    = build_revenue_curve(category)

    sig_note = (
        f"⚠ Note: The {category} elasticity coefficient (β = {e:.3f}) is "
        f"{'statistically significant (p < 0.05)' if res['significant'] else 'not statistically significant (p = ' + str(res['p_value']) + ')'} "
        f"with R² = {res['r_squared']:.3f}. "
        f"{'Simulations are based on a well-fitted model.' if res['significant'] else 'Treat simulations as directional. More observations would improve confidence.'}"
    )

    return slider_label, kpis, verdict, bars, curve, sig_note


@app.callback(
    Output("price-ladder-chart", "figure"),
    Output("ladder-summary", "children"),
    Input("ladder-category", "value"),
)
def update_ladder(category):
    fig = build_price_ladder_chart(category)

    row = PRICE_LADDER_DF[PRICE_LADDER_DF["category"] == category]
    if row.empty:
        return fig, html.Div()
    row = row.iloc[0]

    res = ELASTICITY.get(category, {})
    position = "above" if row["our_vs_median_pct"] > 0 else "below"
    pos_color = WARN if row["our_vs_median_pct"] > 0 else TEAL

    summary = html.Div([
        html.Div("Positioning Summary", style={
            "fontFamily": FONT_MONO, "fontSize": "10px", "color": GOLD,
            "letterSpacing": "0.1em", "marginBottom": "16px",
        }),
        html.Div([
            html.Div("Our avg unit price", style={"fontSize": "10px", "color": SLATE, "fontFamily": FONT_MONO}),
            html.Div(f"${row['our_price']:,.2f}", style={"fontSize": "20px", "fontFamily": FONT_MONO,
                                                           "fontWeight": "700", "color": GOLD}),
        ], style={"marginBottom": "14px"}),
        html.Div([
            html.Div("vs market median", style={"fontSize": "10px", "color": SLATE, "fontFamily": FONT_MONO}),
            html.Div(f"{row['our_vs_median_pct']:+.1f}%", style={
                "fontSize": "18px", "fontFamily": FONT_MONO, "fontWeight": "700", "color": pos_color
            }),
            html.Div(f"We price {position} the market median", style={
                "fontSize": "11px", "color": SLATE, "marginTop": "2px"
            }),
        ], style={"marginBottom": "14px"}),
        html.Div([
            html.Div("Elasticity-derived band", style={"fontSize": "10px", "color": SLATE, "fontFamily": FONT_MONO}),
            html.Div(f"${row['band_lower']:,.0f} — ${row['band_upper']:,.0f}", style={
                "fontSize": "14px", "fontFamily": FONT_MONO, "color": TEAL, "fontWeight": "600"
            }),
            html.Div("Range where revenue is near-optimal given β", style={
                "fontSize": "11px", "color": SLATE, "marginTop": "2px"
            }),
        ], style={"marginBottom": "14px"}),
        html.Div([
            html.Div("Elasticity coefficient", style={"fontSize": "10px", "color": SLATE, "fontFamily": FONT_MONO}),
            html.Div(f"β = {res.get('elasticity', 'N/A')}", style={
                "fontSize": "16px", "fontFamily": FONT_MONO, "color": CATEGORY_COLORS.get(category, WHITE)
            }),
            html.Div(res.get("pricing_implication", ""), style={
                "fontSize": "11px", "color": SLATE, "marginTop": "4px", "lineHeight": "1.5"
            }),
        ]),
    ], style={
        "padding": "20px",
        "background": SURFACE2,
        "border": f"1px solid {BORDER}",
        "borderRadius": "8px",
    })

    return fig, summary


if __name__ == "__main__":
    app.run(debug=False, port=8051)
