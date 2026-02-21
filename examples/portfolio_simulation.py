"""
Portfolio Simulation — Takahashi-Alexander PE Cash Flow Model
=============================================================
Demonstrates multi-fund portfolio aggregation and Monte Carlo simulation.
"""

import numpy as np
from pe_model import PEPortfolio, MonteCarloSimulator, from_preset, sensitivity_analysis

# ──────────────────────────────────────────────────────────────────────
#  Example 1: Diversified PE Portfolio
# ──────────────────────────────────────────────────────────────────────
print("=" * 65)
print("Example 1: Diversified PE Program ($100M Total Commitment)")
print("=" * 65)

portfolio = PEPortfolio(portfolio_name="2024 PE Program")

portfolio.add_fund(from_preset("pe_buyout",       50_000_000, "Buyout Fund A"),  weight=1.0)
portfolio.add_fund(from_preset("venture_capital",  20_000_000, "VC Fund B"),      weight=1.0)
portfolio.add_fund(from_preset("real_assets",      20_000_000, "Infra Fund C"),   weight=1.0)
portfolio.add_fund(from_preset("private_credit",   10_000_000, "Credit Fund D"),  weight=1.0)

result = portfolio.aggregate()
m = result.metrics
irr_str = f"{m['irr']:.1%}" if m["irr"] else "N/A"

print(f"\n📊 Portfolio: {portfolio.portfolio_name}")
print(f"   Total Commitment: ${m['commitment']:,.0f}")
print(f"   Funds:            {m['fund_count']}")
print(f"   IRR:              {irr_str}")
print(f"   TVPI:             {m['tvpi']:.2f}x")
print(f"   DPI:              {m['dpi']:.2f}x")
print(f"   Total Called:     ${m['total_contributions']:,.0f}")
print(f"   Total Returned:   ${m['total_distributions']:,.0f}")

print("\n📅 Portfolio Cash Flows (Annual):")
print(result.annual[["year","contribution","distribution","net_cf","nav","tvpi"]].to_string(index=False))


# ──────────────────────────────────────────────────────────────────────
#  Example 2: Monte Carlo Simulation
# ──────────────────────────────────────────────────────────────────────
print("\n\n" + "=" * 65)
print("Example 2: Monte Carlo Simulation (2,000 runs)")
print("=" * 65)

base_fund = from_preset("pe_buyout", commitment=10_000_000)
simulator = MonteCarloSimulator(base_fund, n_simulations=2000)

mc_result = simulator.run(
    param_ranges={
        "growth_rate":       {"std": 0.06},    # ±6% std dev on growth assumption
        "rate_distribution": {"std": 0.03},    # ±3% std dev on distribution pace
        "rate_contribution": {"std": 0.05},    # ±5% std dev on contribution rate
        "bow":               {"std": 0.50},    # ±0.5 std dev on bow shape
    },
    seed=42,
)

s = mc_result.summary
print(f"\n📊 IRR Distribution ({s['n_simulations']:,} simulations):")
print(f"   P5:   {s['irr_p5']:.1%}")
print(f"   P25:  {s['irr_p25']:.1%}")
print(f"   P50:  {s['irr_p50']:.1%}  ← Median")
print(f"   P75:  {s['irr_p75']:.1%}")
print(f"   P95:  {s['irr_p95']:.1%}")

print(f"\n📊 TVPI Distribution:")
print(f"   P5:   {s['tvpi_p5']:.2f}x")
print(f"   P25:  {s['tvpi_p25']:.2f}x")
print(f"   P50:  {s['tvpi_p50']:.2f}x  ← Median")
print(f"   P75:  {s['tvpi_p75']:.2f}x")
print(f"   P95:  {s['tvpi_p95']:.2f}x")

print(f"\n📊 Probability Summary:")
print(f"   P(IRR > 10%):  {s['prob_irr_gt_10']:.0%}")
print(f"   P(IRR > 15%):  {s['prob_irr_gt_15']:.0%}")
print(f"   P(IRR > 20%):  {s['prob_irr_gt_20']:.0%}")
print(f"   P(TVPI > 2x):  {s['prob_tvpi_gt_2']:.0%}")
print(f"   P(Loss):       {s['prob_loss']:.0%}")

# NAV fan chart data (percentile bands by year)
nav_pct = mc_result.percentiles["nav"]
print(f"\n📊 NAV Percentile Bands (Year 5):")
for p in [5, 25, 50, 75, 95]:
    val = float(nav_pct.loc[p, "year_5"])
    print(f"   P{p:2d}:  ${val:,.0f}")


# ──────────────────────────────────────────────────────────────────────
#  Example 3: Sensitivity Analysis — Impact of Growth Rate on IRR/TVPI
# ──────────────────────────────────────────────────────────────────────
print("\n\n" + "=" * 65)
print("Example 3: Sensitivity Analysis — Growth Rate Impact")
print("=" * 65)

base = from_preset("pe_buyout", commitment=10_000_000)
df = sensitivity_analysis(base, param="growth_rate")

print(f"\n{'Growth Rate':>12} {'IRR':>8} {'TVPI':>8} {'DPI':>8} {'Breakeven':>11}")
print("-" * 55)
for _, row in df.iterrows():
    irr_str = f"{row['irr']:.1%}" if row["irr"] else "N/A"
    bk = f"Year {int(row['breakeven_year'])}" if row["breakeven_year"] else "—"
    print(f"{row['growth_rate']:>11.0%}  {irr_str:>8} {row['tvpi']:>7.2f}x {row['dpi']:>7.2f}x {bk:>11}")


# ──────────────────────────────────────────────────────────────────────
#  Example 4: Pacing Analysis — Multi-year commitment program
# ──────────────────────────────────────────────────────────────────────
print("\n\n" + "=" * 65)
print("Example 4: Commitment Pacing — 5-Year Deployment Program")
print("=" * 65)

# LP commits to $10M PE fund each year from 2024–2028
program = PEPortfolio("5-Year PE Pacing Program")
for vintage in range(2024, 2029):
    fund = from_preset(
        "pe_buyout",
        commitment=10_000_000,
        fund_name=f"Vintage {vintage} Fund",
        vintage_year=vintage,
    )
    program.add_fund(fund)

agg = program.aggregate()
m = agg.metrics
irr_str = f"{m['irr']:.1%}" if m["irr"] else "N/A"
print(f"\n📊 Total program: ${m['commitment']:,.0f} across {m['fund_count']} vintage years")
print(f"   Blended IRR:  {irr_str}")
print(f"   TVPI:         {m['tvpi']:.2f}x")
print(f"   Total Called: ${m['total_contributions']:,.0f}")
print(f"   Total Dists.: ${m['total_distributions']:,.0f}")
