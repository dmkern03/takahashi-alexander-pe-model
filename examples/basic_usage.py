"""
Basic Usage — Takahashi-Alexander PE Cash Flow Model
=====================================================
Demonstrates single-fund modeling with preset parameters,
custom parameters, and key metric extraction.
"""

from pe_model import TakahashiAlexanderModel, from_preset, FUND_PRESETS

# ──────────────────────────────────────────────────────────────────────
#  Example 1: Using a preset (recommended starting point)
# ──────────────────────────────────────────────────────────────────────
print("=" * 60)
print("Example 1: PE Buyout Fund (Preset)")
print("=" * 60)

fund = from_preset(
    "pe_buyout",
    commitment=10_000_000,      # $10M commitment
    fund_name="Acme Capital Fund III",
    vintage_year=2024,
)

result = fund.run()
m = result.metrics

print(f"\n📊 {fund.fund_name}")
print(f"   Commitment:    ${m['commitment']:,.0f}")
print(f"   IRR:           {m['irr']:.1%}")
print(f"   TVPI:          {m['tvpi']:.2f}x")
print(f"   DPI:           {m['dpi']:.2f}x")
print(f"   RVPI:          {m['rvpi']:.2f}x")
print(f"   PICC:          {m['picc']:.1%}  (% of commitment called)")
print(f"   Breakeven:     Year {m['breakeven_year']}")
print(f"   Peak Drawdown: ${m['peak_drawdown']:,.0f} (Year {m['peak_drawdown_year']})")
print(f"   Total Called:  ${m['total_contributions']:,.0f}")
print(f"   Total Returned:${m['total_distributions']:,.0f}")

print("\n📅 Annual Cash Flows:")
annual = result.annual
print(annual[["year", "contribution", "distribution", "net_cf", "nav", "dpi", "rvpi", "tvpi"]].to_string(index=False))


# ──────────────────────────────────────────────────────────────────────
#  Example 2: Custom parameters
# ──────────────────────────────────────────────────────────────────────
print("\n\n" + "=" * 60)
print("Example 2: Custom Venture Capital Fund")
print("=" * 60)

vc_fund = TakahashiAlexanderModel(
    commitment=25_000_000,       # $25M
    rate_contribution=0.18,      # 18% RC (slower deployment)
    rate_distribution=0.04,      # 4% RD (VC holds longer)
    growth_rate=0.25,            # 25% growth (aggressive VC target)
    yield_rate=0.00,
    fund_life=12,                # 12-year fund life
    bow=1.5,
    fund_name="Velocity Ventures Fund II",
    fund_type="venture_capital",
    vintage_year=2024,
)

r = vc_fund.run()
m = r.metrics
irr_str = f"{m['irr']:.1%}" if m['irr'] else "N/A"
print(f"\n📊 {vc_fund.fund_name}")
print(f"   IRR:  {irr_str}")
print(f"   TVPI: {m['tvpi']:.2f}x")
print(f"   DPI:  {m['dpi']:.2f}x")

# Quarterly interpolation for smoother chart data
quarterly = vc_fund.to_quarterly()
print(f"\n📈 Quarterly NAV (first 8 quarters):")
print(quarterly[["label", "nav", "net_cf"]].head(8).to_string(index=False))


# ──────────────────────────────────────────────────────────────────────
#  Example 3: Compare all presets
# ──────────────────────────────────────────────────────────────────────
print("\n\n" + "=" * 60)
print("Example 3: Comparing All Fund Type Presets ($10M each)")
print("=" * 60)
print(f"\n{'Type':<22} {'IRR':>7} {'TVPI':>7} {'DPI':>7} {'Breakeven':>11}")
print("-" * 60)
for key in FUND_PRESETS:
    f = from_preset(key, commitment=10_000_000)
    m = f.run().metrics
    irr_str = f"{m['irr']:.1%}" if m["irr"] else "N/A"
    bk = f"Year {m['breakeven_year']}" if m["breakeven_year"] else "—"
    print(f"{FUND_PRESETS[key]['label']:<22} {irr_str:>7} {m['tvpi']:>6.2f}x {m['dpi']:>6.2f}x {bk:>11}")
