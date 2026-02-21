# 📈 Takahashi-Alexander PE Cash Flow Model

[![Python](https://img.shields.io/badge/Python-3.9%2B-blue?logo=python)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![NumPy](https://img.shields.io/badge/NumPy-1.24%2B-orange)](https://numpy.org/)
[![SciPy](https://img.shields.io/badge/SciPy-1.10%2B-blue)](https://scipy.org/)

A clean, well-documented Python implementation of the **Takahashi-Alexander** parametric model for private equity fund cash flow forecasting — the gold standard framework used by institutional LPs, endowments, and fund-of-funds managers worldwide.

> **Reference:** Takahashi, D., & Alexander, S. (2002). *Illiquid Alternative Asset Fund Modeling.* Journal of Portfolio Management, 28(2), 90–100.

---

## 🎯 What This Does

Models the complete lifecycle of an illiquid alternative asset fund from an LP's perspective:

- **Capital Calls** — When and how much the fund calls from committed capital
- **Distributions** — When and how much the fund returns to LPs
- **NAV Trajectory** — Portfolio value over the fund's life (the J-curve)
- **Performance Metrics** — IRR, TVPI, DPI, RVPI, PICC

Built-in support for:
- 📊 **6 fund type presets** (PE Buyout, Venture Capital, Real Assets, Private Credit, Growth Equity, Fund of Funds)
- 🎲 **Monte Carlo simulation** with configurable parameter uncertainty
- 📁 **Portfolio aggregation** across multiple funds
- 🔬 **Sensitivity analysis** — one-at-a-time parameter sweeps
- 📤 **Quarterly interpolation** for smoother charting

---

## 🚀 Quick Start

```python
from pe_model import from_preset, TakahashiAlexanderModel, MonteCarloSimulator

# Create a PE Buyout fund using preset parameters
fund = from_preset(
    "pe_buyout",
    commitment=10_000_000,      # $10M committed
    fund_name="Acme PE Fund III",
    vintage_year=2024,
)

# Run the model
result = fund.run()
metrics = result.metrics

print(f"IRR:  {metrics['irr']:.1%}")       # e.g. 14.5%
print(f"TVPI: {metrics['tvpi']:.2f}x")     # e.g. 1.97x
print(f"DPI:  {metrics['dpi']:.2f}x")      # e.g. 1.97x
print(result.annual)                        # Year-by-year DataFrame
```

---

## 📦 Installation

```bash
pip install numpy pandas scipy openpyxl
```

Then clone or download `pe_model.py` — it's a single-file module with no additional dependencies beyond the above.

---

## ⚙️ Model Parameters

| Parameter | Symbol | Description | PE Buyout Typical |
|-----------|--------|-------------|-------------------|
| `commitment` | C | Total committed capital ($) | Any amount |
| `rate_contribution` | RC | Annual rate at which uncalled capital is drawn down | 25% |
| `rate_distribution` | RD | Annual rate at which NAV is distributed to LPs | 10% |
| `growth_rate` | G | Annual portfolio appreciation | 13% |
| `yield_rate` | Y | Annual income yield (interest, dividends) | 0% |
| `fund_life` | L | Total fund lifespan in years | 10 |
| `bow` | BOW | Contribution timing shape factor (higher = front-loaded) | 2.5 |

### The Bow Parameter

The bow factor is the most distinctive feature of the model. It shapes the capital call curve by modifying the effective contribution rate based on remaining uncalled capital:

```
contribution(t) = RC × uncalled(t-1) × (uncalled(t-1) / commitment)^(bow-1)
```

- `bow > 1`: Front-loaded calls (realistic for most PE funds — bulk of capital called in years 1–3)
- `bow = 1`: Linear depletion of uncalled capital
- `bow < 1`: Back-loaded calls (unusual, but models some infrastructure strategies)

---

## 📊 Fund Type Presets

| Preset | RC | RD | G | Y | Life | Bow | Target Returns |
|--------|----|----|---|---|------|-----|----------------|
| `pe_buyout` | 25% | 10% | 13% | 0% | 10yr | 2.5 | 2.0–2.5x / 15–20% IRR |
| `venture_capital` | 20% | 5% | 20% | 0% | 12yr | 1.5 | 3.0x+ TVPI |
| `real_assets` | 20% | 15% | 8% | 4% | 12yr | 1.5 | 1.5–1.8x TVPI |
| `private_credit` | 35% | 25% | 10% | 8% | 7yr | 2.0 | 1.4–1.6x / 10–12% IRR |
| `growth_equity` | 25% | 8% | 17% | 0% | 10yr | 2.0 | 2.5–3.0x TVPI |
| `fund_of_funds` | 20% | 8% | 11% | 0% | 12yr | 1.5 | 1.6–2.0x TVPI |

---

## 💡 Examples

### Custom Parameters

```python
from pe_model import TakahashiAlexanderModel

fund = TakahashiAlexanderModel(
    commitment=50_000_000,      # $50M
    rate_contribution=0.30,     # 30% RC
    rate_distribution=0.08,     # 8% RD
    growth_rate=0.15,           # 15% annual growth
    yield_rate=0.00,
    fund_life=10,
    bow=2.5,
    fund_name="Custom Growth Fund",
    fund_type="growth_equity",
    vintage_year=2024,
)

result = fund.run()
print(result.annual[["year", "contribution", "distribution", "nav", "tvpi"]])
```

### Portfolio Aggregation

```python
from pe_model import PEPortfolio, from_preset

portfolio = PEPortfolio(portfolio_name="Diversified PE Program")
portfolio.add_fund(from_preset("pe_buyout",       50_000_000), weight=0.5)
portfolio.add_fund(from_preset("venture_capital",  20_000_000), weight=0.2)
portfolio.add_fund(from_preset("real_assets",      30_000_000), weight=0.3)

result = portfolio.aggregate()
print(f"Portfolio IRR:  {result.metrics['irr']:.1%}")
print(f"Portfolio TVPI: {result.metrics['tvpi']:.2f}x")
```

### Monte Carlo Simulation

```python
from pe_model import from_preset, MonteCarloSimulator
import numpy as np

fund = from_preset("pe_buyout", commitment=10_000_000)
simulator = MonteCarloSimulator(fund, n_simulations=2000)

result = simulator.run(
    param_ranges={
        "growth_rate":       {"std": 0.06},   # ±6% std dev on growth
        "rate_distribution": {"std": 0.03},
        "bow":               {"std": 0.50},
    },
    seed=42,
)

s = result.summary
print(f"IRR  — P25: {s['irr_p25']:.1%} | P50: {s['irr_p50']:.1%} | P75: {s['irr_p75']:.1%}")
print(f"TVPI — P25: {s['tvpi_p25']:.2f}x | P50: {s['tvpi_p50']:.2f}x | P75: {s['tvpi_p75']:.2f}x")
print(f"P(IRR > 15%): {s['prob_irr_gt_15']:.0%}")
print(f"P(Loss):      {s['prob_loss']:.0%}")
```

### Sensitivity Analysis

```python
from pe_model import from_preset, sensitivity_analysis

fund = from_preset("pe_buyout", commitment=10_000_000)
df = sensitivity_analysis(fund, param="growth_rate")

print(df[["growth_rate", "irr", "tvpi"]].to_string(index=False))
```

---

## 🔢 Core Formulas

For each year **t = 1, 2, …, L**:

```
# Contribution (capital call) — bow factor shapes the timing curve
bow_factor   = (uncalled[t-1] / commitment)^(bow - 1)
contribution = RC × uncalled[t-1] × bow_factor
contribution = min(contribution, uncalled[t-1])

# NAV update (mid-year convention for contributions)
nav_mid      = nav[t-1] + contribution × 0.5
nav_appx     = nav_mid × (1 + G + Y)
nav_pre_dist = nav_appx + contribution × 0.5

# Distribution
distribution = (RD + Y) × nav_pre_dist
distribution = min(distribution, nav_pre_dist)

# Year-end state
nav[t]       = nav_pre_dist - distribution
uncalled[t]  = uncalled[t-1] - contribution
net_cf[t]    = distribution - contribution     # LP perspective
```

At fund termination, any remaining NAV is returned to LPs as a final distribution.

**Performance Metrics:**
```
IRR   = Rate that sets NPV of all LP cash flows to zero
TVPI  = (Total Distributions + Final NAV) / Total Contributions
DPI   = Total Distributions / Total Contributions
RVPI  = Final NAV / Total Contributions
PICC  = Total Contributions / Total Commitment
```

---

## 🌐 Interactive Web UI

This model is also available as a fully interactive web application with:
- Real-time J-curve visualization
- Monte Carlo fan charts
- Scenario management with comparison view
- Sensitivity analysis charts
- Export to CSV

Built with FastAPI + Plotly.js as part of the [Jarvis Portal](https://jarvis.dmksolution.com).

---

## 📁 Project Structure

```
takahashi-alexander-pe-model/
├── pe_model.py              # Core model (TakahashiAlexanderModel, PEPortfolio, MonteCarloSimulator)
├── requirements.txt         # Python dependencies
├── examples/
│   ├── basic_usage.py       # Simple single-fund example
│   ├── portfolio_simulation.py  # Multi-fund portfolio
│   └── monte_carlo_analysis.py  # Full Monte Carlo with visualizations
├── docs/
│   └── methodology.md       # Detailed methodology notes
├── LICENSE                  # MIT License
└── README.md
```

---

## 📖 Background & Citation

The Takahashi-Alexander model was developed by Dean Takahashi (Yale Investments Office) and Seth Alexander, and is the foundational framework for institutional private equity cash flow modeling.

> Takahashi, D., & Alexander, S. (2002). *Illiquid Alternative Asset Fund Modeling.* **Journal of Portfolio Management**, 28(2), 90–100.

The model is widely used by:
- Endowments and foundations managing PE allocations
- Fund-of-funds managers modeling portfolio cash flows
- Pension funds planning PE commitment pacing
- LP portfolio management teams

---

## 🤝 Contributing

Pull requests welcome. Please ensure all changes include tests and maintain the clean, well-documented style.

---

## 📄 License

MIT — free to use, modify, and distribute. Attribution appreciated.

---

*Built by [David Kern, CFA](https://www.linkedin.com/in/davidkerncfa) | [@dmkern03](https://github.com/dmkern03)*
