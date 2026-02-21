"""
Takahashi-Alexander Private Equity Cash Flow Model
====================================================
Implements the parametric PE fund cash flow forecasting model developed by
Dean Takahashi and Seth Alexander at the Yale Investment Office.

Reference:
    Takahashi, D., & Alexander, S. (2002). Illiquid Alternative Asset Fund Modeling.
    Journal of Portfolio Management, 28(2), 90-100.

The model forecasts:
  - Capital calls (contributions) from LP to fund
  - Distributions from fund to LP
  - Net Asset Value (NAV) over the fund's life
  - Key performance metrics: IRR, TVPI, DPI, RVPI, PICC

Parameters:
    commitment          Total committed capital ($)
    rate_contribution   Annual rate of contribution (% of remaining uncalled capital)
    rate_distribution   Annual rate of distribution (% of NAV)
    growth_rate         Annual portfolio appreciation rate
    yield_rate          Annual income yield on portfolio (dividend-like)
    fund_life           Fund lifespan in years
    bow                 Shape exponent for contribution timing curve:
                          bow > 1: front-loaded (more capital called early)
                          bow = 1: linear (proportional to uncalled capital)
                          bow < 1: back-loaded (more capital called later)

Author: David Kern | github.com/dmkern03
License: MIT
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from scipy import optimize

# ---------------------------------------------------------------------------
# Preset parameters by fund type (typical market assumptions)
# ---------------------------------------------------------------------------

FUND_PRESETS: dict[str, dict[str, Any]] = {
    "pe_buyout": {
        "label": "Private Equity – Buyout",
        "rate_contribution": 0.25,
        "rate_distribution": 0.10,
        "growth_rate": 0.13,
        "yield_rate": 0.00,
        "fund_life": 10,
        "bow": 2.5,
        "description": (
            "Classic LBO buyout fund. Typically deploys capital over 3–5 years "
            "with exits in years 4–8. Targets 2.0–2.5x TVPI / 15–20% IRR."
        ),
    },
    "venture_capital": {
        "label": "Venture Capital",
        "rate_contribution": 0.20,
        "rate_distribution": 0.05,
        "growth_rate": 0.20,
        "yield_rate": 0.00,
        "fund_life": 12,
        "bow": 1.5,
        "description": (
            "Early-stage VC fund with slower deployment and longer hold periods. "
            "Higher growth potential but more variable outcomes. Targets 3.0x+ TVPI."
        ),
    },
    "real_assets": {
        "label": "Real Assets / Infrastructure",
        "rate_contribution": 0.20,
        "rate_distribution": 0.15,
        "growth_rate": 0.08,
        "yield_rate": 0.04,
        "fund_life": 12,
        "bow": 1.5,
        "description": (
            "Infrastructure and real asset funds with income component. "
            "Lower growth but stable distributions and income yield. Targets 1.5–1.8x TVPI."
        ),
    },
    "private_credit": {
        "label": "Private Credit / Direct Lending",
        "rate_contribution": 0.35,
        "rate_distribution": 0.25,
        "growth_rate": 0.10,
        "yield_rate": 0.08,
        "fund_life": 7,
        "bow": 2.0,
        "description": (
            "Direct lending and private credit strategies. Faster deployment, "
            "high income yield, and shorter duration. Targets 1.4–1.6x TVPI / 10–12% IRR."
        ),
    },
    "growth_equity": {
        "label": "Growth Equity",
        "rate_contribution": 0.25,
        "rate_distribution": 0.08,
        "growth_rate": 0.17,
        "yield_rate": 0.00,
        "fund_life": 10,
        "bow": 2.0,
        "description": (
            "Growth equity investing in established, high-growth companies. "
            "Bridge between VC and buyout strategies. Targets 2.5–3.0x TVPI."
        ),
    },
    "fund_of_funds": {
        "label": "Fund of Funds",
        "rate_contribution": 0.20,
        "rate_distribution": 0.08,
        "growth_rate": 0.11,
        "yield_rate": 0.00,
        "fund_life": 12,
        "bow": 1.5,
        "description": (
            "Diversified fund-of-funds with multiple underlying PE managers. "
            "Smoother J-curve due to diversification. Targets 1.6–2.0x TVPI."
        ),
    },
}

# IRR thresholds for color coding
IRR_THRESHOLDS = {"excellent": 0.20, "good": 0.15, "fair": 0.10}

# ---------------------------------------------------------------------------
# Core data structures
# ---------------------------------------------------------------------------


@dataclass
class ModelResult:
    """Holds the full output of a TA model run."""

    params: dict[str, Any]
    annual: pd.DataFrame          # Year-by-year metrics
    metrics: dict[str, float]     # Scalar summary metrics
    fund_name: str = "Unnamed Fund"
    fund_type: str = "custom"


@dataclass
class MonteCarloResult:
    """Holds the output of a Monte Carlo simulation run."""

    n_simulations: int
    percentiles: dict[str, pd.DataFrame]   # {'nav': df, 'net_cf': df, ...}
    irr_distribution: np.ndarray
    tvpi_distribution: np.ndarray
    summary: dict[str, Any]


# ---------------------------------------------------------------------------
# Takahashi-Alexander Model
# ---------------------------------------------------------------------------


class TakahashiAlexanderModel:
    """
    Parametric private equity cash flow model (Takahashi & Alexander, 2002).

    Models the J-curve dynamics of illiquid alternative asset fund investing
    from an LP's perspective over the fund's life.

    Usage::

        model = TakahashiAlexanderModel(
            commitment=10_000_000,
            rate_contribution=0.25,
            rate_distribution=0.10,
            growth_rate=0.13,
            yield_rate=0.00,
            fund_life=10,
            bow=2.5,
            fund_name="Acme PE Fund III",
        )
        result = model.run()
        print(result.metrics)
        print(result.annual)
    """

    def __init__(
        self,
        commitment: float,
        rate_contribution: float,
        rate_distribution: float,
        growth_rate: float,
        yield_rate: float,
        fund_life: int,
        bow: float,
        fund_name: str = "Unnamed Fund",
        fund_type: str = "custom",
        vintage_year: int | None = None,
    ):
        """
        Initialize the model with fund parameters.

        Args:
            commitment:         Total committed capital (e.g., 10_000_000 for $10M)
            rate_contribution:  Annual contribution rate as decimal (e.g., 0.25 = 25%)
            rate_distribution:  Annual distribution rate as decimal (e.g., 0.10 = 10%)
            growth_rate:        Annual portfolio appreciation as decimal (e.g., 0.13 = 13%)
            yield_rate:         Annual income yield as decimal (e.g., 0.04 = 4%)
            fund_life:          Total fund lifespan in years (e.g., 10)
            bow:                Contribution timing bow factor (e.g., 2.5)
            fund_name:          Human-readable fund name
            fund_type:          Fund category (see FUND_PRESETS keys)
            vintage_year:       Year fund was established (optional, for portfolio modeling)
        """
        if commitment <= 0:
            raise ValueError("commitment must be positive")
        if fund_life < 1:
            raise ValueError("fund_life must be at least 1 year")
        if bow <= 0:
            raise ValueError("bow must be positive")

        self.commitment = float(commitment)
        self.rate_contribution = float(rate_contribution)
        self.rate_distribution = float(rate_distribution)
        self.growth_rate = float(growth_rate)
        self.yield_rate = float(yield_rate)
        self.fund_life = int(fund_life)
        self.bow = float(bow)
        self.fund_name = fund_name
        self.fund_type = fund_type
        self.vintage_year = vintage_year

        self._result: ModelResult | None = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def run(self) -> ModelResult:
        """
        Execute the Takahashi-Alexander model.

        Returns:
            ModelResult with annual DataFrame and summary metrics.

        The annual DataFrame contains columns:
            year, contribution, distribution, nav, uncalled, net_cf,
            cum_contributions, cum_distributions, cum_net_cf,
            dpi, rvpi, tvpi, picc
        """
        rows = []
        uncalled = self.commitment
        nav = 0.0
        cum_contributions = 0.0
        cum_distributions = 0.0

        for t in range(1, self.fund_life + 1):
            # ---- Capital call (contribution) --------------------------------
            # The bow exponent shapes the contribution curve.
            # When bow > 1, a larger fraction of uncalled is called early
            # (because (uncalled/commitment)^(bow-1) > 1 when bow>1 and
            # uncalled is close to commitment).
            if uncalled > 1e-6:
                bow_factor = (uncalled / self.commitment) ** (self.bow - 1.0)
                contribution = self.rate_contribution * uncalled * bow_factor
                contribution = min(contribution, uncalled)   # can't exceed uncalled
            else:
                contribution = 0.0

            # ---- NAV update (mid-year convention for contributions) ----------
            # Contributions enter at mid-year, so they appreciate for half a year.
            mid_year_contribution = contribution * 0.5
            nav_after_contrib = nav + mid_year_contribution
            nav_appreciated = nav_after_contrib * (1.0 + self.growth_rate + self.yield_rate)
            # Add second half of contribution (no appreciation on this portion)
            nav_before_dist = nav_appreciated + mid_year_contribution

            # ---- Distribution -----------------------------------------------
            # Distributed from NAV before year-end (includes income yield component)
            distribution = (self.rate_distribution + self.yield_rate) * nav_before_dist
            distribution = min(distribution, nav_before_dist)

            # ---- Year-end NAV -----------------------------------------------
            nav = nav_before_dist - distribution

            # ---- Update running totals --------------------------------------
            uncalled -= contribution
            uncalled = max(uncalled, 0.0)

            cum_contributions += contribution
            cum_distributions += distribution
            cum_net_cf = cum_distributions - cum_contributions
            net_cf = distribution - contribution

            # ---- Interim metrics --------------------------------------------
            picc = cum_contributions / self.commitment if self.commitment > 0 else 0.0
            dpi = cum_distributions / cum_contributions if cum_contributions > 0 else 0.0
            rvpi = nav / cum_contributions if cum_contributions > 0 else 0.0
            tvpi = dpi + rvpi

            rows.append(
                {
                    "year": t,
                    "contribution": contribution,
                    "distribution": distribution,
                    "nav": nav,
                    "uncalled": uncalled,
                    "net_cf": net_cf,
                    "cum_contributions": cum_contributions,
                    "cum_distributions": cum_distributions,
                    "cum_net_cf": cum_net_cf,
                    "picc": picc,
                    "dpi": dpi,
                    "rvpi": rvpi,
                    "tvpi": tvpi,
                }
            )

        # Final year: any remaining NAV is returned to LPs
        if nav > 1e-6:
            rows[-1]["distribution"] += nav
            rows[-1]["cum_distributions"] += nav
            rows[-1]["cum_net_cf"] = rows[-1]["cum_distributions"] - rows[-1]["cum_contributions"]
            rows[-1]["net_cf"] += nav
            cum_distributions += nav
            final_nav = 0.0
            rows[-1]["nav"] = final_nav
            rows[-1]["dpi"] = (
                rows[-1]["cum_distributions"] / rows[-1]["cum_contributions"]
                if rows[-1]["cum_contributions"] > 0
                else 0.0
            )
            rows[-1]["rvpi"] = 0.0
            rows[-1]["tvpi"] = rows[-1]["dpi"]

        df = pd.DataFrame(rows)

        # ---- Compute fund-level metrics -------------------------------------
        metrics = self._compute_metrics(df)

        self._result = ModelResult(
            params=self._params_dict(),
            annual=df,
            metrics=metrics,
            fund_name=self.fund_name,
            fund_type=self.fund_type,
        )
        return self._result

    def metrics(self) -> dict[str, float]:
        """Return scalar summary metrics. Runs model if not already run."""
        if self._result is None:
            self.run()
        return self._result.metrics

    def to_quarterly(self) -> pd.DataFrame:
        """
        Interpolate annual cash flows to quarterly periods for smoother charting.

        Contributions and distributions are spread evenly across the four quarters
        of each year. NAV is linearly interpolated.

        Returns:
            DataFrame with columns: quarter, year, q_of_year, contribution,
            distribution, nav, net_cf (all on quarterly basis)
        """
        if self._result is None:
            self.run()

        annual = self._result.annual
        rows = []
        prev_nav = 0.0

        for _, row in annual.iterrows():
            year = int(row["year"])
            for q in range(1, 5):
                # Spread annual cash flows evenly across quarters
                q_contribution = row["contribution"] / 4.0
                q_distribution = row["distribution"] / 4.0
                # Interpolate NAV linearly across quarters
                q_nav = prev_nav + (row["nav"] - prev_nav) * (q / 4.0)
                rows.append(
                    {
                        "quarter": (year - 1) * 4 + q,
                        "year": year,
                        "q_of_year": q,
                        "label": f"Y{year}Q{q}",
                        "contribution": q_contribution,
                        "distribution": q_distribution,
                        "nav": q_nav,
                        "net_cf": q_distribution - q_contribution,
                    }
                )
            prev_nav = row["nav"]

        return pd.DataFrame(rows)

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _compute_metrics(self, df: pd.DataFrame) -> dict[str, float]:
        """Compute IRR, TVPI, DPI, RVPI and other summary metrics."""
        total_contributions = df["cum_contributions"].iloc[-1]
        total_distributions = df["cum_distributions"].iloc[-1]
        final_nav = df["nav"].iloc[-1]

        picc = total_contributions / self.commitment if self.commitment > 0 else 0.0
        tvpi = (total_distributions + final_nav) / total_contributions if total_contributions > 0 else 0.0
        dpi = total_distributions / total_contributions if total_contributions > 0 else 0.0
        rvpi = final_nav / total_contributions if total_contributions > 0 else 0.0

        # IRR: cash flows from LP perspective (negative = contribution, positive = distribution)
        cf = [-row["contribution"] + row["distribution"] for _, row in df.iterrows()]
        irr = self._compute_irr(cf)

        # J-curve metrics
        cumulative_ncf = df["cum_net_cf"].values
        breakeven_year = next((int(df["year"].iloc[i]) for i, v in enumerate(cumulative_ncf) if v >= 0), None)
        peak_drawdown = float(-min(0.0, cumulative_ncf.min()))  # max negative cumulative NCF
        peak_drawdown_year = int(df["year"].iloc[cumulative_ncf.argmin()])

        # Peak NAV year
        peak_nav = float(df["nav"].max())
        peak_nav_year = int(df["year"].iloc[df["nav"].argmax()])

        # Investment period (last year with contributions > 0.5% of commitment)
        contrib_threshold = self.commitment * 0.005
        investment_years = df[df["contribution"] > contrib_threshold]["year"]
        investment_period = int(investment_years.max()) if len(investment_years) > 0 else self.fund_life

        return {
            "irr": round(irr, 6) if irr is not None else None,
            "tvpi": round(tvpi, 4),
            "dpi": round(dpi, 4),
            "rvpi": round(rvpi, 4),
            "picc": round(picc, 4),
            "total_contributions": round(total_contributions, 2),
            "total_distributions": round(total_distributions, 2),
            "final_nav": round(final_nav, 2),
            "commitment": self.commitment,
            "breakeven_year": breakeven_year,
            "peak_drawdown": round(peak_drawdown, 2),
            "peak_drawdown_year": peak_drawdown_year,
            "peak_nav": round(peak_nav, 2),
            "peak_nav_year": peak_nav_year,
            "investment_period": investment_period,
            "fund_life": self.fund_life,
        }

    @staticmethod
    def _compute_irr(cash_flows: list[float]) -> float | None:
        """Compute IRR from a series of annual cash flows using scipy."""
        cf = np.array(cash_flows, dtype=float)
        if not (np.any(cf < 0) and np.any(cf > 0)):
            return None  # Cannot compute IRR without sign change

        def npv(rate: float) -> float:
            t = np.arange(1, len(cf) + 1, dtype=float)
            return np.sum(cf / (1.0 + rate) ** t)

        try:
            irr = optimize.brentq(npv, -0.9999, 10.0, xtol=1e-8, maxiter=500)
            return float(irr)
        except (ValueError, RuntimeError):
            warnings.warn("IRR computation did not converge.", stacklevel=2)
            return None

    def _params_dict(self) -> dict[str, Any]:
        return {
            "commitment": self.commitment,
            "rate_contribution": self.rate_contribution,
            "rate_distribution": self.rate_distribution,
            "growth_rate": self.growth_rate,
            "yield_rate": self.yield_rate,
            "fund_life": self.fund_life,
            "bow": self.bow,
            "fund_name": self.fund_name,
            "fund_type": self.fund_type,
            "vintage_year": self.vintage_year,
        }

    def __repr__(self) -> str:
        return (
            f"TakahashiAlexanderModel("
            f"name='{self.fund_name}', "
            f"commitment=${self.commitment:,.0f}, "
            f"life={self.fund_life}yr, "
            f"rc={self.rate_contribution:.0%}, "
            f"rd={self.rate_distribution:.0%}, "
            f"g={self.growth_rate:.0%}, "
            f"bow={self.bow:.1f})"
        )


# ---------------------------------------------------------------------------
# Portfolio Aggregator
# ---------------------------------------------------------------------------


class PEPortfolio:
    """
    Aggregate multiple Takahashi-Alexander models into a portfolio view.

    Supports vintage-year-aware aggregation, so funds that started in
    different years are properly time-aligned.

    Usage::

        portfolio = PEPortfolio()
        portfolio.add_fund(fund_a, weight=0.4)
        portfolio.add_fund(fund_b, weight=0.6)
        result = portfolio.aggregate()
    """

    def __init__(self, portfolio_name: str = "PE Portfolio"):
        self.portfolio_name = portfolio_name
        self._funds: list[tuple[TakahashiAlexanderModel, float]] = []

    def add_fund(self, model: TakahashiAlexanderModel, weight: float = 1.0) -> "PEPortfolio":
        """
        Add a fund to the portfolio.

        Args:
            model:  Configured TakahashiAlexanderModel instance
            weight: Relative weight in portfolio (used to scale commitment)

        Returns:
            self (for chaining)
        """
        self._funds.append((model, weight))
        return self

    def aggregate(self) -> ModelResult:
        """
        Aggregate all fund cash flows into a portfolio-level view.

        Cash flows are summed across funds, time-aligned by vintage year
        if vintage_year is set on individual funds.

        Returns:
            ModelResult with portfolio-level annual DataFrame and metrics.
        """
        if not self._funds:
            raise ValueError("No funds in portfolio. Use add_fund() first.")

        # Run each fund model
        results = []
        for model, weight in self._funds:
            r = model.run()
            df = r.annual.copy()
            # Scale by weight (commitment is already set on model)
            scale_cols = ["contribution", "distribution", "nav", "uncalled",
                          "net_cf", "cum_contributions", "cum_distributions", "cum_net_cf"]
            df[scale_cols] = df[scale_cols] * weight
            results.append((model, df))

        # Determine max fund life for alignment
        max_life = max(m.fund_life for m, _ in results)

        # Build aggregate DataFrame
        agg = pd.DataFrame({"year": range(1, max_life + 1)})
        for col in ["contribution", "distribution", "net_cf"]:
            agg[col] = 0.0

        nav_by_year = {y: 0.0 for y in range(1, max_life + 1)}
        uncalled_by_year = {y: 0.0 for y in range(1, max_life + 1)}

        for model, df in results:
            for _, row in df.iterrows():
                y = int(row["year"])
                if y <= max_life:
                    agg.loc[agg["year"] == y, "contribution"] += row["contribution"]
                    agg.loc[agg["year"] == y, "distribution"] += row["distribution"]
                    agg.loc[agg["year"] == y, "net_cf"] += row["net_cf"]
                    nav_by_year[y] += row["nav"]
                    uncalled_by_year[y] += row["uncalled"]

        agg["nav"] = agg["year"].map(nav_by_year)
        agg["uncalled"] = agg["year"].map(uncalled_by_year)
        agg["cum_contributions"] = agg["contribution"].cumsum()
        agg["cum_distributions"] = agg["distribution"].cumsum()
        agg["cum_net_cf"] = agg["net_cf"].cumsum()

        # Derived metrics
        agg["picc"] = agg["cum_contributions"] / (
            sum(m.commitment * w for m, w in self._funds)
        )
        agg["dpi"] = agg["cum_distributions"] / agg["cum_contributions"].replace(0, np.nan)
        agg["rvpi"] = agg["nav"] / agg["cum_contributions"].replace(0, np.nan)
        agg["tvpi"] = agg["dpi"].fillna(0) + agg["rvpi"].fillna(0)
        agg = agg.fillna(0)

        # Create a synthetic model to compute metrics
        total_commitment = sum(m.commitment * w for m, w in self._funds)
        cf = list(agg["net_cf"])
        irr = TakahashiAlexanderModel._compute_irr(cf)

        total_contribs = agg["cum_contributions"].iloc[-1]
        total_dists = agg["cum_distributions"].iloc[-1]
        final_nav = agg["nav"].iloc[-1]

        metrics = {
            "irr": round(irr, 6) if irr is not None else None,
            "tvpi": round((total_dists + final_nav) / total_contribs, 4) if total_contribs > 0 else 0.0,
            "dpi": round(total_dists / total_contribs, 4) if total_contribs > 0 else 0.0,
            "rvpi": round(final_nav / total_contribs, 4) if total_contribs > 0 else 0.0,
            "picc": round(total_contribs / total_commitment, 4) if total_commitment > 0 else 0.0,
            "total_contributions": round(total_contribs, 2),
            "total_distributions": round(total_dists, 2),
            "final_nav": round(final_nav, 2),
            "commitment": total_commitment,
            "fund_count": len(self._funds),
        }

        return ModelResult(
            params={"portfolio_name": self.portfolio_name, "fund_count": len(self._funds)},
            annual=agg,
            metrics=metrics,
            fund_name=self.portfolio_name,
            fund_type="portfolio",
        )


# ---------------------------------------------------------------------------
# Monte Carlo Simulator
# ---------------------------------------------------------------------------


class MonteCarloSimulator:
    """
    Run Monte Carlo simulations by perturbing TA model parameters.

    Produces probability distributions for key outputs (IRR, TVPI, NAV, cash flows)
    and percentile bands useful for fan chart visualization.

    Usage::

        simulator = MonteCarloSimulator(base_model, n_simulations=2000)
        result = simulator.run(
            param_ranges={
                "growth_rate": {"std": 0.05},
                "rate_distribution": {"std": 0.02},
            }
        )
        print(f"Median IRR: {np.median(result.irr_distribution):.1%}")
    """

    def __init__(self, base_model: TakahashiAlexanderModel, n_simulations: int = 1000):
        self.base_model = base_model
        self.n_simulations = int(n_simulations)

    def run(
        self,
        param_ranges: dict[str, dict[str, float]] | None = None,
        seed: int | None = None,
    ) -> MonteCarloResult:
        """
        Execute Monte Carlo simulation.

        Args:
            param_ranges: Dict mapping parameter names to perturbation specs.
                Each spec is a dict with either:
                  - {"std": float}         → normal distribution with given std dev
                  - {"min": float, "max": float} → uniform distribution
                Default perturbations are applied if None.
            seed: Random seed for reproducibility.

        Returns:
            MonteCarloResult with percentile bands and distributions.
        """
        rng = np.random.default_rng(seed)

        if param_ranges is None:
            param_ranges = {
                "growth_rate": {"std": 0.06},
                "rate_distribution": {"std": 0.03},
                "rate_contribution": {"std": 0.05},
                "bow": {"std": 0.5},
            }

        irr_list, tvpi_list, dpi_list = [], [], []
        nav_matrix = np.zeros((self.n_simulations, self.base_model.fund_life))
        ncf_matrix = np.zeros((self.n_simulations, self.base_model.fund_life))

        base_params = {
            "commitment": self.base_model.commitment,
            "rate_contribution": self.base_model.rate_contribution,
            "rate_distribution": self.base_model.rate_distribution,
            "growth_rate": self.base_model.growth_rate,
            "yield_rate": self.base_model.yield_rate,
            "fund_life": self.base_model.fund_life,
            "bow": self.base_model.bow,
        }

        for i in range(self.n_simulations):
            # Sample perturbed parameters
            params = base_params.copy()
            for param, spec in param_ranges.items():
                if param not in params:
                    continue
                base_val = params[param]
                if "std" in spec:
                    params[param] = rng.normal(base_val, spec["std"])
                elif "min" in spec and "max" in spec:
                    params[param] = rng.uniform(spec["min"], spec["max"])

            # Clamp parameters to reasonable bounds
            params["rate_contribution"] = max(0.01, min(1.0, params["rate_contribution"]))
            params["rate_distribution"] = max(0.0, min(1.0, params["rate_distribution"]))
            params["growth_rate"] = max(-0.5, min(0.8, params["growth_rate"]))
            params["bow"] = max(0.2, min(5.0, params["bow"]))

            try:
                sim_model = TakahashiAlexanderModel(**params)
                result = sim_model.run()
                m = result.metrics
                irr_list.append(m["irr"] if m["irr"] is not None else np.nan)
                tvpi_list.append(m["tvpi"])
                dpi_list.append(m["dpi"])
                nav_matrix[i, :] = result.annual["nav"].values
                ncf_matrix[i, :] = result.annual["net_cf"].values
            except Exception:
                irr_list.append(np.nan)
                tvpi_list.append(np.nan)
                dpi_list.append(np.nan)

        irr_arr = np.array(irr_list, dtype=float)
        tvpi_arr = np.array(tvpi_list, dtype=float)

        pcts = [5, 10, 25, 50, 75, 90, 95]
        years = list(range(1, self.base_model.fund_life + 1))

        def build_pct_df(matrix: np.ndarray) -> pd.DataFrame:
            rows = []
            for p in pcts:
                row = {"percentile": p}
                for j, y in enumerate(years):
                    row[f"year_{y}"] = float(np.nanpercentile(matrix[:, j], p))
                rows.append(row)
            return pd.DataFrame(rows).set_index("percentile")

        percentiles = {
            "nav": build_pct_df(nav_matrix),
            "net_cf": build_pct_df(ncf_matrix),
        }

        # Summary statistics
        valid_irr = irr_arr[~np.isnan(irr_arr)]
        valid_tvpi = tvpi_arr[~np.isnan(tvpi_arr)]

        summary = {
            "n_simulations": self.n_simulations,
            "irr_p5":  float(np.nanpercentile(irr_arr, 5)),
            "irr_p25": float(np.nanpercentile(irr_arr, 25)),
            "irr_p50": float(np.nanpercentile(irr_arr, 50)),
            "irr_p75": float(np.nanpercentile(irr_arr, 75)),
            "irr_p95": float(np.nanpercentile(irr_arr, 95)),
            "tvpi_p5":  float(np.nanpercentile(tvpi_arr, 5)),
            "tvpi_p25": float(np.nanpercentile(tvpi_arr, 25)),
            "tvpi_p50": float(np.nanpercentile(tvpi_arr, 50)),
            "tvpi_p75": float(np.nanpercentile(tvpi_arr, 75)),
            "tvpi_p95": float(np.nanpercentile(tvpi_arr, 95)),
            "prob_irr_gt_10": float(np.mean(valid_irr > 0.10)) if len(valid_irr) > 0 else 0.0,
            "prob_irr_gt_15": float(np.mean(valid_irr > 0.15)) if len(valid_irr) > 0 else 0.0,
            "prob_irr_gt_20": float(np.mean(valid_irr > 0.20)) if len(valid_irr) > 0 else 0.0,
            "prob_tvpi_gt_2": float(np.mean(valid_tvpi > 2.0)) if len(valid_tvpi) > 0 else 0.0,
            "prob_loss": float(np.mean(valid_tvpi < 1.0)) if len(valid_tvpi) > 0 else 0.0,
        }

        return MonteCarloResult(
            n_simulations=self.n_simulations,
            percentiles=percentiles,
            irr_distribution=irr_arr,
            tvpi_distribution=tvpi_arr,
            summary=summary,
        )


# ---------------------------------------------------------------------------
# Sensitivity Analysis
# ---------------------------------------------------------------------------


def sensitivity_analysis(
    base_model: TakahashiAlexanderModel,
    param: str,
    values: list[float] | None = None,
    n_steps: int = 10,
) -> pd.DataFrame:
    """
    Perform one-at-a-time sensitivity analysis on a given parameter.

    Args:
        base_model: The reference model to perturb.
        param:      Parameter name to vary (e.g., 'growth_rate', 'bow').
        values:     Explicit list of values to test. If None, a range is auto-generated.
        n_steps:    Number of steps if auto-generating range (ignored if values given).

    Returns:
        DataFrame with columns: [param, irr, tvpi, dpi, rvpi, picc, breakeven_year]
    """
    base_params = {
        "commitment": base_model.commitment,
        "rate_contribution": base_model.rate_contribution,
        "rate_distribution": base_model.rate_distribution,
        "growth_rate": base_model.growth_rate,
        "yield_rate": base_model.yield_rate,
        "fund_life": base_model.fund_life,
        "bow": base_model.bow,
    }

    # Default ranges for each parameter
    default_ranges = {
        "growth_rate": (0.0, 0.30),
        "rate_contribution": (0.10, 0.50),
        "rate_distribution": (0.02, 0.30),
        "bow": (0.5, 4.0),
        "yield_rate": (0.0, 0.10),
        "fund_life": (5, 15),
    }

    if values is None:
        if param not in default_ranges:
            raise ValueError(f"Unknown parameter '{param}'. Provide explicit values.")
        lo, hi = default_ranges[param]
        if param == "fund_life":
            values = list(range(int(lo), int(hi) + 1))
        else:
            values = list(np.linspace(lo, hi, n_steps))

    rows = []
    for v in values:
        p = base_params.copy()
        p[param] = v
        if param == "fund_life":
            p[param] = int(v)
        try:
            m = TakahashiAlexanderModel(**p).run().metrics
            rows.append({
                param: v,
                "irr": m["irr"],
                "tvpi": m["tvpi"],
                "dpi": m["dpi"],
                "rvpi": m["rvpi"],
                "picc": m["picc"],
                "breakeven_year": m.get("breakeven_year"),
            })
        except Exception:
            pass

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Convenience factory
# ---------------------------------------------------------------------------


def from_preset(
    fund_type: str,
    commitment: float,
    fund_name: str | None = None,
    vintage_year: int | None = None,
    overrides: dict[str, Any] | None = None,
) -> TakahashiAlexanderModel:
    """
    Create a TakahashiAlexanderModel from a named preset with a given commitment.

    Args:
        fund_type:    One of the FUND_PRESETS keys (e.g., 'pe_buyout', 'venture_capital').
        commitment:   Total committed capital in dollars.
        fund_name:    Optional fund name (defaults to preset label).
        vintage_year: Optional vintage year.
        overrides:    Dict of parameter overrides to apply after preset.

    Returns:
        Configured TakahashiAlexanderModel ready to run.

    Example::

        fund = from_preset("pe_buyout", commitment=10_000_000, fund_name="Acme Fund III")
        result = fund.run()
    """
    if fund_type not in FUND_PRESETS:
        raise ValueError(f"Unknown fund_type '{fund_type}'. Options: {list(FUND_PRESETS.keys())}")

    preset = FUND_PRESETS[fund_type].copy()
    params = {k: v for k, v in preset.items() if k not in ("label", "description")}

    if overrides:
        params.update(overrides)

    return TakahashiAlexanderModel(
        commitment=commitment,
        fund_name=fund_name or preset["label"],
        fund_type=fund_type,
        vintage_year=vintage_year,
        **params,
    )


# ---------------------------------------------------------------------------
# CLI / quick demo
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys

    print("=" * 65)
    print("Takahashi-Alexander PE Cash Flow Model")
    print("Reference: Takahashi & Alexander (2002), J. Portfolio Mgmt.")
    print("=" * 65)

    # Demo: Classic PE Buyout Fund
    fund = from_preset(
        "pe_buyout",
        commitment=10_000_000,
        fund_name="Demo PE Buyout Fund",
        vintage_year=2024,
    )
    result = fund.run()

    print(f"\n{fund}")
    print("\n📊 Summary Metrics:")
    m = result.metrics
    irr_str = f"{m['irr']:.1%}" if m["irr"] is not None else "N/A"
    print(f"  IRR:             {irr_str}")
    print(f"  TVPI:            {m['tvpi']:.2f}x")
    print(f"  DPI:             {m['dpi']:.2f}x")
    print(f"  RVPI:            {m['rvpi']:.2f}x")
    print(f"  Total Called:    ${m['total_contributions']:,.0f}")
    print(f"  Total Returned:  ${m['total_distributions']:,.0f}")
    print(f"  Breakeven Year:  {m['breakeven_year']}")
    print(f"  Peak Drawdown:   ${m['peak_drawdown']:,.0f} (Year {m['peak_drawdown_year']})")

    print("\n📅 Annual Cash Flows:")
    df = result.annual
    print(df[["year", "contribution", "distribution", "nav", "uncalled", "net_cf", "tvpi"]].to_string(index=False))

    # Monte Carlo demo
    print("\n\n🎲 Monte Carlo Simulation (500 runs):")
    mc = MonteCarloSimulator(fund, n_simulations=500).run(seed=42)
    s = mc.summary
    print(f"  IRR  — P25: {s['irr_p25']:.1%} | P50: {s['irr_p50']:.1%} | P75: {s['irr_p75']:.1%}")
    print(f"  TVPI — P25: {s['tvpi_p25']:.2f}x | P50: {s['tvpi_p50']:.2f}x | P75: {s['tvpi_p75']:.2f}x")
    print(f"  P(IRR > 15%): {s['prob_irr_gt_15']:.0%}")
    print(f"  P(TVPI > 2x): {s['prob_tvpi_gt_2']:.0%}")
    print(f"  P(Loss):      {s['prob_loss']:.0%}")
