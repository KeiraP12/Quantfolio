"""Performance and risk metrics computed from periodic (daily) returns.

All functions take a :class:`pandas.Series` of simple returns and are pure:
they never mutate their input.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from quantfolio.data import TRADING_DAYS_PER_YEAR

# Volatility below this is treated as zero (guards against float round-off).
_ZERO_TOL = 1e-12


def simple_returns(prices: pd.DataFrame | pd.Series) -> pd.DataFrame | pd.Series:
    """Convert prices to simple period-over-period returns."""
    return prices.pct_change().dropna()


def _validate(returns: pd.Series) -> pd.Series:
    """Return a clean copy of ``returns`` or raise if it is unusable."""
    clean = returns.dropna()
    if clean.empty:
        raise ValueError("Returns series is empty")
    return clean


def _check_confidence(confidence: float) -> None:
    """Ensure ``confidence`` is a valid probability level."""
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must be strictly between 0 and 1")


def annualized_return(returns: pd.Series) -> float:
    """Geometric (compound) annualised return."""
    r = _validate(returns)
    growth = float((1 + r).prod())
    return growth ** (TRADING_DAYS_PER_YEAR / len(r)) - 1


def annualized_volatility(returns: pd.Series) -> float:
    """Annualised standard deviation of returns."""
    r = _validate(returns)
    return float(r.std(ddof=1) * np.sqrt(TRADING_DAYS_PER_YEAR))


def sharpe_ratio(returns: pd.Series, risk_free: float = 0.0) -> float:
    """Annualised Sharpe ratio; ``nan`` if volatility is zero.

    Args:
        returns: Daily simple returns.
        risk_free: Annual risk-free rate (e.g. ``0.02`` for 2%).
    """
    r = _validate(returns)
    excess = r - risk_free / TRADING_DAYS_PER_YEAR
    std = excess.std(ddof=1)
    if np.isnan(std) or np.isclose(std, 0.0, atol=_ZERO_TOL):
        return float("nan")
    return float(excess.mean() / std * np.sqrt(TRADING_DAYS_PER_YEAR))


def sortino_ratio(returns: pd.Series, risk_free: float = 0.0) -> float:
    """Annualised Sortino ratio (penalises downside volatility only)."""
    r = _validate(returns)
    excess = r - risk_free / TRADING_DAYS_PER_YEAR
    downside = np.sqrt(np.mean(np.minimum(excess, 0.0) ** 2))
    if np.isclose(downside, 0.0, atol=_ZERO_TOL):
        return float("nan")
    return float(excess.mean() / downside * np.sqrt(TRADING_DAYS_PER_YEAR))


def drawdown_series(returns: pd.Series) -> pd.Series:
    """Compute the running drawdown below the prior equity peak (always <= 0)."""
    equity = (1 + _validate(returns)).cumprod()
    return equity / equity.cummax() - 1


def max_drawdown(returns: pd.Series) -> float:
    """Return the worst peak-to-trough decline, as a negative fraction."""
    return float(drawdown_series(returns).min())


def historical_var(returns: pd.Series, confidence: float = 0.95) -> float:
    """Compute historical Value-at-Risk, as a positive loss fraction.

    This is the loss exceeded on only ``1 - confidence`` of days.
    """
    _check_confidence(confidence)
    r = _validate(returns)
    return float(-np.quantile(r, 1 - confidence))


def historical_cvar(returns: pd.Series, confidence: float = 0.95) -> float:
    """Compute expected shortfall: the mean loss on days at or beyond VaR."""
    _check_confidence(confidence)
    r = _validate(returns)
    cutoff = np.quantile(r, 1 - confidence)
    return float(-r[r <= cutoff].mean())


@dataclass(frozen=True)
class PerformanceSummary:
    """Headline performance and risk statistics for one return series."""

    annual_return: float
    annual_volatility: float
    sharpe: float
    sortino: float
    max_drawdown: float
    var: float
    cvar: float
    confidence: float

    def as_dict(self) -> dict[str, float]:
        """Return the summary as a plain dictionary."""
        return asdict(self)


def summarize(
    returns: pd.Series, risk_free: float = 0.0, confidence: float = 0.95
) -> PerformanceSummary:
    """Compute every headline metric in one call."""
    return PerformanceSummary(
        annual_return=annualized_return(returns),
        annual_volatility=annualized_volatility(returns),
        sharpe=sharpe_ratio(returns, risk_free),
        sortino=sortino_ratio(returns, risk_free),
        max_drawdown=max_drawdown(returns),
        var=historical_var(returns, confidence),
        cvar=historical_cvar(returns, confidence),
        confidence=confidence,
    )
