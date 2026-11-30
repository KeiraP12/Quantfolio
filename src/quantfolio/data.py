"""Loading, validating and generating price data.

Prices are represented as a :class:`pandas.DataFrame` indexed by date with one
column per ticker.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd

TRADING_DAYS_PER_YEAR = 252


class DataError(ValueError):
    """Raised when price data is missing, malformed or unusable."""


def load_prices(path: Path | str) -> pd.DataFrame:
    """Load daily prices from a CSV file.

    The first column must be dates; remaining columns are tickers.

    Args:
        path: Location of the CSV file.

    Returns:
        Date-sorted prices with gaps forward-filled.

    Raises:
        DataError: If the file is empty, has an all-missing column, or contains
            non-positive prices.
    """
    prices = pd.read_csv(path, index_col=0, parse_dates=True).sort_index()
    if prices.empty:
        raise DataError(f"No price data found in {path}")
    if prices.isna().all().any():
        empty = prices.columns[prices.isna().all()].tolist()
        raise DataError(f"Columns contain no data: {empty}")
    if (prices <= 0).any().any():
        raise DataError("Prices must be strictly positive")
    return prices.ffill().dropna()


def generate_synthetic_prices(
    tickers: Sequence[str],
    n_days: int = 756,
    seed: int = 42,
    start: str = "2021-01-04",
    annual_drift: float = 0.07,
    annual_vol: float = 0.20,
    market_beta: float = 0.7,
) -> pd.DataFrame:
    """Simulate correlated geometric-Brownian-motion prices.

    Each asset's shock is ``beta * market + sqrt(1 - beta^2) * idiosyncratic``,
    so assets share a common factor and are positively correlated.

    Args:
        tickers: Column names for the simulated assets.
        n_days: Number of business days to simulate.
        seed: Seed for reproducibility.
        start: First date of the series.
        annual_drift: Expected annualised return.
        annual_vol: Annualised volatility of every asset.
        market_beta: Loading on the common factor, in ``[0, 1]``.

    Returns:
        Prices starting near 100 for every ticker.
    """
    if not 0.0 <= market_beta <= 1.0:
        raise ValueError("market_beta must be between 0 and 1")
    if n_days < 2 or not tickers:
        raise ValueError("Need at least one ticker and two days")

    rng = np.random.default_rng(seed)
    market = rng.standard_normal((n_days, 1))
    idio = rng.standard_normal((n_days, len(tickers)))
    shocks = market_beta * market + np.sqrt(1 - market_beta**2) * idio

    dt = 1 / TRADING_DAYS_PER_YEAR
    log_returns = (annual_drift - 0.5 * annual_vol**2) * dt + (
        annual_vol * np.sqrt(dt) * shocks
    )
    index = pd.bdate_range(start=start, periods=n_days)
    prices = 100 * np.exp(log_returns.cumsum(axis=0))
    return pd.DataFrame(prices, index=index, columns=list(tickers))
