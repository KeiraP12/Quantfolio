"""A minimal, look-ahead-safe moving-average crossover backtester."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

BPS = 10_000


@dataclass(frozen=True)
class BacktestResult:
    """Output of a backtest run.

    Attributes:
        strategy_returns: Daily net returns of the strategy.
        benchmark_returns: Daily returns of buy-and-hold.
        position: Position held each day (1 = long, 0 = flat).
        n_trades: Number of position changes.
    """

    strategy_returns: pd.Series
    benchmark_returns: pd.Series
    position: pd.Series
    n_trades: int


def sma_crossover_position(prices: pd.Series, fast: int, slow: int) -> pd.Series:
    """Return a long/flat position: long when the fast SMA exceeds the slow SMA.

    The signal is lagged one day so a trade only uses information available
    at the previous close (no look-ahead bias).
    """
    if not 0 < fast < slow:
        raise ValueError("Require 0 < fast < slow")
    fast_ma = prices.rolling(fast).mean()
    slow_ma = prices.rolling(slow).mean()
    signal = (fast_ma > slow_ma).astype(float)
    return signal.shift(1).fillna(0.0).rename("position")


def backtest_sma_crossover(
    prices: pd.Series, fast: int = 20, slow: int = 50, cost_bps: float = 5.0
) -> BacktestResult:
    """Backtest a long/flat SMA crossover strategy.

    Args:
        prices: Daily prices of a single asset.
        fast: Fast moving-average window in days.
        slow: Slow moving-average window in days.
        cost_bps: Transaction cost per unit of turnover, in basis points.

    Returns:
        A :class:`BacktestResult` with net-of-cost strategy returns.
    """
    if not 0 < fast < slow:
        raise ValueError("Require 0 < fast < slow")
    if len(prices) <= slow:
        raise ValueError("Need more price observations than the slow window")

    asset_returns = prices.pct_change().fillna(0.0)
    position = sma_crossover_position(prices, fast, slow)
    turnover = position.diff().abs().fillna(0.0)
    net = position * asset_returns - turnover * cost_bps / BPS

    return BacktestResult(
        strategy_returns=net.rename("strategy"),
        benchmark_returns=asset_returns.rename("buy_and_hold"),
        position=position,
        n_trades=int(turnover.sum()),
    )
