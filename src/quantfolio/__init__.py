"""quantfolio: portfolio risk analytics and a simple backtester."""

from quantfolio.backtest import BacktestResult, backtest_sma_crossover
from quantfolio.data import DataError, generate_synthetic_prices, load_prices
from quantfolio.metrics import PerformanceSummary, summarize
from quantfolio.portfolio import Portfolio

__version__ = "0.1.0"

__all__ = [
    "BacktestResult",
    "DataError",
    "PerformanceSummary",
    "Portfolio",
    "backtest_sma_crossover",
    "generate_synthetic_prices",
    "load_prices",
    "summarize",
]
