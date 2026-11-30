import pandas as pd
import pytest

from quantfolio.backtest import backtest_sma_crossover, sma_crossover_position


def test_signal_has_no_lookahead():
    # Price jumps on the last day; the position must not reflect it yet.
    prices = pd.Series([10.0] * 10 + [100.0])
    position = sma_crossover_position(prices, fast=2, slow=5)
    assert position.iloc[-1] == 0.0


def test_uptrend_is_eventually_long():
    trend = pd.Series(range(1, 201), dtype=float)
    assert sma_crossover_position(trend, 5, 20).iloc[-1] == 1.0


def test_costs_reduce_returns(prices):
    free = backtest_sma_crossover(prices["AAA"], cost_bps=0)
    costly = backtest_sma_crossover(prices["AAA"], cost_bps=50)
    assert costly.strategy_returns.sum() <= free.strategy_returns.sum()


def test_invalid_windows_rejected(prices):
    with pytest.raises(ValueError):
        backtest_sma_crossover(prices["AAA"], fast=50, slow=20)


def test_too_little_data_rejected():
    with pytest.raises(ValueError):
        backtest_sma_crossover(pd.Series([1.0, 2.0, 3.0]), fast=2, slow=5)
