import math

import pandas as pd
import pytest

from quantfolio import metrics


def test_annualized_return_of_constant_growth():
    daily = pd.Series([0.001] * 252)
    assert metrics.annualized_return(daily) == pytest.approx(1.001**252 - 1)


def test_max_drawdown_known_path():
    # 100 -> 120 -> 90 : drawdown is 90/120 - 1 = -25%
    returns = pd.Series([0.20, -0.25])
    assert metrics.max_drawdown(returns) == pytest.approx(-0.25)


def test_drawdown_never_positive(prices):
    r = metrics.simple_returns(prices["AAA"])
    assert (metrics.drawdown_series(r) <= 0).all()


def test_var_and_cvar_ordering(prices):
    r = metrics.simple_returns(prices["AAA"])
    assert metrics.historical_cvar(r, 0.95) >= metrics.historical_var(r, 0.95)


def test_zero_volatility_sharpe_is_nan():
    assert math.isnan(metrics.sharpe_ratio(pd.Series([0.01] * 10)))


@pytest.mark.parametrize("bad", [0.0, 1.0, 1.5, -0.1])
def test_var_rejects_bad_confidence(bad):
    with pytest.raises(ValueError):
        metrics.historical_var(pd.Series([0.01, -0.01]), bad)


def test_empty_series_rejected():
    with pytest.raises(ValueError):
        metrics.annualized_volatility(pd.Series(dtype=float))


def test_summarize_matches_individual_functions(prices):
    r = metrics.simple_returns(prices["BBB"])
    s = metrics.summarize(r, risk_free=0.02)
    assert s.sharpe == pytest.approx(metrics.sharpe_ratio(r, 0.02))
    assert s.as_dict()["confidence"] == 0.95
