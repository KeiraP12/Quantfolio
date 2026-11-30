import pytest

from quantfolio import Portfolio
from quantfolio.metrics import simple_returns


def test_weights_must_sum_to_one():
    with pytest.raises(ValueError, match="sum to 1"):
        Portfolio({"A": 0.5, "B": 0.4})


def test_negative_weights_rejected():
    with pytest.raises(ValueError, match="non-negative"):
        Portfolio({"A": 1.5, "B": -0.5})


def test_single_asset_portfolio_equals_asset(prices):
    r = simple_returns(prices)
    port = Portfolio({"AAA": 1.0}).returns(r)
    assert port.to_numpy() == pytest.approx(r["AAA"].to_numpy())


def test_risk_contributions_sum_to_one(prices):
    r = simple_returns(prices)
    rc = Portfolio({"AAA": 0.5, "BBB": 0.3, "CCC": 0.2}).risk_contributions(r)
    assert rc.sum() == pytest.approx(1.0)


def test_unknown_ticker_raises(prices):
    with pytest.raises(KeyError):
        Portfolio({"ZZZ": 1.0}).returns(simple_returns(prices))
