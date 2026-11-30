# quantfolio

Portfolio risk analytics and a look-ahead-safe backtester, written to be small,
typed, documented and well tested. Runs fully offline on simulated prices.

## Features

- **Risk and performance metrics**: annualised return and volatility, Sharpe,
  Sortino, max drawdown, historical VaR and CVaR.
- **Portfolio analysis**: validated long-only weights, daily-rebalanced returns,
  and per-asset contribution to portfolio variance.
- **Backtester**: long/flat SMA crossover with a one-day signal lag (no
  look-ahead) and transaction costs in basis points.
- **CLI** with `generate`, `report` and `backtest` commands.

## Install

```bash
pip install -e ".[dev]"
```

## Usage

```bash
quantfolio generate --output prices.csv
quantfolio report prices.csv --weights AAA=0.5 BBB=0.3 CCC=0.2 --risk-free 0.02
quantfolio backtest prices.csv --ticker AAA --fast 20 --slow 50 --cost-bps 5
```

Example `report` output (on simulated data):

```
Portfolio performance
---------------------
Annual return         -6.35%
Annual volatility     16.26%
Sharpe ratio           -0.45
Max drawdown         -29.55%
95% daily VaR          1.65%

Risk contribution
-----------------
AAA                    55.9%
BBB                    26.5%
CCC                    17.5%
```

As a library:

```python
from quantfolio import Portfolio, generate_synthetic_prices, summarize
from quantfolio.metrics import simple_returns

returns = simple_returns(generate_synthetic_prices(["AAA", "BBB"]))
portfolio = Portfolio({"AAA": 0.6, "BBB": 0.4})
print(summarize(portfolio.returns(returns)))
```

## Design notes

Module | Responsibility

`data.py` | Load, validate and simulate prices (`DataError` for bad input)
`metrics.py` | Pure functions over return series, plus a frozen `PerformanceSummary`
`portfolio.py` | Weight validation, portfolio returns, risk decomposition
`backtest.py` | Signal generation and cost-aware strategy returns
`cli.py` | Thin argparse layer; no business logic

- Pure functions and frozen dataclasses: nothing mutates its inputs.
- Domain logic is separate from I/O, so every piece is unit-testable.
- Errors are explicit: invalid weights, confidence levels, windows and data
  raise `ValueError`/`DataError`, and the CLI turns them into exit code 1.
- The no-look-ahead guarantee has its own regression test.

## Quality gates

```bash
ruff check . && ruff format --check .   # lint + format (incl. docstring rules)
mypy src                                # strict-ish typing (no untyped defs)
pytest                                  # tests with coverage
```

CI runs all of these on Python 3.10 and 3.12.

## Limitations

Simulated data is for demonstration; results say nothing about real markets.
Metrics use historical (non-parametric) VaR, and the backtester models a single
asset with no slippage beyond the flat cost.
