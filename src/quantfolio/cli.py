"""Command-line interface for quantfolio."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from quantfolio.backtest import backtest_sma_crossover
from quantfolio.data import DataError, generate_synthetic_prices, load_prices
from quantfolio.metrics import PerformanceSummary, simple_returns, summarize
from quantfolio.portfolio import Portfolio


def parse_weights(items: Sequence[str]) -> dict[str, float]:
    """Parse ``TICKER=WEIGHT`` strings into a dictionary.

    Raises:
        argparse.ArgumentTypeError: If an item is not of the form ``T=0.5``.
    """
    weights: dict[str, float] = {}
    for item in items:
        ticker, sep, value = item.partition("=")
        try:
            if not sep or not ticker:
                raise ValueError
            weights[ticker] = float(value)
        except ValueError:
            raise argparse.ArgumentTypeError(
                f"Invalid weight '{item}'; expected TICKER=WEIGHT"
            ) from None
    return weights


def format_summary(title: str, s: PerformanceSummary) -> str:
    """Render a :class:`PerformanceSummary` as a readable text block."""
    pct = f"{s.confidence:.0%}"
    rows = [
        ("Annual return", f"{s.annual_return:>8.2%}"),
        ("Annual volatility", f"{s.annual_volatility:>8.2%}"),
        ("Sharpe ratio", f"{s.sharpe:>8.2f}"),
        ("Sortino ratio", f"{s.sortino:>8.2f}"),
        ("Max drawdown", f"{s.max_drawdown:>8.2%}"),
        (f"{pct} daily VaR", f"{s.var:>8.2%}"),
        (f"{pct} daily CVaR", f"{s.cvar:>8.2%}"),
    ]
    lines = [title, "-" * len(title)]
    lines += [f"{label:<20}{value}" for label, value in rows]
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    """Create the top-level argument parser."""
    parser = argparse.ArgumentParser(
        prog="quantfolio", description="Portfolio risk analytics and backtesting."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    gen = sub.add_parser("generate", help="Write synthetic prices to CSV.")
    gen.add_argument("--tickers", nargs="+", default=["AAA", "BBB", "CCC"])
    gen.add_argument("--days", type=int, default=756)
    gen.add_argument("--seed", type=int, default=42)
    gen.add_argument("--output", type=Path, default=Path("prices.csv"))

    rep = sub.add_parser("report", help="Risk report for a weighted portfolio.")
    rep.add_argument("prices", type=Path)
    rep.add_argument("--weights", nargs="+", required=True, metavar="TICKER=W")
    rep.add_argument("--risk-free", type=float, default=0.0)
    rep.add_argument("--confidence", type=float, default=0.95)

    bt = sub.add_parser("backtest", help="SMA crossover vs buy-and-hold.")
    bt.add_argument("prices", type=Path)
    bt.add_argument("--ticker", required=True)
    bt.add_argument("--fast", type=int, default=20)
    bt.add_argument("--slow", type=int, default=50)
    bt.add_argument("--cost-bps", type=float, default=5.0)
    return parser


def _run_generate(args: argparse.Namespace) -> int:
    prices = generate_synthetic_prices(args.tickers, args.days, args.seed)
    prices.to_csv(args.output, index_label="date")
    print(f"Wrote {len(prices)} rows x {len(prices.columns)} assets to {args.output}")
    return 0


def _run_report(args: argparse.Namespace) -> int:
    returns = simple_returns(load_prices(args.prices))
    portfolio = Portfolio(parse_weights(args.weights))
    summary = summarize(portfolio.returns(returns), args.risk_free, args.confidence)
    print(format_summary("Portfolio performance", summary))
    print("\nRisk contribution")
    print("-----------------")
    for ticker, share in portfolio.risk_contributions(returns).items():
        print(f"{ticker:<20}{share:>8.1%}")
    return 0


def _run_backtest(args: argparse.Namespace) -> int:
    prices = load_prices(args.prices)
    if args.ticker not in prices.columns:
        raise DataError(f"Unknown ticker '{args.ticker}'")
    result = backtest_sma_crossover(
        prices[args.ticker], args.fast, args.slow, args.cost_bps
    )
    print(format_summary("Strategy", summarize(result.strategy_returns)))
    print()
    print(format_summary("Buy and hold", summarize(result.benchmark_returns)))
    print(f"\nTrades: {result.n_trades}")
    return 0


_COMMANDS = {
    "generate": _run_generate,
    "report": _run_report,
    "backtest": _run_backtest,
}


def main(argv: Sequence[str] | None = None) -> int:
    """Run the CLI and return a process exit code."""
    args = build_parser().parse_args(argv)
    try:
        return _COMMANDS[args.command](args)
    except (ValueError, KeyError, FileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
