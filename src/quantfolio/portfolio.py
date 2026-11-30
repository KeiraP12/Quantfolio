"""Portfolio construction and risk decomposition."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import pandas as pd

from quantfolio.data import TRADING_DAYS_PER_YEAR

_WEIGHT_TOLERANCE = 1e-6


@dataclass(frozen=True)
class Portfolio:
    """A long-only portfolio with fixed, daily-rebalanced weights.

    Attributes:
        weights: Mapping of ticker to weight. Must be non-negative and sum to 1.
    """

    weights: Mapping[str, float]

    def __post_init__(self) -> None:
        """Validate weights on construction."""
        if not self.weights:
            raise ValueError("Portfolio needs at least one holding")
        if any(w < 0 for w in self.weights.values()):
            raise ValueError("Weights must be non-negative (long-only)")
        total = sum(self.weights.values())
        if abs(total - 1.0) > _WEIGHT_TOLERANCE:
            raise ValueError(f"Weights must sum to 1, got {total:.6f}")

    def _weight_vector(self, asset_returns: pd.DataFrame) -> pd.Series:
        """Return weights as a Series, checking every ticker has data."""
        missing = set(self.weights) - set(asset_returns.columns)
        if missing:
            raise KeyError(f"No return data for: {sorted(missing)}")
        return pd.Series(self.weights, dtype=float)

    def returns(self, asset_returns: pd.DataFrame) -> pd.Series:
        """Compute daily portfolio returns, rebalancing daily to target weights."""
        w = self._weight_vector(asset_returns)
        return asset_returns[w.index].mul(w, axis=1).sum(axis=1).rename("portfolio")

    def risk_contributions(self, asset_returns: pd.DataFrame) -> pd.Series:
        """Compute each holding's share of total portfolio variance (sums to 1)."""
        w = self._weight_vector(asset_returns)
        cov = asset_returns[w.index].cov() * TRADING_DAYS_PER_YEAR
        marginal = cov.to_numpy() @ w.to_numpy()
        variance = float(w.to_numpy() @ marginal)
        if np.isclose(variance, 0.0):
            raise ValueError("Portfolio variance is zero; contributions undefined")
        return pd.Series(w.to_numpy() * marginal / variance, index=w.index)
