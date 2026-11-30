"""Shared fixtures."""

import pandas as pd
import pytest

from quantfolio.data import generate_synthetic_prices


@pytest.fixture(scope="session")
def prices() -> pd.DataFrame:
    """Deterministic three-asset price history."""
    return generate_synthetic_prices(["AAA", "BBB", "CCC"], n_days=500, seed=7)
