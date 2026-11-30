import pandas as pd
import pytest

from quantfolio.data import DataError, generate_synthetic_prices, load_prices


def test_synthetic_prices_are_reproducible():
    a = generate_synthetic_prices(["X", "Y"], n_days=50, seed=1)
    b = generate_synthetic_prices(["X", "Y"], n_days=50, seed=1)
    pd.testing.assert_frame_equal(a, b)


def test_synthetic_prices_shape_and_positive(prices):
    assert prices.shape == (500, 3)
    assert (prices > 0).all().all()


def test_invalid_beta_rejected():
    with pytest.raises(ValueError):
        generate_synthetic_prices(["X"], market_beta=1.5)


def test_load_prices_roundtrip(tmp_path, prices):
    path = tmp_path / "p.csv"
    prices.to_csv(path, index_label="date")
    loaded = load_prices(path)
    expected = prices.rename_axis("date")
    pd.testing.assert_frame_equal(loaded, expected, check_freq=False, atol=1e-9)


def test_load_prices_rejects_non_positive(tmp_path):
    path = tmp_path / "bad.csv"
    path.write_text("date,A\n2024-01-01,10\n2024-01-02,-1\n")
    with pytest.raises(DataError):
        load_prices(path)
