import argparse

import pytest

from quantfolio.cli import main, parse_weights


def test_parse_weights():
    assert parse_weights(["A=0.6", "B=0.4"]) == {"A": 0.6, "B": 0.4}


def test_parse_weights_rejects_garbage():
    with pytest.raises(argparse.ArgumentTypeError):
        parse_weights(["A:0.6"])


def test_end_to_end(tmp_path, capsys):
    csv = tmp_path / "p.csv"
    assert main(["generate", "--output", str(csv), "--days", "400"]) == 0
    assert main(["report", str(csv), "--weights", "AAA=0.5", "BBB=0.5"]) == 0
    assert "Sharpe ratio" in capsys.readouterr().out
    assert main(["backtest", str(csv), "--ticker", "AAA"]) == 0


def test_bad_input_returns_error_code(tmp_path, capsys):
    assert main(["report", str(tmp_path / "missing.csv"), "--weights", "A=1"]) == 1
    assert "error:" in capsys.readouterr().err
