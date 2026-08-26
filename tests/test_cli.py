"""CLI wiring. Data comes from a local CSV so nothing touches the network."""
from __future__ import annotations

import pytest

from quantlab.cli import _parse_params, main


@pytest.fixture
def csv_path(trending_frame, tmp_path):
    path = tmp_path / "bars.csv"
    trending_frame.to_csv(path)
    return str(path)


class TestParamParsing:
    def test_types_are_inferred(self):
        parsed = _parse_params(["fast=5", "vol_target=0.01", "allow_short=true", "trend_filter=none"])
        assert parsed == {"fast": 5, "vol_target": 0.01, "allow_short": True, "trend_filter": None}

    def test_malformed_pair_is_rejected(self):
        with pytest.raises(SystemExit):
            _parse_params(["justakey"])


class TestCommands:
    def test_strategies_lists_the_registry(self, capsys):
        assert main(["strategies"]) == 0
        assert "ema_cross" in capsys.readouterr().out

    def test_backtest_from_csv(self, csv_path, capsys):
        assert main(["backtest", "--csv", csv_path, "--strategy", "ema_cross"]) == 0
        out = capsys.readouterr().out
        assert "Sharpe" in out
        assert "Edge vs hold" in out

    def test_backtest_accepts_params(self, csv_path, capsys):
        assert main(["backtest", "--csv", csv_path, "--param", "fast=5", "--param", "slow=20"]) == 0
        assert "'fast': 5" in capsys.readouterr().out

    def test_backtest_json_output(self, csv_path, capsys):
        import json

        assert main(["backtest", "--csv", csv_path, "--json"]) == 0
        payload = capsys.readouterr().out.rsplit("{", 1)[-1]
        assert "sharpe" in json.loads("{" + payload)

    def test_compare_runs_every_strategy(self, csv_path, capsys):
        assert main(["compare", "--csv", csv_path]) == 0
        out = capsys.readouterr().out
        assert "sharpe" in out and "Buy & hold" in out

    def test_fetch_writes_a_csv(self, csv_path, tmp_path, capsys):
        out_path = tmp_path / "out.csv"
        assert main(["fetch", "--csv", csv_path, "--out", str(out_path)]) == 0
        assert out_path.is_file()

    def test_bad_strategy_name_is_rejected(self, csv_path):
        with pytest.raises(SystemExit):
            main(["backtest", "--csv", csv_path, "--strategy", "nope"])
