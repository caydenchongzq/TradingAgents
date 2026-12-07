import json
from datetime import date
from pathlib import Path

import pytest

from tradingagents.stock_profile_splits import _split_adjust


FIXTURES = Path(__file__).parent / "fixtures" / "stock_profile"


def _fact(year, value, source="sec", period_start=None):
    return {
        "fiscal_year": year,
        "period_start": period_start or f"{year}-01-01",
        "period_end": f"{year}-12-31",
        "value": value,
        "source": source,
        "unit": "USD/share",
    }


@pytest.mark.parametrize(
    ("ticker", "ratio"),
    [("AAPL", 4), ("GOOGL", 20), ("TSLA", 3)],
)
def test_forward_split_adjusts_pre_split_per_share_values_and_shares(ticker, ratio):
    del ticker  # Each issuer uses the same statement and split contract.
    annual = {
        "diluted_eps": [_fact(2020, 4.0)],
        "dividends_per_share": [_fact(2020, 1.0)],
        "diluted_shares": [_fact(2020, 100_000_000), _fact(2021, 100_000_000 * ratio)],
        "revenue": [_fact(2020, 10_000_000_000)],
    }
    result = _split_adjust(annual, [{"date": "2021-06-01", "numerator": ratio, "denominator": 1}])

    assert result["diluted_eps"][0]["value"] == pytest.approx(4 / ratio)
    assert result["dividends_per_share"][0]["value"] == pytest.approx(1 / ratio)
    assert result["diluted_shares"][0]["value"] == pytest.approx(100_000_000 * ratio)
    assert result["diluted_eps"][0]["split_factor"] == ratio
    assert result["diluted_eps"][0]["split_status"] == "adjusted"
    assert "split_factor" not in result["revenue"][0]
    assert annual["diluted_eps"][0]["value"] == 4.0


def test_reverse_split_multiplies_pre_split_per_share_values():
    annual = {
        "diluted_eps": [_fact(2020, 0.5)],
        "diluted_shares": [_fact(2020, 100_000_000), _fact(2021, 10_000_000)],
    }
    result = _split_adjust(annual, [{"date": "2021-06-01", "split_ratio": "1:10"}])

    assert result["diluted_eps"][0]["value"] == pytest.approx(5.0)
    assert result["diluted_shares"][0]["value"] == pytest.approx(10_000_000)
    assert result["diluted_eps"][0]["split_factor"] == pytest.approx(0.1)


def test_already_recast_history_is_left_unchanged():
    annual = {
        "diluted_eps": [_fact(2020, 1.0)],
        "diluted_shares": [_fact(2020, 25_000_000), _fact(2021, 25_200_000)],
    }
    result = _split_adjust(annual, [{"date": "2021-06-01", "split_ratio": "4:1"}])

    assert result["diluted_eps"][0]["value"] == 1.0
    assert result["diluted_eps"][0]["split_factor"] == 1.0
    assert result["diluted_eps"][0]["split_status"] == "already_adjusted"


def test_mixed_filing_basis_adjusts_only_the_earlier_unrestated_fiscal_year():
    annual = {
        "diluted_eps": [
            {"fiscal_year": 2022, "period_end": "2022-12-31", "value": 4.0, "source": "sec"},
            {"fiscal_year": 2023, "period_end": "2023-12-31", "value": 1.0, "source": "sec"},
            {"fiscal_year": 2024, "period_end": "2024-12-31", "value": 1.1, "source": "sec"},
        ],
        "diluted_shares": [
            {"fiscal_year": 2022, "period_end": "2022-12-31", "value": 100, "source": "sec"},
            {"fiscal_year": 2023, "period_end": "2023-12-31", "value": 400, "source": "sec"},
            {"fiscal_year": 2024, "period_end": "2024-12-31", "value": 410, "source": "sec"},
        ],
    }
    result = _split_adjust(annual, [{"date": "2024-01-01", "split_ratio": "4:1"}])

    eps = {fact["fiscal_year"]: fact for fact in result["diluted_eps"]}
    shares = {fact["fiscal_year"]: fact for fact in result["diluted_shares"]}
    assert eps[2022]["value"] == 1.0
    assert eps[2022]["split_status"] == "adjusted"
    assert shares[2022]["value"] == 400
    assert eps[2023]["value"] == 1.0
    assert eps[2023]["split_status"] == "already_adjusted"
    assert shares[2023]["value"] == 400
    assert eps[2024]["value"] == 1.1
    assert eps[2024]["split_status"] == "no_split"


def test_missing_or_ambiguous_share_continuity_marks_per_share_values_unusable():
    annual = {"diluted_eps": [_fact(2020, 4.0)]}
    result = _split_adjust(annual, [{"date": "2021-06-01", "split_ratio": "4:1"}])
    assert result["diluted_eps"][0]["split_status"] == "ambiguous"
    assert result["diluted_eps"][0]["split_factor"] is None
    assert result["diluted_eps"][0]["value"] == 4.0

    annual["diluted_shares"] = [_fact(2020, 100_000_000), _fact(2022, 110_000_000)]
    result = _split_adjust(annual, [{"date": "2021-06-01", "split_ratio": "1.1:1"}])
    assert result["diluted_eps"][0]["split_status"] == "ambiguous"


def test_split_continuity_never_crosses_multiple_split_events_or_sources():
    annual = {
        "diluted_eps": [_fact(2020, 4.0)],
        "diluted_shares": [_fact(2020, 100_000_000), _fact(2023, 120_000_000)],
    }
    splits = [
        {"date": "2021-06-01", "split_ratio": "2:1"},
        {"date": "2022-06-01", "split_ratio": "2:1"},
    ]
    result = _split_adjust(annual, splits)
    assert result["diluted_eps"][0]["split_status"] == "ambiguous"

    annual["diluted_eps"] = [_fact(2019, 4.0)]
    annual["diluted_shares"] = [_fact(2018, 100_000_000), _fact(2021, 200_000_000)]
    result = _split_adjust(annual, [{"date": "2020-06-01", "split_ratio": "2:1"}])
    assert result["diluted_eps"][0]["split_status"] == "ambiguous"

    annual["diluted_eps"][0]["source"] = "yfinance"
    annual["diluted_shares"] = [_fact(2019, 100_000_000), _fact(2020, 200_000_000)]
    result = _split_adjust(annual, [{"date": "2020-06-01", "split_ratio": "2:1"}])
    assert result["diluted_eps"][0]["split_status"] == "ambiguous"


def test_nvda_pit_split_adjustment_matches_yfinance_annual_eps_within_two_percent():
    fixture = json.loads((FIXTURES / "nvda_split_history.json").read_text(encoding="utf-8"))
    sec_facts = fixture["sec_annual"]
    annual = {
        "diluted_eps": [
            {key: row[key] for key in ("fiscal_year", "period_end", "diluted_eps", "source")}
            | {"value": row["diluted_eps"], "unit": "USD/share"}
            for row in sec_facts
        ],
        "diluted_shares": [
            {key: row[key] for key in ("fiscal_year", "period_end", "diluted_shares", "source")}
            | {"value": row["diluted_shares"], "unit": "shares"}
            for row in sec_facts
        ],
    }
    adjusted = _split_adjust(annual, fixture["splits"])
    yfinance = {row["fiscal_year"]: row for row in fixture["yfinance_annual_eps"]}
    overlap = 0
    for fact in adjusted["diluted_eps"]:
        reference = yfinance.get(fact["fiscal_year"])
        if not reference:
            continue
        sec_end = date.fromisoformat(fact["period_end"])
        yf_end = date.fromisoformat(reference["period_end"])
        assert abs((sec_end - yf_end).days) <= 7
        assert fact["split_status"] != "ambiguous"
        assert abs(fact["value"] / reference["diluted_eps"] - 1) <= 0.02
        overlap += 1
    assert overlap == 4
    eps_by_year = {row["fiscal_year"]: row for row in adjusted["diluted_eps"]}
    assert eps_by_year[2021]["split_factor"] == 40
    assert eps_by_year[2024]["split_factor"] == 10
