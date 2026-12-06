from __future__ import annotations

import json
import ast
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pytest

from tradingagents import stock_profile
from tradingagents.dataflows.vendors import sec_edgar
from tradingagents.dataflows.vendors import openbb


def _fact(period_end, year, value, filed="2025-02-01", unit="USD"):
    return {
        "period_end": period_end,
        "period_start": f"{year}-01-01",
        "fiscal_year": 2024,
        "value": value,
        "filed": filed,
        "unit": unit,
        "accession": f"0000000000-{year:02d}-000001",
        "source_url": f"https://www.sec.gov/Archives/edgar/data/1/{year}/{year}-index.html",
        "form": "10-K",
        "fiscal_period": "FY",
    }


def _facts(years=(2021, 2022, 2023, 2024)):
    dates = [f"{year}-12-31" for year in years]
    return {
        "revenue": [_fact(date, year, value)
                    for date, year, value in zip(dates, years, (100, 120, 144, 172.8), strict=True)],
        "net_income": [_fact(date, year, value)
                       for date, year, value in zip(dates, years, (20, 24, 28.8, 34.56), strict=True)],
        "gross_profit": [_fact(date, year, value)
                         for date, year, value in zip(dates[-3:], years[-3:], (48, 66, 86.4), strict=True)],
        "operating_cash_flow": [_fact(date, year, value)
                                for date, year, value in zip(dates, years, (30, 35, 40, 45), strict=True)],
        "capital_expenditure": [_fact(date, year, value)
                                for date, year, value in zip(dates, years, (10, 10, 10, 10), strict=True)],
        "investing_cash_flow": [_fact(date, year, value)
                                for date, year, value in zip(dates, years, (-5, -6, -7, -8), strict=True)],
    }


def _profile(**overrides):
    value = {
        "symbol": "TEST",
        "quoteType": "EQUITY",
        "country": "United States",
        "currency": "USD",
        "exchange": "NMS",
        "longName": "Test Company",
        "regularMarketPrice": 50.0,
        "regularMarketTime": 1735689600,
        "marketCap": 12_000_000_000,
        "sharesOutstanding": 240_000_000,
    }
    value.update(overrides)
    return value


def _identity(**overrides):
    value = {
        "domestic": True,
        "security_title": "Common Stock, $0.01 par value",
        "ticker_count": 1,
        "ticker_verified": True,
        "listed_tickers": ["TEST"],
        "listed_exchanges": ["Nasdaq"],
        "entity_common_shares": {
            "value": 240_000_000,
            "as_of": "2024-12-15",
            "filed": "2024-12-20",
            "accession": "0000000001-24-000001",
            "source_url": "https://www.sec.gov/Archives/edgar/data/1/0001/test.htm",
        },
    }
    value.update(overrides)
    return value


def _mock_openbb(monkeypatch, profile=None, facts=None, cik="0000000001"):
    if profile is None:
        profile = {
            "symbol": "TEST", "quoteType": "EQUITY", "country": "United States",
            "currency": "USD", "exchange": "NMS", "longName": "Test Company",
            "marketCap": 12_000_000_000,
        }
    monkeypatch.setattr(openbb, "equity_profile", lambda symbol: (profile, "yfinance"))
    monkeypatch.setattr(openbb, "equity_quote", lambda symbol: ({
        "symbol": symbol, "last_price": 50.0,
        "last_price_datetime": "2024-12-31T00:00:00Z",
    }, "yfinance"))
    monkeypatch.setattr(openbb, "sec_cik", lambda symbol: (cik, "sec"))
    facts = facts or []
    monkeypatch.setattr(openbb, "sec_company_facts", lambda symbol, fact: (facts, "sec"))
    monkeypatch.setattr(openbb, "sec_filing_headers", lambda url: ({}, "sec"))
    monkeypatch.setattr(openbb, "equity_dividends", lambda *args: ([], "yfinance"))
    monkeypatch.setattr(openbb, "equity_historical_eps", lambda symbol: ([], "yfinance"))
    monkeypatch.setattr(openbb, "equity_historical_splits", lambda symbol: ([], "yfinance"))
    monkeypatch.setattr(openbb, "equity_revenue_estimates", lambda symbol: ([], "yfinance"))
    monkeypatch.setattr(openbb, "equity_historical_prices", lambda *args: ([], "yfinance"))


def test_supported_criteria_use_unrounded_cagr_and_keep_full_track_denominators():
    snapshot = stock_profile.evaluate_profile(
        "TEST", _profile(), _facts(), "0000000001", "2025-01-01T00:00:00+00:00", _identity()
    )
    assert snapshot["company"]["eligible"] is True
    assert snapshot["scores"]["growth"]["supported"] == 3
    assert snapshot["scores"]["growth"]["score"] == 1.6
    assert snapshot["scores"]["growth"]["denominator"] == 19
    assert snapshot["scores"]["dividend"]["supported"] == 4
    assert snapshot["scores"]["dividend"]["score"] == 3.3
    assert snapshot["scores"]["dividend"]["denominator"] == 12
    assert snapshot["annual_facts"]["free_cash_flow"][-1]["value"] == 35
    assert snapshot["scores"]["growth"]["criteria"][8]["name"] == "Gross margin trend"
    assert snapshot["scores"]["growth"]["criteria"][8]["rule"]
    assert len(snapshot["scores"]["growth"]["criteria"][8]["periods"][0]["inputs"]) == 2
    assert len(snapshot["scores"]["dividend"]["criteria"][9]["periods"][0]["inputs"]) == 2
    assert any(source.get("periods") for source in snapshot["sources"])


def test_cagr_boundaries_are_compared_before_display_rounding():
    facts = _facts()
    facts["revenue"] = [_fact(f"{year}-12-31", year, value)
                        for year, value in zip((2021, 2022, 2023, 2024), (100, 105, 110.25, 115.7625), strict=True)]
    result = stock_profile.evaluate_profile("TEST", _profile(), facts, "1", sec_identity=_identity())
    assert result["scores"]["dividend"]["criteria"][4]["status"] == "refuted"
    assert result["scores"]["growth"]["criteria"][1]["status"] == "refuted"


def test_gross_margin_scores_valid_zero_and_negative_profit_values():
    facts = _facts()
    facts["gross_profit"] = [
        _fact("2022-12-31", 2022, -12),
        _fact("2023-12-31", 2023, 0),
        _fact("2024-12-31", 2024, 35),
    ]
    result = stock_profile.evaluate_profile("TEST", _profile(), facts, "1", sec_identity=_identity())
    assert result["scores"]["growth"]["criteria"][8]["status"] == "supported"


def test_missing_annual_interval_and_nonpositive_endpoints_remain_unresolved():
    facts = _facts((2020, 2021, 2023, 2024))
    result = stock_profile.evaluate_profile("TEST", _profile(), facts, "1", sec_identity=_identity())
    assert result["scores"]["growth"]["criteria"][1]["status"] == "unresolved"
    facts = _facts()
    facts["net_income"][0]["value"] = -1
    result = stock_profile.evaluate_profile("TEST", _profile(), facts, "1", sec_identity=_identity())
    assert result["scores"]["dividend"]["criteria"][5]["status"] == "unresolved"


def test_52_and_53_week_annual_periods_are_comparable_but_overlap_is_rejected():
    ends = ("2021-01-02", "2022-01-01", "2022-12-31", "2023-12-30")
    starts = ("2020-01-05", "2021-01-03", "2022-01-02", "2023-01-01")
    facts = [_fact(end, 2024, 100 + index) | {"period_start": start}
             for index, (start, end) in enumerate(zip(starts, ends, strict=True))]
    assert stock_profile._latest_years(facts, 4) == facts
    facts[1]["period_start"] = ends[0]
    assert stock_profile._latest_years(facts, 4) is None
    facts[1]["period_start"] = "2021-12-27"
    assert stock_profile._latest_years(facts, 4) is None


def test_older_complete_revenue_history_does_not_replace_missing_latest_year():
    facts = _facts()
    facts["revenue"] = [_fact(f"{year}-12-31", year, value)
                        for year, value in zip((2020, 2021, 2022, 2023), (90, 100, 120, 144), strict=True)]
    result = stock_profile.evaluate_profile("TEST", _profile(), facts, "1", sec_identity=_identity())
    assert result["scores"]["growth"]["criteria"][1]["status"] == "unresolved"
    assert result["scores"]["dividend"]["criteria"][4]["status"] == "unresolved"


def test_latest_period_anchor_distinguishes_two_fiscal_ends_in_one_calendar_year():
    facts = _facts((2019, 2020, 2021, 2022))
    periods = [
        ("2018-12-29", "2017-12-31"),
        ("2019-12-28", "2018-12-30"),
        ("2021-01-02", "2019-12-29"),
        ("2022-01-01", "2021-01-03"),
    ]
    facts["revenue"] = [
        _fact(end, int(end[:4]), 100 + index) | {"period_start": start}
        for index, (end, start) in enumerate(periods)
    ]
    for name in ("net_income", "gross_profit", "operating_cash_flow",
                 "capital_expenditure", "investing_cash_flow"):
        facts[name].append(_fact("2022-12-31", 2022, 1) | {"period_start": "2022-01-02"})
    identity = _identity(latest_annual_report_date="2022-12-31")
    result = stock_profile.evaluate_profile("TEST", _profile(), facts, "1", sec_identity=identity)
    assert stock_profile._latest_years(facts["revenue"], 4) is not None
    assert result["scores"]["growth"]["criteria"][1]["status"] == "unresolved"


def test_currency_and_identity_mismatches_do_not_receive_a_company_score():
    facts = _facts()
    facts["revenue"][0]["unit"] = "EUR"
    result = stock_profile.evaluate_profile("TEST", _profile(), facts, "1", sec_identity=_identity())
    assert result["company"]["eligible"] is True
    assert result["scores"]["growth"]["criteria"][1]["status"] == "unresolved"
    etf = stock_profile.evaluate_profile("TEST", _profile(quoteType="ETF"), _facts(), "1",
                                          sec_identity=_identity())
    assert etf["company"]["eligible"] is False
    assert etf["scores"]["dividend"]["supported"] == 0


@pytest.mark.parametrize(
    ("quote_type", "country", "currency", "expected"),
    [
        ("ETF", "United States", "USD", "ETF"),
        ("EQUITY", "Canada", "CAD", "U.S.-domiciled"),
        ("EQUITY", "United States", "CAD", "USD-quoted"),
    ],
)
def test_known_unsupported_yahoo_instruments_skip_sec(
    monkeypatch, quote_type, country, currency, expected
):
    _mock_openbb(monkeypatch, {
        "symbol": "TEST", "quoteType": quote_type, "country": country,
        "currency": currency, "exchange": "NMS",
    })
    snapshot = stock_profile.build_profile("TEST")
    assert snapshot["company"]["eligible"] is False
    assert expected in snapshot["company"]["scope_message"]


def test_market_cap_needs_dated_issuer_share_verification():
    identity = _identity(entity_common_shares=None)
    result = stock_profile.evaluate_profile("TEST", _profile(), _facts(), "1", sec_identity=identity)
    assert result["metrics"]["market_cap"] is None
    assert result["scores"]["dividend"]["criteria"][7]["status"] == "unresolved"


def test_market_cap_within_both_tolerances_is_verified():
    result = stock_profile.evaluate_profile(
        "TEST", _profile(marketCap=12_100_000_000, sharesOutstanding=242_000_000),
        _facts(), "1", sec_identity=_identity())
    cap = result["metrics"]["market_cap"]
    assert cap["issuer_verified"] is True
    assert cap["share_basis"] == "weighted_average_basic"
    assert cap["yahoo_shares_outstanding"] == 242_000_000


def test_market_cap_withheld_when_shares_or_price_product_disagree():
    for profile in (_profile(sharesOutstanding=260_000_000, marketCap=13_000_000_000),
                    _profile(marketCap=13_000_000_000)):
        result = stock_profile.evaluate_profile(
            "TEST", profile, _facts(), "1", sec_identity=_identity())
        assert result["metrics"]["market_cap"] is None


def test_market_cap_withheld_when_sec_period_is_stale():
    identity = _identity()
    identity["entity_common_shares"]["as_of"] = "2023-09-01"
    result = stock_profile.evaluate_profile("TEST", _profile(), _facts(), "1", sec_identity=identity)
    assert result["metrics"]["market_cap"] is None


def test_quote_retrieval_date_is_not_presented_as_quote_date():
    profile = _profile()
    profile.pop("regularMarketTime")
    result = stock_profile.evaluate_profile("TEST", profile, _facts(), "1", sec_identity=_identity())
    assert result["quote"]["as_of"] is None
    assert result["quote"]["retrieved_at"] == result["refreshed_at"]


def test_d10_mixed_trend_is_unresolved_and_refuted_d8_adds_coverage():
    facts = _facts()
    for item, value in zip(facts["operating_cash_flow"], (30, 40, 35, 45), strict=True):
        item["value"] = value
    result = stock_profile.evaluate_profile(
        "TEST", _profile(marketCap=10_000_000_000, sharesOutstanding=200_000_000), facts, "1",
        sec_identity=_identity(entity_common_shares={
            "value": 200_000_000,
            "as_of": "2024-12-15",
            "filed": "2024-12-20",
            "accession": "0000000001-24-000001",
            "source_url": "https://www.sec.gov/Archives/edgar/data/1/0001/test.htm",
        }),
    )
    assert result["scores"]["dividend"]["criteria"][9]["status"] == "unresolved"
    assert result["scores"]["dividend"]["criteria"][7]["status"] == "refuted"
    assert result["scores"]["dividend"]["assessed"] == 3
    assert result["metrics"]["market_cap"]["issuer_verified"] is True


def test_sec_annual_fact_adapter_keeps_exact_filed_value_and_accession(monkeypatch):
    facts = {"facts": {"us-gaap": {"Revenues": {"units": {"USD": [
        {"start": "2022-12-31", "end": "2023-12-31", "val": 123456789,
         "filed": "2024-02-01", "form": "10-K", "accn": "0001", "fy": 2023, "fp": "FY"},
        {"start": "2022-12-31", "end": "2023-12-31", "val": 999,
         "filed": "2025-02-01", "form": "10-K/A", "accn": "0002", "fy": 2023, "fp": "FY"},
    ]}}}}}
    monkeypatch.setattr(sec_edgar, "cik_for", lambda ticker: "0000000001")
    monkeypatch.setattr(sec_edgar, "_cached_json", lambda url, name: facts)
    rows = sec_edgar.get_annual_facts("TEST", "2024-12-31")["revenue"]
    assert rows == [{
        "value": 123456789,
        "unit": "USD",
        "period_end": "2023-12-31",
        "period_start": "2022-12-31",
        "filed": "2024-02-01",
        "accession": "0001",
        "source_url": "https://www.sec.gov/Archives/edgar/data/1/0001/0001-index.html",
        "form": "10-K",
        "fiscal_year": 2023,
        "fiscal_period": "FY",
    }]


def test_security_title_is_matched_to_the_ticker_inline_xbrl_context():
    document = """
    <ix:nonNumeric name="dei:TradingSymbol" contextRef="class-a">TEST</ix:nonNumeric>
    <ix:nonNumeric name="dei:Security12bTitle" contextRef="class-a">Class A common stock</ix:nonNumeric>
    <ix:nonNumeric name="dei:TradingSymbol" contextRef="class-b">PREF</ix:nonNumeric>
    <ix:nonNumeric name="dei:Security12bTitle" contextRef="class-b">Preferred stock</ix:nonNumeric>
    """
    assert sec_edgar._security_title_for_ticker(document, "TEST") == "Class A common stock"
    assert sec_edgar._security_title_for_ticker(document, "PREF") == "Preferred stock"


@pytest.mark.parametrize(
    "title",
    [
        "Warrant to purchase common stock",
        "Units consisting of common stock and warrants",
        "Right to acquire common stock",
        "Convertible note exchangeable for common stock",
    ],
)
def test_common_stock_mentions_do_not_qualify_other_instruments(title):
    assert not stock_profile._verified_identity(
        "TEST", _profile(), "0000000001", _identity(security_title=title)
    )


def test_entity_common_shares_requires_an_undimensioned_instant_fact():
    document = """
    <xbrli:context id="entity"><xbrli:period><xbrli:instant>2024-12-15</xbrli:instant></xbrli:period></xbrli:context>
    <ix:nonFraction name="dei:EntityCommonStockSharesOutstanding" contextRef="entity" scale="6">240</ix:nonFraction>
    <xbrli:context id="class"><xbrli:period><xbrli:instant>2024-12-15</xbrli:instant></xbrli:period>
      <xbrli:segment><xbrldi:explicitMember dimension="dei:SecurityAxis">ClassA</xbrldi:explicitMember></xbrli:segment>
    </xbrli:context>
    <ix:nonFraction name="dei:EntityCommonStockSharesOutstanding" contextRef="class" scale="6">999</ix:nonFraction>
    """
    assert sec_edgar._entity_shares_from_filing(document) == {
        "value": 240_000_000, "as_of": "2024-12-15"
    }


def test_sec_identity_requires_domestic_ticker_exchange_and_10k_security_title(monkeypatch):
    ticker_map = {"0": {"cik_str": 1, "ticker": "TEST"}}
    submissions = {
        "name": "Test Company",
        "stateOfIncorporation": "DE",
        "tickers": ["TEST"],
        "exchanges": ["Nasdaq"],
        "filings": {"recent": {
            "form": ["10-K"], "filingDate": ["2024-02-01"],
            "reportDate": ["2023-12-31"],
            "accessionNumber": ["0000000001-24-000001"],
            "primaryDocument": ["test.htm"],
        }},
    }
    monkeypatch.setattr(
        sec_edgar, "_cached_json",
        lambda url, name, validator=None: ticker_map if "company_tickers" in name else submissions,
    )
    monkeypatch.setattr(
        sec_edgar, "_cached_text",
        lambda url, name, validator=None: '<ix:nonNumeric name="dei:TradingSymbol" contextRef="a">TEST</ix:nonNumeric>'
        '<ix:nonNumeric name="dei:Security12bTitle" contextRef="a">Common Stock</ix:nonNumeric>'
        '<xbrli:context id="entity"><xbrli:period><xbrli:instant>2024-12-15</xbrli:instant>'
        '</xbrli:period></xbrli:context>'
        '<ix:nonFraction name="dei:EntityCommonStockSharesOutstanding" contextRef="entity" scale="6">240</ix:nonFraction>',
    )
    identity = sec_edgar.get_company_identity("TEST", "2024-12-31")
    assert identity["domestic"] is True
    assert identity["ticker_verified"] is True
    assert identity["security_title"] == "Common Stock"
    assert identity["ticker_count"] == 1
    assert identity["latest_annual_report_date"] == "2023-12-31"
    assert identity["entity_common_shares"] == {
        "value": 240_000_000,
        "as_of": "2024-12-15",
        "source_url": "https://www.sec.gov/Archives/edgar/data/1/000000000124000001/test.htm",
        "filed": "2024-02-01",
        "accession": "0000000001-24-000001",
    }


def test_malformed_sec_submissions_are_not_cached_as_valid_data(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(sec_edgar, "get_config", lambda: {"data_cache_dir": str(tmp_path)})
    monkeypatch.setattr(sec_edgar, "_fetch_json", lambda url: calls.append(url) or {})
    with pytest.raises(sec_edgar.VendorUnavailableError, match="incomplete company submissions"):
        sec_edgar._cached_json(
            "https://example.test/submissions", "submissions.json",
            validator=sec_edgar._valid_submissions,
        )
    assert len(calls) == 1
    assert not (tmp_path / "sec_edgar" / "submissions.json").exists()


def test_malformed_sec_ticker_map_is_rejected_before_cache_write(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(sec_edgar, "get_config", lambda: {"data_cache_dir": str(tmp_path)})
    monkeypatch.setattr(sec_edgar, "_fetch_json", lambda url: calls.append(url) or {})
    with pytest.raises(sec_edgar.VendorUnavailableError, match="incomplete"):
        sec_edgar._cached_json(
            "https://example.test/tickers", "tickers.json", validator=sec_edgar._valid_ticker_map
        )
    assert calls
    assert not (tmp_path / "sec_edgar" / "tickers.json").exists()


def test_valid_ticker_map_with_missing_symbol_is_distinct_from_bad_provider_data(monkeypatch):
    ticker_map = {"0": {"cik_str": 1, "ticker": "OTHER", "title": "Other Company"}}
    monkeypatch.setattr(sec_edgar, "_cached_json", lambda url, name, validator=None: ticker_map)
    identity = sec_edgar.get_company_identity("MISSING")
    assert identity["cik"] is None
    assert identity["ticker_verified"] is False


def test_non_domestic_sec_identity_skips_cover_retrieval(monkeypatch):
    ticker_map = {"0": {"cik_str": 1, "ticker": "TEST", "title": "Test Company"}}
    submissions = {
        "name": "Foreign Company", "stateOfIncorporation": "XX",
        "tickers": ["TEST"], "exchanges": ["Nasdaq"],
        "filings": {"recent": {
            "form": ["10-K"], "filingDate": ["2024-02-01"],
            "reportDate": ["2023-12-31"], "accessionNumber": ["0000000001-24-000001"],
            "primaryDocument": ["test.htm"],
        }},
    }
    monkeypatch.setattr(
        sec_edgar, "_cached_json",
        lambda url, name, validator=None: ticker_map if "company_tickers" in name else submissions,
    )

    def no_cover(url, name, validator=None):
        raise AssertionError("Unsupported filer should skip cover retrieval")

    monkeypatch.setattr(sec_edgar, "_cached_text", no_cover)
    identity = sec_edgar.get_company_identity("TEST")
    assert identity["domestic"] is False
    assert identity["security_title"] is None
    assert identity["security_source_url"] is None


def test_build_profile_keeps_confirmed_etf_as_a_scoped_snapshot(monkeypatch):
    _mock_openbb(monkeypatch, {
        "symbol": "TEST", "quoteType": "ETF", "country": "United States", "currency": "USD",
    })
    snapshot = stock_profile.build_profile("TEST")
    assert snapshot["company"]["eligible"] is False
    assert snapshot["company"]["scope_message"]
    assert set(snapshot["annual_facts"]) == {
        "revenue", "net_income", "gross_profit", "operating_cash_flow", "investing_cash_flow",
        "capital_expenditure", "free_cash_flow",
    }
    assert all(not facts for facts in snapshot["annual_facts"].values())


def test_build_profile_rejects_truncated_equity_identity(monkeypatch):
    _mock_openbb(monkeypatch, {
        "symbol": "TEST", "quoteType": "EQUITY",
    })
    with pytest.raises(ValueError, match="incomplete equity identity"):
        stock_profile.build_profile("TEST")


def test_build_profile_scopes_etf_without_equity_metadata(monkeypatch):
    _mock_openbb(monkeypatch, {
        "symbol": "TEST", "quoteType": "ETF",
    })
    snapshot = stock_profile.build_profile("TEST")

    assert snapshot["company"]["eligible"] is False
    assert "ETF instruments" in snapshot["company"]["scope_message"]


def test_build_profile_rejects_an_empty_or_malformed_yahoo_response(monkeypatch):
    _mock_openbb(monkeypatch, {})
    with pytest.raises(ValueError, match="invalid company profile"):
        stock_profile.build_profile("TEST")


def test_openbb_profile_mapping_keeps_quote_time_and_provider(monkeypatch):
    _mock_openbb(monkeypatch, {
        "symbol": "TEST", "quote_type": "EQUITY", "country": "United States",
        "currency": "USD", "exchange": "NMS", "name": "Test Company",
        "market_cap": 12_000_000_000,
    })
    snapshot = stock_profile.build_profile("TEST")
    assert snapshot["company"]["name"] == "Test Company"
    assert snapshot["quote"]["price"] == 50
    assert snapshot["quote"]["as_of"] == "2024-12-31T00:00:00+00:00"
    assert snapshot["sources"][-1]["provider"] == "yfinance"


def test_build_profile_rejects_quote_for_a_different_ticker(monkeypatch):
    _mock_openbb(monkeypatch)
    monkeypatch.setattr(openbb, "equity_quote", lambda symbol: ({
        "symbol": "OTHER", "last_price": 50.0,
        "last_price_datetime": "2024-12-31T00:00:00Z",
    }, "yfinance"))
    with pytest.raises(ValueError, match="quote for a different ticker"):
        stock_profile.build_profile("TEST")


def test_openbb_fact_mapping_keeps_accession_and_filing_date():
    facts = stock_profile._normalize_sec_facts([{
        "value": 123, "unit": "USD", "period_beginning": "2023-01-01",
        "period_ending": "2023-12-31", "reported_date": "2024-02-01",
        "form": "10-K", "span": "annual", "accession": "0000000001-24-000001",
        "cik": 1, "fiscal_year": 2023, "fiscal_period": "FY",
    }], "2024-12-31")
    assert facts == [{
        "value": 123, "unit": "USD", "period_end": "2023-12-31",
        "period_start": "2023-01-01", "filed": "2024-02-01",
        "accession": "0000000001-24-000001",
        "source_url": "https://www.sec.gov/Archives/edgar/data/1/000000000124000001/0000000001-24-000001-index.html",
        "form": "10-K", "fiscal_year": 2023, "fiscal_period": "FY",
    }]


def _supplemental_data(*, payout_ratio=0.20, dividend_growth=True,
                      high_yield=True, pay_each_year=True,
                      high_current_pe=False, high_growth=True):
    revenue = [(_fact(f"{year}-12-31", year, 100)
                | {"fiscal_year": year, "fiscal_period": "FY"})
               for year in range(2021, 2026)]
    dividend_events = []
    for year in range(2021, 2026):
        amount = payout_ratio if year == 2025 else (
            payout_ratio * 0.75 if dividend_growth else payout_ratio * 1.25
        )
        if not pay_each_year and year == 2023:
            continue
        for month in (3, 6, 9, 12):
            dividend_events.append({
                "ex_dividend_date": f"{year}-{month:02d}-15", "amount": amount,
                "type": "regular",
            })
    eps_rows = [{
        "value": 4.0, "unit": "USD / shares", "period_start": "2025-01-01",
        "period_end": "2025-12-31", "filed": "2026-02-01",
        "accession": "0000000001-26-000001", "source_url": "https://www.sec.gov/facts",
    }]
    quarter_eps = []
    price_rows = []
    price_values = (100, 110, 90, 120, 100)
    for index in range(20):
        event_date = date(2021, 1, 15) + timedelta(days=91 * index)
        quarter_eps.append({"date": event_date.isoformat(), "eps_actual": 1.0})
        if index % 4 == 3:
            year_index = index // 4
            price_rows.append({
                "date": (event_date + timedelta(days=1)).isoformat(),
                "close": price_values[year_index],
            })
    estimates = [{"fiscal_year": 2028, "period_end": "2028-12-31",
                  "mean": 150 if high_growth else 120,
                  "currency": "USD", "number_of_analysts": 5}]
    return {
        "dividends": dividend_events,
        "diluted_eps": eps_rows,
        "eps_history": quarter_eps,
        "historical_prices": price_rows,
        "revenue_estimates": estimates,
        "dividend_coverage": {"start_date": "2018-01-01", "end_date": "2025-12-31"},
        "splits": [],
        "split_coverage": "complete_history",
    }, revenue, (200 if high_current_pe else (20 if high_yield else 200))


@pytest.mark.parametrize(
    ("scenario", "expected"),
    [
        ("supported", {"D2": "supported", "D3": "supported", "D4": "supported",
                        "D7": "supported", "D11": "supported", "G6": "supported",
                        "G3": "supported"}),
        ("refuted", {"D2": "refuted", "D3": "refuted", "D4": "refuted",
                      "D7": "refuted", "D11": "refuted", "G6": "refuted",
                      "G3": "refuted"}),
        ("unresolved", {"D2": "unresolved", "D3": "unresolved", "D4": "unresolved",
                         "D7": "unresolved", "D11": "unresolved", "G6": "unresolved",
                         "G3": "unresolved"}),
    ],
)
def test_openbb_criteria_have_fixture_pass_fail_and_unresolved_cases(scenario, expected):
    if scenario == "supported":
        extra, facts, price = _supplemental_data()
    elif scenario == "refuted":
        extra, facts, price = _supplemental_data(
            payout_ratio=0.80, dividend_growth=False, high_yield=False,
            pay_each_year=False, high_current_pe=True, high_growth=False,
        )
    else:
        extra, annual_facts, price = ({}, _facts(), None)
        facts = annual_facts
    if scenario != "unresolved":
        annual_facts = {"revenue": facts}
    profile = _profile(regularMarketPrice=price,
                       regularMarketTime="2025-12-31T00:00:00+00:00")
    growth, dividend = stock_profile._score_openbb_criteria(
        profile, annual_facts, extra, profile["regularMarketTime"],
        "2026-01-01T00:00:00+00:00", {"equity": "yfinance"},
    )
    results = {**growth, **dividend}
    assert {key: results[key]["status"] for key in expected} == expected
    if scenario != "unresolved":
        assert all(results[key]["as_of"] for key in expected)
        assert all("OpenBB" in results[key]["source"] for key in expected)


def test_openbb_rejects_an_unexpected_provider(monkeypatch):
    class Response:
        status_code = 200
        ok = True

        @staticmethod
        def json():
            return {"results": [{"symbol": "TEST"}], "provider": "nasdaq"}

    monkeypatch.setattr(openbb.requests, "get", lambda *args, **kwargs: Response())
    with pytest.raises(openbb.OpenBBError, match="expected 'yfinance'"):
        openbb.equity_profile("TEST")


def test_openbb_identity_uses_sec_cover_and_share_facts(monkeypatch):
    profile = _profile()
    fact = {
        "symbol": "TEST", "value": 240_000_000, "unit": "shares",
        "period_ending": "2024-12-15", "reported_date": "2024-12-20",
        "accession": "0000000001-24-000001", "cik": 1,
        "form": "10-K", "span": "annual",
    }
    seen = []
    def facts_for(symbol, concept):
        seen.append(concept)
        return [fact], "sec"
    monkeypatch.setattr(openbb, "sec_company_facts", facts_for)
    cover = {
        "cik": "0000000001", "period_ending": "2024-12-31",
        "trading_symbols": ["TEST"],
        "cover_page": {
            "Entity Incorporation, State or Country Code": "DE",
            "12(b) Securities": [{
                "Symbol": "TEST", "Title": "Class A common stock", "Exchange": "NASDAQ",
            }],
        },
    }
    identity = stock_profile._openbb_identity(
        profile, "0000000001", {"revenue": [_fact("2024-12-31", 2024, 100)]},
        cover,
    )
    assert identity["domestic"] is True
    assert identity["ticker_verified"] is True
    assert identity["security_title"] == "Class A common stock"
    assert identity["entity_common_shares"]["value"] == 240_000_000
    assert "WeightedAverageNumberOfSharesOutstandingBasic" in seen
    assert "EntityCommonStockSharesOutstanding" not in seen
    assert stock_profile._verified_identity("TEST", profile, identity["cik"], identity)


@pytest.mark.parametrize(
    ("ticker", "security_rows", "expected_tickers", "eligible"),
    [
        ("KO", [
            {"Symbol": "KO", "Title": "Common Stock, $0.25 Par Value", "Exchange": "NYSE"},
            {"Symbol": "KO26", "Title": "1.875% Notes Due 2026", "Exchange": "NYSE"},
        ], ["KO"], True),
        ("GOOG", [
            {"Symbol": "GOOGL", "Title": "Class\u00a0A Common Stock, $0.001 par value", "Exchange": "NASDAQ"},
            {"Symbol": "GOOG", "Title": "Class C Capital Stock, $0.001 par value", "Exchange": "NASDAQ"},
        ], ["GOOG", "GOOGL"], False),
    ],
)
def test_real_sec_cover_shapes_retain_issuer_facts_but_count_equity_listings(
    monkeypatch, ticker, security_rows, expected_tickers, eligible,
):
    profile = _profile(symbol=ticker, exchange="NMS" if ticker == "GOOG" else "NYQ")
    cik = "0001652044" if ticker == "GOOG" else "0000021344"
    annual_fact = {
        "symbol": ticker, "value": 100, "unit": "USD",
        "period_beginning": "2024-01-01", "period_ending": "2024-12-31",
        "reported_date": "2025-02-01", "form": "10-K", "span": "annual",
        "accession": "0001628280-25-000001", "cik": int(cik),
    }
    monkeypatch.setattr(openbb, "sec_company_facts", lambda symbol, fact: ([annual_fact], "sec"))
    headers = {
        "cik": cik,
        "period_ending": "2024-12-31",
        "trading_symbols": ["KO", "KO26"] if ticker == "KO" else ["GOOG, GOOGL"],
        "cover_page": {
            "Entity Incorporation, State or Country Code": "DE",
            "12(b) Securities": security_rows,
        },
    }
    identity = stock_profile._openbb_identity(
        profile, cik, {"revenue": [stock_profile._normalize_sec_facts(
            [annual_fact], "2026-12-05", ticker, cik
        )[0]]}, headers,
    )
    assert identity["issuer_facts_verified"] is True
    assert identity["listed_tickers"] == expected_tickers
    assert identity["ticker_count"] == len(expected_tickers)
    assert identity["security_title"] == security_rows[0 if ticker == "KO" else 1]["Title"]
    assert stock_profile._verified_identity(ticker, profile, cik, identity) is eligible


def test_sec_facts_keep_annual_8k_rows_but_prefer_10k_for_the_same_period():
    def row(form, period_end, accession, value, filed, start="2022-12-31"):
        return {"symbol": "KO", "cik": "0000021344", "period_beginning": start,
                "period_ending": period_end, "reported_date": filed, "form": form,
                "accession": accession, "unit": "USD", "value": value,
                "span": "annual"}

    facts = stock_profile._normalize_sec_facts([
        row("8-K", "2023-12-31", "0001-23-000001", 10, "2024-02-01"),
        row("10-K", "2024-12-31", "0001-25-000002", 20, "2025-02-01", "2023-12-31"),
        row("8-K/A", "2024-12-31", "0001-25-000003", 99, "2025-03-01", "2023-12-31"),
        row("8-K", "2022-06-30", "0001-22-000004", 5, "2022-08-01", "2022-04-01"),
    ], "2026-12-05", "KO", "0000021344")
    by_period = {fact["period_end"]: fact for fact in facts}
    assert set(by_period) == {"2023-12-31", "2024-12-31"}
    assert by_period["2023-12-31"]["form"] == "8-K"
    assert by_period["2023-12-31"]["accession"] == "0001-23-000001"
    assert by_period["2024-12-31"]["form"] == "10-K"
    assert by_period["2024-12-31"]["value"] == 20


def test_sec_facts_from_a_different_cik_are_discarded():
    row = {
        "symbol": "KO", "value": 100, "unit": "USD",
        "period_beginning": "2024-01-01", "period_ending": "2024-12-31",
        "reported_date": "2025-02-01", "form": "10-K", "span": "annual",
        "accession": "0001652044-25-000001", "cik": 1652044,
    }
    assert stock_profile._normalize_sec_facts([row], "2026-12-05", "KO", "0000021344") == []


def test_daily_fallback_uses_only_completed_bars_and_preserves_session_date():
    rows = [
        {"date": "2026-12-03", "close": 90.0},
        {"date": "2026-12-04", "close": 95.0},
    ]
    before_close = datetime(2026, 12, 4, 14, 40, tzinfo=timezone.utc)
    after_close = datetime(2026, 12, 4, 21, 1, tzinfo=timezone.utc)
    assert stock_profile._latest_historical_price(rows, now=before_close) == {
        "date": date(2026, 12, 3), "close": 90.0,
    }
    assert stock_profile._latest_historical_price(rows, now=after_close) == {
        "date": date(2026, 12, 4), "close": 95.0,
    }


def test_refresh_does_not_use_same_day_bar_when_history_request_spans_market_close(monkeypatch):
    _mock_openbb(monkeypatch)
    monkeypatch.setattr(openbb, "equity_quote", lambda symbol: ({
        "symbol": symbol, "last_price": 95.0,
    }, "yfinance"))
    now = datetime(2026, 12, 4, 20, 59, tzinfo=timezone.utc)

    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            return now.astimezone(tz)

    def history(*args):
        nonlocal now
        now += timedelta(minutes=2)
        return [
            {"date": "2026-12-03", "close": 90.0},
            {"date": "2026-12-04", "close": 95.0},
        ], "yfinance"

    monkeypatch.setattr(stock_profile, "datetime", Clock)
    monkeypatch.setattr(openbb, "equity_historical_prices", history)
    quote = stock_profile.build_profile("TEST")["quote"]
    assert quote["price"] == 90.0
    assert quote["as_of"] == "2026-12-03"
    assert quote["price_basis"] == "daily_close"


@pytest.mark.parametrize("payload", [["gateway error"], {"error": "provider failed"}])
def test_openbb_rejects_malformed_and_2xx_error_payloads(monkeypatch, payload):
    class Response:
        status_code = 200
        ok = True

        @staticmethod
        def json():
            return payload

    monkeypatch.setattr(openbb.requests, "get", lambda *args, **kwargs: Response())
    with pytest.raises(openbb.OpenBBError):
        openbb.equity_profile("TEST")


def test_openbb_transport_unavailable_has_distinct_worker_exit_code(monkeypatch, capsys):
    _mock_openbb(monkeypatch)
    monkeypatch.setattr(
        openbb, "equity_profile",
        lambda symbol: (_ for _ in ()).throw(openbb.OpenBBUnavailableError("offline")),
    )
    assert stock_profile.main(["TEST"]) == 3
    assert "offline" in capsys.readouterr().err


def test_worker_writes_a_complete_snapshot_atomically_and_keeps_old_data_on_failure(tmp_path, monkeypatch):
    output = tmp_path / "profile.json"
    output.write_text('{"ticker":"OLD"}', encoding="utf-8")
    monkeypatch.setattr(stock_profile, "build_profile", lambda ticker: {
        "schema_version": 1, "ticker": ticker, "company": {"eligible": False},
    })
    assert stock_profile.main(["TEST", "--output", str(output)]) == 0
    assert json.loads(output.read_text(encoding="utf-8"))["ticker"] == "TEST"

    output.write_text('{"ticker":"PRESERVED"}', encoding="utf-8")

    def fail_build(ticker):
        raise RuntimeError("provider error")

    monkeypatch.setattr(stock_profile, "build_profile", fail_build)
    assert stock_profile.main(["TEST", "--output", str(output)]) == 1
    assert json.loads(output.read_text(encoding="utf-8"))["ticker"] == "PRESERVED"


def test_sec_fallbacks_keep_primary_tag_and_latest_amendment(monkeypatch):
    primary = [{
        "value": 100, "unit": "USD", "period_beginning": "2023-01-01",
        "period_ending": "2023-12-31", "reported_date": "2024-02-01",
        "form": "10-K", "span": "annual", "accession": "primary",
        "cik": 1,
    }, {
        "value": 110, "unit": "USD", "period_beginning": "2023-01-01",
        "period_ending": "2023-12-31", "reported_date": "2024-02-01",
        "form": "10-K/A", "span": "annual", "accession": "amendment",
        "cik": 1,
    }]
    fallback = [{
        "value": 999, "unit": "USD", "period_beginning": "2023-01-01",
        "period_ending": "2023-12-31", "reported_date": "2026-02-01",
        "form": "10-K", "span": "annual", "accession": "fallback",
        "cik": 1,
    }]
    monkeypatch.setattr(openbb, "sec_company_facts", lambda symbol, concept: (
        (primary if concept == stock_profile._OPENBB_FACT_TAGS["revenue"][0]
         else fallback) if concept in stock_profile._OPENBB_FACT_TAGS["revenue"][:2]
        else [], "sec"
    ))
    facts, _ = stock_profile._openbb_annual_facts("TEST", "0000000001")
    assert len(facts["revenue"]) == 1
    assert facts["revenue"][0]["value"] == 110
    assert facts["revenue"][0]["accession"] == "amendment"
    identity = stock_profile._openbb_identity(
        _profile(), "0000000001", facts,
        {"cik": "0000000001", "trading_symbols": ["TEST"]},
    )
    assert identity["security_source_url"].endswith("amendment-index.html")


def test_dividend_and_annual_eps_windows_require_matching_complete_evidence():
    data, annual, _ = _supplemental_data()
    data["dividend_coverage"] = {"start_date": "2024-01-01", "end_date": "2024-12-31"}
    growth, dividend = stock_profile._score_openbb_criteria(
        _profile(regularMarketTime="2025-12-31"), {"revenue": annual}, data,
        "2025-12-31", "2026-01-01", {"equity": "yfinance", "sec": "sec"},
    )
    assert dividend["D2"]["status"] == "unresolved"
    assert dividend["D3"]["status"] == "unresolved"
    assert dividend["D4"]["status"] == "unresolved"
    assert dividend["D7"]["status"] == "unresolved"

    data, annual, _ = _supplemental_data()
    data["diluted_eps"][0]["period_start"] = "2024-01-02"
    _, dividend = stock_profile._score_openbb_criteria(
        _profile(), {"revenue": annual}, data, "2025-12-31", "2026-01-01",
        {"equity": "yfinance", "sec": "sec"},
    )
    assert dividend["D2"]["status"] == "unresolved"


@pytest.mark.parametrize(
    ("splits", "coverage", "expected"),
    [
        ([], "complete_history", "supported"),
        ([], None, "unresolved"),
        ([{"date": "2025-06-01", "numerator": 2, "denominator": 1}],
         "complete_history", "unresolved"),
    ],
)
def test_d2_requires_a_verified_split_compatible_share_basis(splits, coverage, expected):
    data, annual, _ = _supplemental_data()
    data["splits"] = splits
    data["split_coverage"] = coverage
    _, dividend = stock_profile._score_openbb_criteria(
        _profile(), {"revenue": annual}, data, "2025-12-31", "2026-01-01",
        {"equity": "yfinance", "sec": "sec"},
    )
    assert dividend["D2"]["status"] == expected


def test_unlabeled_dividends_count_as_regular_and_special_rows_are_excluded():
    rule = ("The provider does not label dividends; each dividend is counted as "
            "regular unless the provider marks it special.")
    data, annual, _ = _supplemental_data()
    for event in data["dividends"]:
        event.pop("type")
    _, dividend = stock_profile._score_openbb_criteria(
        _profile(), {"revenue": annual}, data, "2025-12-31", "2026-01-01",
        {"equity": "yfinance", "sec": "sec"},
    )
    for key in ("D2", "D3", "D4", "D7"):
        assert dividend[key]["status"] != "unresolved", key
        assert rule in dividend[key]["reason"], key

    events = stock_profile._dividend_events([
        {"date": "2025-03-01", "amount": 1.0},
        {"date": "2025-04-01", "amount": 5.0, "type": "Special"},
    ])
    assert [e["classification"] for e in events] == ["regular", "special"]
    assert [e["labeled"] for e in events] == [False, True]
    period = {"period_start": "2025-01-01", "period_end": "2025-12-31"}
    coverage = data["dividend_coverage"]
    assert stock_profile._dividends_in_period(events, period, coverage) == 1.0


def test_five_contiguous_annual_periods_allow_shared_fiscal_year_metadata():
    data, annual, _ = _supplemental_data()
    for fact in annual:
        fact["fiscal_year"] = 2025
    _, dividend = stock_profile._score_openbb_criteria(
        _profile(), {"revenue": annual}, data, "2025-12-31", "2026-01-01",
        {"equity": "yfinance", "sec": "sec"},
    )
    assert dividend["D7"]["status"] == "supported"


def test_revenue_estimate_requires_currency_and_fiscal_year_anchor():
    actual = [_fact("2024-12-31", 2024, 100)]
    source = "OpenBB (yfinance)"
    relative = [{"period": "+3y", "mean": 200, "currency": "USD",
                 "number_of_analysts": 4}]
    assert stock_profile._score_revenue_estimate(
        actual, relative, source, "2026-01-01", "USD"
    )["status"] == "unresolved"
    anchored = [{"fiscal_year": 2027, "period_end": "2027-12-31",
                 "mean": 120, "currency": "EUR", "number_of_analysts": 4}]
    assert stock_profile._score_revenue_estimate(
        actual, anchored, source, "2026-01-01", "USD"
    )["status"] == "unresolved"


def test_g3_handles_february_29_actual_fiscal_year_end():
    actual = [{
        "period_start": "2023-03-01", "period_end": "2024-02-29",
        "fiscal_year": 2024, "fiscal_period": "FY", "value": 100,
        "unit": "USD", "filed": "2024-04-01", "accession": "a",
    }]
    estimate = [{"fiscal_year": 2027, "period_end": "2027-02-28",
                 "mean": 150, "currency": "USD", "number_of_analysts": 4}]
    result = stock_profile._score_revenue_estimate(
        actual, estimate, "OpenBB (yfinance)", "2026-01-01", "USD"
    )
    assert result["status"] == "supported"


@pytest.mark.parametrize("symbol", ["GOOG", "GOOGL"])
def test_openbb_transport_verifies_both_google_share_classes_and_keeps_facts(
    monkeypatch, symbol
):
    snapshot = _run_google_transport_profile(monkeypatch, symbol, fact_cik=1652044)
    identity = snapshot["company"]["sec_identity"]
    assert identity["issuer_facts_verified"] is True
    assert identity["ticker_verified"] is True
    assert snapshot["company"]["eligible"] is False
    assert snapshot["annual_facts"]["revenue"][0]["value"] == 100
    assert snapshot["annual_facts"]["revenue"][0]["accession"] == "0001652044-24-000001"
    assert snapshot["metrics"]["market_cap"] is None


def test_openbb_transport_suppresses_sec_facts_with_a_mismatched_row_cik(monkeypatch):
    snapshot = _run_google_transport_profile(monkeypatch, "GOOGL", fact_cik=9999999)
    assert snapshot["company"]["sec_identity"]["issuer_facts_verified"] is False
    assert snapshot["annual_facts"]["revenue"] == []


def test_openbb_transport_suppresses_sec_facts_without_exact_cover_security(monkeypatch):
    snapshot = _run_google_transport_profile(
        monkeypatch, "GOOGL", fact_cik=1652044, cover_mismatch=True
    )
    assert snapshot["company"]["sec_identity"]["issuer_facts_verified"] is False
    assert snapshot["annual_facts"]["revenue"] == []


def _run_google_transport_profile(monkeypatch, symbol, fact_cik, cover_mismatch=False):
    monkeypatch.setenv("OPENBB_API_URL", "http://127.0.0.1:16901")

    class Response:
        status_code = 200
        ok = True

        def __init__(self, payload):
            self.payload = payload

        def json(self):
            return self.payload

    def get(url, **kwargs):
        path = url.split("/api/v1/", 1)[-1].split("?", 1)[0]
        params = kwargs["params"]
        if path == "equity/profile":
            results, provider = [{"symbol": symbol, "issue_type": "EQUITY",
                "hq_country": "United States", "currency": "USD",
                "stock_exchange": "NMS", "name": "Alphabet Inc."}], "yfinance"
        elif path == "equity/price/quote":
            results, provider = [{"symbol": symbol, "last_price": 100,
                "last_price_datetime": "2024-12-31T21:00:00Z"}], "yfinance"
        elif path == "sec/cik_map":
            results, provider = [{"cik": 1652044}], "sec"
        elif path == "equity/compare/company_facts":
            if params.get("fact") == "RevenueFromContractWithCustomerExcludingAssessedTax":
                results = [{"symbol": symbol, "cik": fact_cik, "value": 100,
                    "unit": "USD", "period_beginning": "2023-01-01",
                    "period_ending": "2023-12-31", "reported_date": "2024-02-01",
                    "form": "10-K", "span": "annual", "accession": "0001652044-24-000001",
                    "fiscal_year": 2023, "fiscal_period": "FY"}]
            elif params.get("fact") == "WeightedAverageNumberOfSharesOutstandingBasic":
                results = [{"symbol": symbol, "cik": 1652044, "value": 12_000_000,
                    "unit": "shares", "period_ending": "2024-12-01", "form": "10-K", "span": "annual",
                    "reported_date": "2024-12-20", "accession": "0001652044-24-000002"}]
            else:
                results = []
            provider = "sec"
        elif path == "sec/filing_headers":
            results, provider = [{"cik": "0001652044", "period_ending": "2023-12-31",
                "trading_symbols": ["GOOG", "GOOGL"], "cover_page": {
                    "Entity Incorporation, State or Country Code": "DE",
                    "12(b) Securities": [
                        {"Symbol": "GOOG", "Title": "Class C common stock", "Exchange": "NASDAQ"},
                        {"Symbol": "GOOGL",
                         "Title": "Class A preferred stock" if cover_mismatch else "Class A common stock",
                         "Exchange": "NASDAQ"},
                    ],
                }}], "sec"
        elif path == "equity/price/historical":
            results, provider = [], "yfinance"
        else:
            raise AssertionError(f"Unexpected OpenBB route {path}")
        return Response({"results": results, "provider": provider})

    monkeypatch.setattr(openbb.requests, "get", get)
    return stock_profile.build_profile(symbol)


def test_dual_class_identity_keeps_dated_close_and_facts_but_withholds_score():
    facts = _facts()
    identity = _identity(ticker_count=2, listed_tickers=["GOOG", "GOOGL"])
    snapshot = stock_profile.evaluate_profile(
        "GOOGL", _profile(symbol="GOOGL"), facts, "0000000001",
        sec_identity=identity,
    )
    assert snapshot["company"]["eligible"] is False
    assert snapshot["quote"]["as_of"] == "2025-01-01T00:00:00+00:00"
    assert snapshot["annual_facts"]["revenue"] == facts["revenue"]
    assert snapshot["metrics"]["market_cap"] is None
    assert snapshot["scores"]["growth"]["assessed"] == 0


def test_worker_entry_point_uses_configured_openbb_transport_only(monkeypatch):
    origin = "http://127.0.0.1:16900"
    monkeypatch.setenv("OPENBB_API_URL", origin)
    requested = []

    class Response:
        status_code = 200
        ok = True

        def __init__(self, payload):
            self.payload = payload

        def json(self):
            return self.payload

    def get(url, **kwargs):
        requested.append(url)
        path = url.split("/api/v1/", 1)[-1].split("?", 1)[0]
        if path == "equity/profile":
            results, provider = [{"symbol": "TEST", "issue_type": "EQUITY",
                "hq_country": "United States", "currency": "USD",
                "stock_exchange": "NMS", "name": "Test Company"}], "yfinance"
        elif path == "equity/price/quote":
            results, provider = [{"symbol": "TEST", "last_price": 50,
                "last_price_datetime": "2024-12-31"}], "yfinance"
        elif path == "sec/cik_map":
            results, provider = [{"cik": "0000000001"}], "sec"
        elif path in ("equity/compare/company_facts", "sec/filing_headers"):
            results, provider = [], "sec"
        elif path == "equity/price/historical":
            results, provider = [{"symbol": "TEST", "date": "2024-12-31", "close": 50}], "yfinance"
        else:
            raise AssertionError(f"Unexpected OpenBB route: {path}")
        return Response({"results": results, "provider": provider})

    monkeypatch.setattr(openbb.requests, "get", get)
    snapshot = stock_profile.build_profile("TEST")
    assert snapshot["quote"]["as_of"] == "2024-12-31"
    assert requested and all(url.startswith(origin + "/api/v1/") for url in requested)

    source = Path(stock_profile.__file__).read_text(encoding="utf-8")
    tree = ast.parse(source)
    imported_modules = {
        alias.name for node in ast.walk(tree)
        if isinstance(node, (ast.Import, ast.ImportFrom)) for alias in node.names
    }
    assert not any(name == "yfinance" or name.startswith("sec_edgar")
                   for name in imported_modules)
    assert "sec_edgar" not in source
    assert "yfinance" not in imported_modules


def test_current_pe_ignores_eps_after_quote_date():
    rows = [{"date": f"2025-{month:02d}-01", "eps_actual": 1}
            for month in (1, 4, 7, 10)]
    result = stock_profile._historical_pe(
        rows, {date(2025, 12, 30): 100}, 100, "2025-09-30", "OpenBB (yfinance)"
    )
    assert result["D11"]["status"] == "unresolved"
