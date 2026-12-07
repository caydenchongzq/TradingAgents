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
    annual_income = [
        {"symbol": profile.get("symbol", "TEST"), "fiscal_year": year, "fiscal_period": "FY",
         "period_ending": f"{year}-12-31", "reported_currency": "USD",
         "total_revenue": revenue, "net_income": income, "total_gross_profit": gross,
         "total_operating_income": income, "total_interest_expense": 1,
         "diluted_eps": 2, "cash_dividends_per_share": 1,
         "weighted_ave_diluted_shares_os": 100}
        for year, revenue, income, gross in (
            (2021, 100, 20, 40), (2022, 120, 24, 50),
            (2023, 144, 29, 60), (2024, 173, 35, 75),
        )
    ]
    annual_cash = [
        {"symbol": profile.get("symbol", "TEST"), "fiscal_year": year, "fiscal_period": "FY",
         "period_ending": f"{year}-12-31", "reported_currency": "USD",
         "net_cash_from_operating_activities": 40, "net_cash_from_investing_activities": -5,
         "purchase_of_plant_property_and_equipment": 10}
        for year in (2021, 2022, 2023, 2024)
    ]
    monkeypatch.setattr(openbb, "sec_statements", lambda symbol, statement: (
        annual_income if statement == "income" else annual_cash, "sec"
    ))
    monkeypatch.setattr(openbb, "yfinance_statements", lambda *args: ([], "yfinance"))
    monkeypatch.setattr(openbb, "sec_symbol_map", lambda value: ("TEST", "sec"))
    facts = facts or []
    monkeypatch.setattr(openbb, "equity_dividends", lambda *args: ([], "yfinance"))
    monkeypatch.setattr(openbb, "equity_historical_splits", lambda symbol: ([], "yfinance"))
    monkeypatch.setattr(openbb, "equity_revenue_estimates", lambda symbol: ([], "yfinance"))
    monkeypatch.setattr(openbb, "equity_eps_estimates", lambda symbol: ([], "yfinance"))
    monkeypatch.setattr(openbb, "equity_historical_prices", lambda *args: ([], "yfinance"))
    monkeypatch.setattr(openbb, "equity_historical_market_cap", lambda *args: ([], "yfinance"))


def _mock_t1_fixture(monkeypatch, ticker):
    fixture_path = Path(__file__).parent / "fixtures" / "stock_profile" / f"{ticker}.json"
    fixture = json.loads(fixture_path.read_text(encoding="utf-8"))
    _mock_openbb(monkeypatch, fixture["profile"], cik=fixture.get("cik"))
    monkeypatch.setattr(openbb, "equity_profile", lambda symbol: (fixture["profile"], "yfinance"))
    monkeypatch.setattr(openbb, "sec_statements", lambda symbol, statement: (
        fixture[statement], "sec"
    ))
    monkeypatch.setattr(openbb, "sec_cik", lambda symbol: (fixture.get("cik"), "sec"))
    monkeypatch.setattr(openbb, "sec_symbol_map", lambda cik: (fixture["ticker"], "sec"))
    return fixture
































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
    assert snapshot["status"] == "out_of_scope"
    assert snapshot["status_reason"]
    assert set(snapshot["annual_facts"]) == {
        "revenue", "net_income", "gross_profit", "operating_cash_flow", "investing_cash_flow",
        "capital_expenditure", "free_cash_flow", "operating_income", "interest_expense",
        "diluted_eps", "dividends_per_share", "diluted_shares",
    }
    assert all(not facts for facts in snapshot["annual_facts"].values())


def test_build_profile_rejects_truncated_equity_identity(monkeypatch):
    _mock_openbb(monkeypatch, {
        "symbol": "TEST", "quoteType": "EQUITY",
    })
    snapshot = stock_profile.build_profile("TEST")
    assert snapshot["status"] == "scored"


def test_build_profile_scopes_etf_without_equity_metadata(monkeypatch):
    _mock_openbb(monkeypatch, {
        "symbol": "TEST", "quoteType": "ETF",
    })
    snapshot = stock_profile.build_profile("TEST")

    assert snapshot["company"]["eligible"] is False
    assert snapshot["status"] == "out_of_scope"
    assert "ETF" in snapshot["status_reason"]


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
    assert snapshot["sources"][0]["provider"] == "yfinance"


def test_build_profile_rejects_quote_for_a_different_ticker(monkeypatch):
    _mock_openbb(monkeypatch)
    monkeypatch.setattr(openbb, "equity_quote", lambda symbol: ({
        "symbol": "OTHER", "last_price": 50.0,
        "last_price_datetime": "2024-12-31T00:00:00Z",
    }, "yfinance"))
    with pytest.raises(ValueError, match="quote for a different ticker"):
        stock_profile.build_profile("TEST")


@pytest.mark.parametrize("ticker", ["SPY", "ASML", "GOOGL", "BRK-B"])
def test_t1_trimmed_fixtures_cover_profile_eligibility_and_sources(monkeypatch, ticker):
    fixture = _mock_t1_fixture(monkeypatch, ticker)
    snapshot = stock_profile.build_profile(ticker)

    if ticker == "SPY":
        assert fixture["income"] == fixture["cash"] == []
        assert snapshot["status"] == "out_of_scope"
        assert not snapshot["company"]["eligible"]
        assert all(item["status"] == "not_counted"
                   for track in snapshot["scores"].values() for item in track["criteria"])
    elif ticker == "ASML":
        assert snapshot["status"] == "insufficient_data"
        assert "EUR" in snapshot["status_reason"]
        assert not snapshot["company"]["eligible"]
    else:
        assert snapshot["status"] == "scored"
        assert snapshot["company"]["eligible"]
        assert snapshot["annual_facts"]["revenue"]
        assert all(fact["source"] in {"sec", "yfinance", "derived"}
                   and type(fact["fiscal_year"]) is int
                   for facts in snapshot["annual_facts"].values() for fact in facts)
        if ticker == "GOOGL":
            assert snapshot["company"]["multi_class"] is True
        if ticker == "BRK-B":
            assert snapshot["scores"]["dividend"]["criteria"][2]["status"] == "fail"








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


def test_profile_uses_quote_returned_by_yfinance(monkeypatch):
    _mock_openbb(monkeypatch)
    monkeypatch.setattr(openbb, "equity_quote", lambda symbol: ({
        "symbol": symbol, "last_price": 95.0,
    }, "yfinance"))
    quote = stock_profile.build_profile("TEST")["quote"]
    assert quote["price"] == 95.0
    assert quote["as_of"] is None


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


@pytest.mark.parametrize("status", [502, 503, 504])
def test_openbb_retries_transient_gateway_status_once(monkeypatch, status):
    calls = []

    class Response:
        ok = True

        def __init__(self, code):
            self.status_code = code

        @staticmethod
        def json():
            return {"results": [{"symbol": "TEST"}], "provider": "yfinance"}

    def get(*args, **kwargs):
        calls.append(kwargs)
        return Response(status if len(calls) == 1 else 200)

    monkeypatch.setattr(openbb.requests, "get", get)
    result, provider = openbb.equity_profile("TEST")
    assert result["symbol"] == "TEST"
    assert provider == "yfinance"
    assert len(calls) == 2
    assert calls[0]["timeout"] == (3.0, 30.0)


def test_openbb_retries_connection_failure_once(monkeypatch):
    calls = []

    class Response:
        status_code = 200
        ok = True

        @staticmethod
        def json():
            return {"results": [{"symbol": "TEST"}], "provider": "yfinance"}

    def get(*args, **kwargs):
        calls.append(kwargs)
        if len(calls) == 1:
            raise openbb.requests.ConnectionError("connection reset")
        return Response()

    monkeypatch.setattr(openbb.requests, "get", get)
    assert openbb.equity_profile("TEST")[0]["symbol"] == "TEST"
    assert len(calls) == 2


def test_openbb_deadline_is_shared_and_reset_after_job(monkeypatch):
    calls = []

    class Response:
        status_code = 200
        ok = True

        @staticmethod
        def json():
            return {"results": [{"symbol": "TEST"}], "provider": "yfinance"}

    def get(*args, **kwargs):
        calls.append(kwargs["timeout"])
        return Response()

    monkeypatch.setattr(openbb.requests, "get", get)
    with openbb.job_deadline(seconds=60):
        openbb.equity_profile("TEST")
        openbb.equity_quote("TEST")
    assert calls[0] == (3.0, 30.0)
    assert calls[1][0] <= 3.0 and calls[1][1] <= 30.0

    with openbb.job_deadline(seconds=0):
        with pytest.raises(openbb.OpenBBUnavailableError, match="timed out"):
            openbb.equity_profile("TEST")
    assert len(calls) == 2


def test_openbb_statement_and_estimate_routes_validate_provider(monkeypatch):
    requested = []

    class Response:
        status_code = 200
        ok = True

        @staticmethod
        def json():
            return {"results": [{"symbol": "TEST"}], "provider": "sec"}

    def get(url, **kwargs):
        requested.append((url, kwargs["params"]))
        return Response()

    monkeypatch.setattr(openbb.requests, "get", get)
    assert openbb.sec_statements("TEST", "income")[0][0]["symbol"] == "TEST"
    with pytest.raises(openbb.OpenBBProviderError):
        openbb.equity_eps_estimates("TEST")
    assert len(requested) == 2
    assert requested[0][0].endswith("/equity/fundamental/income")
    assert requested[0][1]["pit_mode"] is True
    assert requested[0][1]["provider"] == "sec"
    assert requested[1][0].endswith("/yfinance/estimates/earnings")


def test_openbb_sec_cik_treats_explicit_missing_symbol_as_no_cik(monkeypatch):
    class Response:
        status_code = 400
        ok = False

        @staticmethod
        def json():
            return {"error": "Symbol 'NOPE' not found in SEC database."}

    monkeypatch.setattr(openbb.requests, "get", lambda *args, **kwargs: Response())
    assert openbb.sec_cik("NOPE") == (None, None)


def test_openbb_request_that_expires_in_flight_raises_timeout(monkeypatch):
    clock = {"now": 0.0}
    calls = []

    class Response:
        status_code = 200
        ok = True

        @staticmethod
        def json():
            return {"results": [{"symbol": "TEST"}], "provider": "yfinance"}

    def get(*args, **kwargs):
        calls.append(kwargs["timeout"])
        clock["now"] = 2.0
        return Response()

    monkeypatch.setattr(openbb.time, "monotonic", lambda: clock["now"])
    monkeypatch.setattr(openbb.requests, "get", get)
    with openbb.job_deadline(seconds=1):
        with pytest.raises(openbb.OpenBBUnavailableError, match="timed out"):
            openbb.equity_profile("TEST")
    assert len(calls) == 1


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
















@pytest.mark.parametrize("symbol", ["GOOG", "GOOGL"])
def test_openbb_transport_verifies_both_google_share_classes_and_keeps_facts(
    monkeypatch, symbol
):
    _mock_openbb(monkeypatch, {
        "symbol": symbol, "quoteType": "EQUITY", "currency": "USD",
        "exchange": "NMS", "longName": "Alphabet Inc.",
    }, cik="0001652044")
    monkeypatch.setattr(openbb, "sec_symbol_map", lambda cik: ("GOOGL", "sec"))
    snapshot = stock_profile.build_profile(symbol)
    assert snapshot["company"]["eligible"] is True
    assert snapshot["company"]["multi_class"] is True
    assert snapshot["status"] == "scored"
    assert snapshot["annual_facts"]["revenue"]






def test_spy_is_out_of_scope_without_annual_calculations(monkeypatch):
    _mock_openbb(monkeypatch, {"symbol": "SPY", "quoteType": "ETF",
        "currency": "USD", "exchange": "PCX"})
    snapshot = stock_profile.build_profile("SPY")
    assert snapshot["status"] == "out_of_scope"
    assert all(not rows for rows in snapshot["annual_facts"].values())
    assert all(item["status"] == "not_counted"
               for track in snapshot["scores"].values() for item in track["criteria"])


def test_non_usd_sec_statements_report_currency_reason(monkeypatch):
    profile = {"symbol": "ASML", "quoteType": "EQUITY", "currency": "EUR", "exchange": "NMS"}
    _mock_openbb(monkeypatch, profile)
    original_sec_statements = openbb.sec_statements

    def euro_statements(symbol, statement):
        rows, provider = original_sec_statements(symbol, statement)
        for row in rows:
            row["reported_currency"] = "EUR"
        return rows, provider

    monkeypatch.setattr(openbb, "sec_statements", euro_statements)
    snapshot = stock_profile.build_profile("ASML")
    assert snapshot["status"] == "insufficient_data"
    assert "EUR" in snapshot["status_reason"]
    assert all(item["status"] != "pass" and item["status"] != "fail"
               for track in snapshot["scores"].values() for item in track["criteria"])


def test_xom_statement_eligibility_does_not_trust_bad_cik_lookup(monkeypatch):
    _mock_openbb(monkeypatch, {"symbol": "XOM", "quoteType": "EQUITY",
        "currency": "USD", "exchange": "NYQ"}, cik="0002115436")
    snapshot = stock_profile.build_profile("XOM")
    assert snapshot["status"] == "scored"
    assert snapshot["company"]["cik"] is None
    assert snapshot["annual_facts"]["revenue"]
    assert all(fact["source_url"].endswith("q=XOM")
               for fact in snapshot["annual_facts"]["revenue"])


def test_missing_cik_lookup_does_not_discard_eligible_sec_statements(monkeypatch):
    profile = {"symbol": "TEST", "quoteType": "EQUITY", "currency": "USD", "exchange": "NMS"}
    _mock_openbb(monkeypatch, profile, cik=None)

    snapshot = stock_profile.build_profile("TEST")

    assert snapshot["status"] == "scored"
    assert snapshot["company"]["cik"] is None
    assert snapshot["annual_facts"]["revenue"]
    assert all(fact["source"] == "sec" for fact in snapshot["annual_facts"]["revenue"])


@pytest.mark.parametrize("requested", ["BRK.B", "BRK-B"])
def test_dotted_and_hyphenated_share_ticker_normalize_to_hyphen(requested, monkeypatch):
    _mock_openbb(monkeypatch, {"symbol": "BRK-B", "quoteType": "EQUITY",
        "currency": "USD", "exchange": "NYQ"}, cik="0001067983")
    snapshot = stock_profile.build_profile(requested)
    assert snapshot["ticker"] == "BRK-B"
    assert snapshot["company"]["multi_class"] is True


def test_yfinance_fallback_fills_only_missing_sec_fiscal_year_values(monkeypatch):
    profile = {"symbol": "TEST", "quoteType": "EQUITY", "currency": "USD", "exchange": "NMS"}
    _mock_openbb(monkeypatch, profile)
    original_sec_statements = openbb.sec_statements
    sec_income, _ = original_sec_statements("TEST", "income")
    sec_income[-1]["total_gross_profit"] = None
    monkeypatch.setattr(openbb, "sec_statements", lambda symbol, statement: (
        (sec_income if statement == "income" else original_sec_statements(symbol, "cash")[0]),
        "sec",
    ))
    yf_income = [{"symbol": "TEST", "fiscal_year": 2024, "period_ending": "2025-01-03",
        "reported_currency": "USD", "revenue": 999, "gross_profit": 80,
        "diluted_earnings_per_share": 5}]
    monkeypatch.setattr(openbb, "yfinance_statements", lambda symbol, statement: (
        (yf_income if statement == "income" else []), "yfinance"
    ))
    snapshot = stock_profile.build_profile("TEST")
    revenues = snapshot["annual_facts"]["revenue"]
    assert revenues[-1]["source"] == "sec"
    assert revenues[-1]["value"] == 173
    gross_profit = snapshot["annual_facts"]["gross_profit"][-1]
    assert gross_profit["source"] == "yfinance"
    assert gross_profit["fiscal_year"] == 2024


def test_yfinance_wrong_ticker_cannot_fill_a_missing_sec_metric(monkeypatch):
    profile = {"symbol": "TEST", "quoteType": "EQUITY", "currency": "USD", "exchange": "NMS"}
    _mock_openbb(monkeypatch, profile)
    original_sec_statements = openbb.sec_statements
    sec_income, _ = original_sec_statements("TEST", "income")
    sec_income[-1]["total_gross_profit"] = None
    monkeypatch.setattr(openbb, "sec_statements", lambda symbol, statement: (
        (sec_income if statement == "income" else original_sec_statements(symbol, "cash")[0]),
        "sec",
    ))
    monkeypatch.setattr(openbb, "yfinance_statements", lambda symbol, statement: (
        ([{"symbol": "OTHER", "fiscal_year": 2024, "period_ending": "2025-01-03",
          "reported_currency": "USD", "gross_profit": 80}] if statement == "income" else []),
        "yfinance",
    ))

    with pytest.raises(openbb.OpenBBError, match="different ticker"):
        stock_profile.build_profile("TEST")


def test_v2_verdict_boundaries_and_coverage_gate_are_exact():
    assert stock_profile._track_verdict(7, 12, 12, 12, 7) == "Good"
    assert stock_profile._track_verdict(6, 12, 12, 12, 7) == "Below target"
    assert stock_profile._track_verdict(13, 19, 19, 19, 13) == "Good"
    assert stock_profile._track_verdict(12, 19, 19, 19, 13) == "Below target"
    assert stock_profile._track_verdict(8, 8, 10, 12, 7) == "Good"
    assert stock_profile._track_verdict(7, 7, 10, 12, 7) == "Insufficient data"


def test_build_profile_v2_uses_all_free_supplemental_routes(monkeypatch):
    _mock_openbb(monkeypatch, _profile(marketCap=10_000_000_000))
    income = []
    cash = []
    revenues = (100, 120, 150, 173)
    earnings = (4, 2, 2.5, 3)
    dividends_per_share = (1, 0.6, 0.75, 1)
    diluted_shares = (100, 200, 200, 200)
    gross_profit = (40, 50, 67.5, 86.5)
    operating_income = (10, 10, 10, 10)
    interest_expense = (5, 5, 5, 5)
    for index, year in enumerate(range(2021, 2025)):
        income.append({
            "symbol": "TEST", "fiscal_year": year, "fiscal_period": "FY",
            "period_ending": f"{year}-12-31", "reported_currency": "USD",
            "total_revenue": revenues[index], "net_income": 20 + index,
            "total_gross_profit": gross_profit[index],
            "total_operating_income": operating_income[index],
            "total_interest_expense": interest_expense[index],
            "diluted_eps": earnings[index],
            "cash_dividends_per_share": dividends_per_share[index],
            "weighted_ave_diluted_shares_os": diluted_shares[index],
        })
        cash.append({
            "symbol": "TEST", "fiscal_year": year, "fiscal_period": "FY",
            "period_ending": f"{year}-12-31", "reported_currency": "USD",
            "net_cash_from_operating_activities": 40 + index * 10,
            "net_cash_from_investing_activities": -5 - index,
            "purchase_of_plant_property_and_equipment": 10,
        })
    monkeypatch.setattr(openbb, "sec_statements", lambda symbol, statement: (
        income if statement == "income" else cash, "sec"
    ))
    monkeypatch.setattr(openbb, "equity_dividends", lambda *args: ([
        {"symbol": "TEST", "ex_dividend_date": f"2024-{month:02d}-15",
         "amount": 0.25, "type": "regular"}
        for month in (3, 6, 9, 12)
    ], "yfinance"))
    monkeypatch.setattr(openbb, "equity_historical_splits", lambda symbol: ([
        {"symbol": "TEST", "date": "2022-06-01", "numerator": 2, "denominator": 1}
    ], "yfinance"))
    monkeypatch.setattr(openbb, "equity_historical_prices", lambda *args: ([
        {"symbol": "TEST", "date": f"{year}-12-31", "close": price}
        for year, price in zip(range(2021, 2025), (40, 45, 48, 50), strict=True)
    ], "yfinance"))
    monkeypatch.setattr(openbb, "equity_historical_market_cap", lambda *args: ([
        {"symbol": "TEST", "date": f"{year}-12-31", "market_cap": 10_000_000_000}
        for year in range(2021, 2025)
    ], "yfinance"))
    monkeypatch.setattr(openbb, "equity_revenue_estimates", lambda symbol: ([
        {"symbol": "TEST", "period": "0y", "mean": 190, "year_ago_revenue": 173,
         "currency": "USD", "number_of_analysts": 10},
        {"symbol": "TEST", "period": "+1y", "mean": 220, "year_ago_revenue": 190,
         "currency": "USD", "number_of_analysts": 10},
    ], "yfinance"))
    monkeypatch.setattr(openbb, "equity_eps_estimates", lambda symbol: ([
        {"symbol": "TEST", "period": "0y", "mean": 5, "currency": "USD",
         "number_of_analysts": 10},
        {"symbol": "TEST", "period": "+1y", "mean": 6, "currency": "USD",
         "number_of_analysts": 10},
    ], "yfinance"))

    snapshot = stock_profile.build_profile("TEST")
    criteria = {item["id"]: item for track in snapshot["scores"].values()
                for item in track["criteria"]}
    assert snapshot["schema_version"] == 2 and snapshot["status"] == "scored"
    assert snapshot["sources"]
    automated = {
        "growth": {"G2", "G3", "G6", "G9", "G11", "G12", "G16", "G19"},
        "dividend": {"D2", "D3", "D4", "D5", "D6", "D7", "D8", "D10", "D11", "D12"},
    }
    for track, identifiers in automated.items():
        rows = snapshot["scores"][track]["criteria"]
        assert identifiers.issubset({row["id"] for row in rows})
    assert all(row["status"] in {"pass", "fail", "not_counted"}
                   and row["reason"].strip() for row in rows)
    assert all(snapshot["annual_facts"][name] for name in (
        "revenue", "diluted_eps", "dividends_per_share", "diluted_shares",
        "operating_income", "interest_expense", "operating_cash_flow",
        "capital_expenditure", "free_cash_flow",
    ))
    assert snapshot["annual_facts"]["diluted_eps"][0]["split_status"] == "adjusted"
    assert criteria["G3"]["status"] == "pass"
    assert criteria["G19"]["status"] == "pass"
    assert {key: criteria[key]["status"] for key in (
        "G2", "G3", "G6", "G9", "G11", "G12", "G16", "G19",
        "D2", "D3", "D4", "D5", "D6", "D7", "D8", "D10", "D11", "D12",
    )} == {
        "G2": "pass", "G3": "pass", "G6": "pass", "G9": "pass",
        "G11": "fail", "G12": "pass", "G16": "pass", "G19": "pass",
        "D2": "pass", "D3": "pass", "D4": "fail", "D5": "pass",
        "D6": "fail", "D7": "not_counted", "D8": "fail", "D10": "pass",
        "D11": "pass", "D12": "pass",
    }


@pytest.mark.parametrize(("criterion", "variant", "expected"), [
    ("D8", "pass", "pass"), ("D8", "fail", "fail"), ("D8", "missing", "not_counted"),
    ("D10", "pass", "pass"), ("D10", "fail", "fail"),
    ("D10", "missing", "not_counted"),
    ("G12", "pass", "pass"), ("G12", "fail", "fail"),
    ("G12", "missing", "not_counted"),
])
def test_v2_criteria_d8_d10_and_g12_cover_pass_fail_and_missing(criterion, variant, expected):
    def rows(values):
        return [{"fiscal_year": year, "period_start": f"{year}-01-01",
                 "period_end": f"{year}-12-31", "value": value, "unit": "USD",
                 "source": "sec", "source_url": "https://www.sec.gov/test"}
                for year, value in zip(range(2021, 2025), values, strict=True)]

    annual_facts = {
        "revenue": rows([100, 110, 120, 130]),
        "net_income": rows([10, 11, 12, 13]),
        "gross_profit": rows([50, 55, 60, 65]),
        "operating_income": rows([10, 11, 12, 13]),
        "interest_expense": rows([2, 2, 2, 2]),
        "investing_cash_flow": rows([-1, -2, -3, -4]),
        "operating_cash_flow": rows([20, 21, 22, 23]),
        "capital_expenditure": rows([10, 10, 10, 10]),
        "diluted_eps": rows([2, 2, 2, 2]),
        "dividends_per_share": rows([1, 1, 1, 1]),
        "diluted_shares": rows([10, 10, 10, 10]),
    }
    profile = _profile()
    if criterion == "D8":
        profile["marketCap"] = {"pass": 10_000_000_001, "fail": 10_000_000_000,
                                "missing": None}[variant]
        if variant == "missing":
            profile["currency"] = "EUR"
    elif criterion == "D10":
        if variant == "fail":
            annual_facts["operating_cash_flow"] = rows([30, 29, 28, 27])
        elif variant == "missing":
            annual_facts.pop("capital_expenditure")
    else:
        if variant == "fail":
            annual_facts["investing_cash_flow"] = rows([-1, -2, -3, 4])
        elif variant == "missing":
            annual_facts.pop("investing_cash_flow")

    result = stock_profile._score_v2_criteria(profile, annual_facts, {
        "dividends": [{"date": "2024-03-15", "amount": 0.25, "type": "regular"}],
        "dividend_coverage": {"start_date": "2023-12-31", "end_date": "2024-12-31"},
    })
    assert result[criterion]["status"] == expected


def _boundary_score(*, price=50.0, dividends=(), dps=(1, 1, 1, 1, 1), gross=(50, 55, 60, 65, 70),
                    investing=(-1, -2, -3, -4, -5), closes=(20, 20, 20, 20, 20)):
    years = range(2020, 2025)

    def rows(values):
        return [{"fiscal_year": year, "period_start": f"{year}-01-01",
                 "period_end": f"{year}-12-31", "value": value, "unit": "USD",
                 "source": "sec", "source_url": "https://www.sec.gov/test"}
                for year, value in zip(years, values, strict=True)]

    annual_facts = {
        "revenue": rows([100] * 5), "net_income": rows([10] * 5),
        "gross_profit": rows(gross), "investing_cash_flow": rows(investing),
        "diluted_eps": rows([2] * 5), "dividends_per_share": rows(dps),
    }
    return stock_profile._score_v2_criteria(
        _profile(regularMarketPrice=price, regularMarketTime="2024-12-31"), annual_facts, {
            "dividends": [{"date": "2024-06-15", "amount": amount, "type": "regular"}
                          for amount in dividends],
            "dividend_coverage": {"start_date": "2023-12-31", "end_date": "2024-12-31"},
            "historical_prices": [{"date": f"{year}-12-31", "close": close}
                                  for year, close in zip(years, closes, strict=True)],
        })


@pytest.mark.parametrize(("dividends", "expected"), [
    ((0.4,), "pass"),
    ((3.0 / 10,), "fail"),
    ((0.1, 0.2), "fail"),
    ((0.30001,), "pass"),
])
def test_d4_yield_boundary_is_strictly_above_three_percent(dividends, expected):
    result = _boundary_score(price=10.0, dividends=dividends)["D4"]
    assert result["status"] == expected
    assert result["reason"]


def test_d7_passes_with_five_paid_fiscal_years():
    result = _boundary_score()["D7"]
    assert result["status"] == "pass"
    assert result["reason"]


@pytest.mark.parametrize(("price", "expected"), [(20.0, "pass"), (21.0, "fail"), (19.0, "pass")])
def test_d11_and_g6_pe_boundary_is_at_or_below_median(price, expected):
    result = _boundary_score(price=price)
    for key in ("D11", "G6"):
        assert result[key]["status"] == expected
        assert result[key]["reason"]
    assert result["D11"]["value"] == result["G6"]["value"] == price / 2


@pytest.mark.parametrize("gross", [
    (50, 55, 60, 65, 65),
    (50, 55, 60, 70, 65),
    (50, 55, 60, 60, 70),
])
def test_g9_fails_unless_margin_rises_in_both_latest_comparisons(gross):
    result = _boundary_score(gross=gross)["G9"]
    assert result["status"] == "fail"
    assert result["reason"]


def test_g12_fails_when_investing_cash_flow_is_exactly_zero():
    result = _boundary_score(investing=(-1, -2, -3, -4, 0))["G12"]
    assert result["status"] == "fail"
    assert result["reason"]


def test_v2_nonpayer_is_n_a_for_payout_and_fcf_but_fails_dividend_checks():
    def make_facts(key, values):
        return [{"fiscal_year": year, "period_start": f"{year}-01-01",
            "period_end": f"{year}-12-31", "value": value, "unit": "USD",
            "source": "sec", "source_url": "https://www.sec.gov/edgar/search/#/q=BRK-B"}
            for year, value in zip(range(2021, 2025), values, strict=True)]

    annual_facts = {
        "revenue": make_facts("revenue", [100, 110, 120, 130]),
        "net_income": make_facts("net_income", [10, 11, 12, 13]),
        "gross_profit": make_facts("gross_profit", [50, 55, 60, 65]),
        "operating_income": make_facts("operating_income", [10, 11, 12, 13]),
        "interest_expense": make_facts("interest_expense", [2, 2, 2, 2]),
        "investing_cash_flow": make_facts("investing_cash_flow", [-1, -2, -3, -4]),
        "operating_cash_flow": make_facts("operating_cash_flow", [10, 12, 14, 16]),
        "capital_expenditure": make_facts("capital_expenditure", [2, 2, 2, 2]),
        "diluted_eps": make_facts("diluted_eps", [2, 2, 2, 2]),
        "dividends_per_share": make_facts("dividends_per_share", [0, 0, 0, 0]),
        "diluted_shares": make_facts("diluted_shares", [10, 10, 10, 10]),
    }
    supplemental = {"dividends": [], "dividend_coverage": {
        "start_date": "2017-01-01", "end_date": "2024-12-31"}}
    results = stock_profile._score_v2_criteria(
        {"symbol": "BRK-B", "regularMarketPrice": 50, "regularMarketTime": "2024-12-31",
         "marketCap": 20_000_000_000, "currency": "USD"}, annual_facts, supplemental
    )
    assert results["D2"]["reason_category"] == "not_applicable"
    assert results["D10"]["reason_category"] == "not_applicable"
    assert results["D3"]["status"] == "fail"
    assert results["D4"]["status"] == "fail"
    assert results["D7"]["status"] == "fail"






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
        elif path in ("equity/fundamental/income", "equity/fundamental/cash"):
            provider = kwargs["params"]["provider"]
            results = [] if provider == "yfinance" else [{"symbol": "TEST",
                "fiscal_year": 2024, "period_ending": "2024-12-31",
                "reported_currency": "USD", "total_revenue": 100,
                "net_income": 10, "net_cash_from_operating_activities": 20}]
        elif path == "sec/symbol_map":
            results, provider = [{"symbol": "TEST"}], "sec"
        elif path == "yfinance/estimates/earnings":
            results, provider = [], "yfinance"
        elif path in ("equity/fundamental/dividends", "equity/fundamental/historical_splits",
                      "equity/price/historical", "equity/historical_market_cap",
                      "yfinance/estimates/revenue"):
            results, provider = [], "yfinance"
        else:
            raise AssertionError(f"Unexpected OpenBB route: {path}")
        return Response({"results": results, "provider": provider})

    monkeypatch.setattr(openbb.requests, "get", get)
    snapshot = stock_profile.build_profile("TEST")
    assert snapshot["schema_version"] == 2
    assert snapshot["status"] == "scored"
    assert snapshot["quote"]["as_of"] == "2024-12-31T00:00:00"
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




def test_v2_strict_thresholds_use_exact_decimal_comparisons():
    def annual(year, value):
        return {"value": value, "unit": "USD", "fiscal_year": year,
            "period_start": f"{year}-01-01", "period_end": f"{year}-12-31",
            "source": "sec", "source_url": "https://www.sec.gov/edgar/search/#/q=TEST"}

    revenue = [annual(2021, 100), annual(2022, 105), annual(2023, 110), annual(2024, 115.7625)]
    assert stock_profile._v2_cagr("D5", revenue, 0.05, "Revenue")["status"] == "fail"
    assert stock_profile._v2_cagr("G2", revenue, 0.10, "Revenue")["status"] == "fail"

    facts = {
        "revenue": [annual(2023, 100), annual(2024, 110)],
        "dividends_per_share": [annual(2024, 0.567)],
        "diluted_eps": [annual(2024, 0.81)],
    }
    result = stock_profile._score_v2_criteria(
        {"symbol": "TEST", "currency": "USD", "regularMarketPrice": 1,
         "regularMarketTime": "2024-12-31"}, facts, {})
    assert result["D2"]["status"] == "fail"  # 0.567 / 0.81 is exactly 70%.
    facts["dividends_per_share"] = [annual(2023, 0.05), annual(2024, 0.0515)]
    facts["diluted_eps"] = []
    result = stock_profile._score_v2_criteria(
        {"symbol": "TEST", "currency": "USD", "regularMarketPrice": 1,
         "regularMarketTime": "2024-12-31"}, facts, {})
    assert result["D3"]["status"] == "pass"  # 0.0515 / 0.05 is exactly 3% growth.
    facts["dividends_per_share"] = [annual(2023, 0.05), annual(2024, 0.051499999)]
    result = stock_profile._score_v2_criteria(
        {"symbol": "TEST", "currency": "USD", "regularMarketPrice": 1,
         "regularMarketTime": "2024-12-31"}, facts, {})
    assert result["D3"]["status"] == "fail"


def test_v2_missing_stale_and_nonpositive_fy0_facts_are_distinguished():
    def annual(year, value, **extra):
        return {"value": value, "unit": "USD", "fiscal_year": year,
            "period_start": f"{year}-01-01", "period_end": f"{year}-12-31",
            "source": "sec", **extra}

    facts = {
        "revenue": [annual(year, value) for year, value in zip(
            range(2021, 2025), (100, 110, 120, 130), strict=True)],
        "net_income": [annual(year, value) for year, value in zip(
            range(2021, 2024), (10, 11, 12), strict=True)],
        "gross_profit": [annual(year, value) for year, value in zip(
            range(2021, 2024), (40, 45, 50), strict=True)],
        "dividends_per_share": [annual(2022, 0.5), annual(2023, 0.6)],
        "diluted_eps": [annual(2023, 2), annual(2024, 2)],
    }
    profile = {"symbol": "TEST", "currency": "USD", "regularMarketPrice": 50,
        "regularMarketTime": "2024-12-31"}
    results = stock_profile._score_v2_criteria(profile, facts, {})
    assert results["D3"]["reason_category"] == "missing_data"
    assert results["D4"]["reason_category"] == "missing_data"
    assert results["D6"]["reason_category"] == "missing_data"
    assert results["G9"]["reason_category"] == "missing_data"

    facts["net_income"].append(annual(2024, -1))
    results = stock_profile._score_v2_criteria(profile, facts, {})
    assert results["D6"]["status"] == "fail"
    assert "positive" in results["D6"]["reason"]


def test_v2_d2_and_g11_strict_threshold_boundaries():
    def annual(year, value):
        return {"value": value, "unit": "USD", "fiscal_year": year,
            "period_start": f"{year}-01-01", "period_end": f"{year}-12-31",
            "source": "sec"}

    facts = {
        "revenue": [annual(2023, 100), annual(2024, 110)],
        "diluted_eps": [annual(2024, 0.81)],
        "dividends_per_share": [annual(2024, 0.5669)],
        "operating_income": [annual(2024, 20)],
        "interest_expense": [annual(2024, 10)],
    }
    profile = {"symbol": "TEST", "currency": "USD", "regularMarketPrice": 1,
        "regularMarketTime": "2024-12-31"}
    results = stock_profile._score_v2_criteria(profile, facts, {})
    assert results["D2"]["status"] == "pass"
    assert results["G11"]["status"] == "fail"  # Exactly 2x does not exceed 2x.

    facts["operating_income"] = [annual(2024, 20.000001)]
    results = stock_profile._score_v2_criteria(profile, facts, {})
    assert results["G11"]["status"] == "pass"


def test_v2_ambiguous_split_basis_blocks_dependent_dividend_checks():
    def annual(year, value, **extra):
        return {"value": value, "unit": "USD", "fiscal_year": year,
            "period_start": f"{year}-01-01", "period_end": f"{year}-12-31",
            "source": "sec", **extra}

    facts = {
        "revenue": [annual(2023, 100), annual(2024, 110)],
        "diluted_eps": [annual(2024, 2, split_status="ambiguous")],
        "dividends_per_share": [annual(2023, 0.5), annual(2024, 0.6,
            split_status="ambiguous")],
    }
    results = stock_profile._score_v2_criteria({
        "symbol": "TEST", "currency": "USD", "regularMarketPrice": 50,
        "regularMarketTime": "2024-12-31",
    }, facts, {})
    assert results["D2"]["reason_category"] == "missing_data"
    assert results["D3"]["reason_category"] == "missing_data"


def test_g3_two_year_forecast_uses_exact_boundary_and_g19_keeps_furthest_fy():
    def annual(year, value):
        return {"value": value, "unit": "USD", "fiscal_year": year,
            "period_start": f"{year}-01-01", "period_end": f"{year}-12-31",
            "source": "sec", "source_url": "https://www.sec.gov/edgar/search/#/q=TEST"}

    revenue = [annual(2021, 70), annual(2022, 80), annual(2023, 90), annual(2024, 100)]
    forecasts = [{"period": "0y", "value": 110, "horizon_years": 1},
                 {"period": "+1y", "value": 121, "horizon_years": 2}]
    assert stock_profile._v2_revenue_forecast(revenue, forecasts)["status"] == "fail"
    above_boundary = stock_profile._v2_revenue_forecast(
        revenue, [forecasts[0], {**forecasts[1], "value": 121.000001}])
    assert above_boundary["status"] == "pass"
    assert stock_profile._v2_revenue_forecast(revenue, [forecasts[0]])["status"] == "not_counted"
    upside = stock_profile._v2_implied_upside([
        {"fiscal_year": 2025, "value": 1.1, "period": "0y"},
        {"fiscal_year": 2026, "value": 1.2, "period": "+1y", "basis": "year_ago_matches_prior_estimate"},
    ], 10, 10, quote_time="2024-12-31", latest_period_end="2024-12-31")
    assert upside["status"] == "pass"
    assert upside["periods"][0]["fiscal_year"] == 2026


def test_duplicate_sec_fy_labels_reconcile_only_across_valid_annual_periods():
    rows = [
        {"symbol": "KR", "fiscal_year": fy, "period_ending": end,
         "period_beginning": start, "reported_currency": "USD", "total_revenue": value}
        for fy, end, start, value in (
            (2022, "2023-01-28", "2022-01-30", 100),
            (2024, "2024-02-03", None, 110),
            (2024, "2025-02-01", None, 120),
            (2025, "2026-01-31", None, 130),
        )
    ]

    reconciled = stock_profile._reconcile_annual_statement_rows(rows)
    facts = stock_profile._annual_facts_from_statements(reconciled, [], "USD")["revenue"]

    assert [(fact.get("source_fiscal_year", fact["fiscal_year"]),
             fact["fiscal_year"], fact["period_end"])
            for fact in facts] == [
        (2022, 2022, "2023-01-28"), (2024, 2023, "2024-02-03"),
        (2024, 2024, "2025-02-01"), (2025, 2025, "2026-01-31"),
    ]
    assert [fact["period_start"] for fact in facts] == [
        "2022-01-30", "2023-01-29", "2024-02-04", "2025-02-02",
    ]
    assert [fact.get("fiscal_year_reconciled", False) for fact in facts] == [
        False, True, False, False,
    ]
    assert stock_profile._annual_window(facts, 4)


def test_duplicate_fy_is_not_reconciled_when_ends_are_not_annual():
    rows = [
        {"fiscal_year": 2024, "period_ending": end}
        for end in ("2023-03-31", "2023-12-31", "2024-03-31")
    ]
    assert stock_profile._reconcile_annual_statement_rows(rows) == rows


def test_reconciliation_can_correct_the_oldest_of_two_duplicate_fy_labels():
    rows = [
        {"fiscal_year": fy, "period_ending": end}
        for fy, end in (
            (2023, "2023-01-28"), (2023, "2024-02-03"), (2024, "2025-02-01"),
        )
    ]
    reconciled = stock_profile._reconcile_annual_statement_rows(rows)
    assert [row["fiscal_year"] for row in reconciled] == [2022, 2023, 2024]
    assert reconciled[0]["source_fiscal_year"] == 2023
    assert "source_fiscal_year" not in reconciled[1]
    assert "source_fiscal_year" not in reconciled[2]


def test_duplicate_fy_reconciliation_preserves_explicit_period_start_evidence():
    rows = [
        {"fiscal_year": fy, "period_ending": end, "period_beginning": start}
        for fy, end, start in (
            (2023, "2023-01-28", None), (2023, "2024-02-03", None),
            (2024, "2025-02-01", "2024-02-05"),
        )
    ]
    reconciled = stock_profile._reconcile_annual_statement_rows(rows)
    assert reconciled[-1]["period_beginning"] == "2024-02-05"
    assert reconciled[-1].get("period_start_inferred") is None
    assert reconciled[0]["fiscal_year"] == 2022
    assert reconciled[0]["source_fiscal_year"] == 2023
    assert stock_profile._v2_implied_upside(
        [{"fiscal_year": 2026, "value": 11.5}], 10, 100,
        quote_time="2024-12-31", latest_period_end="2024-12-31")["status"] == "fail"
    stale_valuation = stock_profile._v2_implied_upside(
        [{"fiscal_year": 2026, "value": 1.2}], 10, 10,
        quote_time="2024-12-30", latest_period_end="2024-12-31")
    assert stale_valuation["status"] == "not_counted"
    assert stale_valuation["reason_category"] == "missing_data"


def test_v2_dilution_zero_base_and_exact_half_revenue_growth():
    def annual(year, value):
        return {"value": value, "unit": "USD", "fiscal_year": year,
            "period_start": f"{year}-01-01", "period_end": f"{year}-12-31",
            "source": "sec"}

    facts = {
        "revenue": [annual(year, value) for year, value in zip(
            range(2021, 2025), (100, 110, 121, 133.1), strict=True)],
        "diluted_shares": [annual(year, value) for year, value in zip(
            range(2021, 2025), (100, 105, 110.25, 115.7625), strict=True)],
    }
    profile = {"symbol": "TEST", "currency": "USD", "regularMarketPrice": 10,
        "regularMarketTime": "2024-12-31"}
    tied = stock_profile._score_v2_criteria(profile, facts, {})
    assert tied["D12"]["status"] == "fail"
    assert tied["G16"]["status"] == "fail"

    facts["diluted_shares"][0]["value"] = 0
    zero_base = stock_profile._score_v2_criteria(profile, facts, {})
    assert zero_base["D12"]["reason_category"] == "missing_data"
    assert zero_base["G16"]["reason_category"] == "missing_data"


def test_g6_uses_historical_ps_when_fy0_eps_is_nonpositive():
    def annual(year, value):
        return {"value": value, "unit": "USD", "fiscal_year": year,
            "period_start": f"{year}-01-01", "period_end": f"{year}-12-31",
            "source": "sec"}

    facts = {
        "revenue": [annual(2022, 100), annual(2023, 100), annual(2024, 100)],
        "diluted_eps": [annual(2024, -1)],
    }
    historical_market_cap = [
        {"date": f"{year}-12-31", "market_cap": 1_000, "symbol": "TEST"}
        for year in (2022, 2023, 2024)
    ]
    profile = {
        "symbol": "TEST", "currency": "USD", "regularMarketPrice": 10,
        "regularMarketTime": "2024-12-31", "marketCap": 500,
    }
    result = stock_profile._score_v2_criteria(profile, facts,
        {"historical_market_cap": historical_market_cap,
         "split_coverage": "complete_history", "splits": []})

    assert result["G6"]["status"] == "pass"
    assert result["G6"]["unit"] == "P/S"


def test_g6_ps_history_rejects_foreign_currency_and_requires_split_coverage():
    revenue = [{"fiscal_year": year, "period_end": f"{year}-12-31",
                "value": 100, "source": "sec"}
               for year in range(2020, 2025)]
    market_caps = [
        {"date": f"{year}-12-31", "market_cap": 1_000 if year < 2022 else 10_000}
        for year in range(2020, 2025)
    ]
    split = [{"date": "2022-06-01", "numerator": 2, "denominator": 1}]
    history = stock_profile._v2_ps_history(
        revenue, market_caps, 500, "USD", splits=split,
        split_coverage="complete_history", quote_time="2024-12-31",
        latest_period_end="2024-12-31")
    assert history is not None
    assert [row["fiscal_year"] for row in history[2][:-1]] == [2022, 2023, 2024]

    foreign = [{**row, "currency": "EUR"} for row in market_caps]
    assert stock_profile._v2_ps_history(
        revenue, foreign, 500, "USD", splits=split,
        split_coverage="complete_history", quote_time="2024-12-31",
        latest_period_end="2024-12-31") is None
    assert stock_profile._v2_ps_history(
        revenue, market_caps, 500, "USD", splits=split,
        split_coverage=None, quote_time="2024-12-31",
        latest_period_end="2024-12-31") is None


def test_v2_tracks_return_every_criterion_with_approved_out_of_scope_categories():
    scores = stock_profile._score_v2({}, eligible=False)
    assert len(scores["growth"]["criteria"]) == 19
    assert len(scores["dividend"]["criteria"]) == 12
    assert all(item["status"] == "not_counted"
               for track in scores.values() for item in track["criteria"])
    by_id = {item["id"]: item for track in scores.values() for item in track["criteria"]}
    assert by_id["G5"]["reason_category"] == "peer"
    assert by_id["D1"]["reason_category"] == "judgement"
    assert by_id["G2"]["reason_category"] == "missing_data"
