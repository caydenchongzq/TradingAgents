"""Free, filing-backed first-pass stock profile and checklist scores."""

from __future__ import annotations

import argparse
import calendar
import json
import re
import sys
from datetime import UTC, date, datetime, time, timedelta
from decimal import Decimal
from pathlib import Path
from zoneinfo import ZoneInfo

from tradingagents.dataflows.files import replace_file
from tradingagents.dataflows.vendors import openbb

_GROWTH = {
    "G1": "Business understanding", "G2": "Historical revenue growth",
    "G3": "Forecast revenue growth", "G4": "Addressable market growth",
    "G5": "Valuation versus peers", "G6": "Valuation versus history",
    "G7": "Revenue growth versus peers", "G8": "Gross margin versus peers",
    "G9": "Gross margin trend", "G10": "Net margin versus peers",
    "G11": "Interest coverage", "G12": "Investing cash flow",
    "G13": "Network effects or switching costs", "G14": "Brand advantage",
    "G15": "Barriers and competitive threats", "G16": "Issuance and dilution",
    "G17": "Repurchase plan", "G18": "Ten-year product use",
    "G19": "Implied valuation upside",
}
_DIVIDEND = {
    "D1": "Business understanding", "D2": "Payout ratio", "D3": "Dividend growth",
    "D4": "Dividend yield", "D5": "Historical revenue growth",
    "D6": "Historical net-income growth", "D7": "Dividend history",
    "D8": "Market capitalization", "D9": "Brand recognition",
    "D10": "Free cash flow trend", "D11": "P/E versus history",
    "D12": "Issuance and dilution",
}
_RULES = {
    "D1": "Evidence supports an explanation of the business and how operations generate cash.",
    "D2": "Regular dividends per share divided by matching diluted EPS is below 70%.",
    "D3": "Regular annual dividends per share grew by at least 3%.",
    "D4": "Trailing 12-month regular dividends per share divided by current price is above 3%.",
    "D5": "Three-year revenue CAGR is above 5%.",
    "D6": "Three-year net-income CAGR is above 5%, with positive endpoints.",
    "D7": "Regular dividends were paid in at least five consecutive fiscal years.",
    "D8": "Verified USD issuer market capitalization is above USD 10 billion.",
    "D9": "Evidence supports broad customer recognition of the brand.",
    "D10": "All three annual free-cash-flow changes are flat or rising.",
    "D11": "Current P/E is at or below the comparable historical median.",
    "D12": "No share issuance, or annualized net share growth is below half of revenue CAGR.",
    "G1": "Evidence supports an explanation of the business and likely growth drivers.",
    "G2": "Three-year revenue CAGR is above 10%.",
    "G3": "Revenue CAGR from the latest actual fiscal year to year-three forecast is above 10%.",
    "G4": "Comparable addressable-market growth is above 8% CAGR.",
    "G5": "Current P/E or P/S is below the comparable peer median.",
    "G6": "Current P/E or P/S is below the comparable historical median.",
    "G7": "Three-year revenue CAGR is above the comparable peer median.",
    "G8": "Annual gross margin is above the comparable peer median.",
    "G9": "Both consecutive annual gross-margin comparisons rise.",
    "G10": "Annual net margin is above the comparable peer median.",
    "G11": "EBIT divided by positive gross interest expense is above 2x.",
    "G12": "Latest annual net investing cash flow is negative.",
    "G13": "Evidence supports network effects or customer switching costs.",
    "G14": "Evidence supports a brand advantage that matters to customers and the business.",
    "G15": "Evidence supports a barrier to entry and no rapidly gaining competitive threat.",
    "G16": "No share issuance, or annualized net share growth is below half of revenue CAGR.",
    "G17": "A dated company disclosure confirms an announced share repurchase program.",
    "G18": "Evidence supports continued product use over the next ten years.",
    "G19": "Model-implied valuation upside is above 15%.",
}
_ANNUAL_FACT_KEYS = (
    "revenue", "net_income", "gross_profit", "operating_cash_flow",
    "investing_cash_flow", "capital_expenditure",
)
_US_EXCHANGES = {"NMS", "NGM", "NCM", "NYQ", "ASE", "PCX", "BATS"}
_SEC_EXCHANGE_NAMES = {
    "NMS": ("nasdaq",), "NGM": ("nasdaq",), "NCM": ("nasdaq",),
    "NYQ": ("nyse",), "ASE": ("nyse american",), "PCX": ("nyse arca",),
    "BATS": ("cboe",),
}
_US_JURISDICTIONS = {
    "AL", "AK", "AZ", "AR", "CA", "CO", "CT", "DE", "DC", "FL", "GA", "HI", "ID",
    "IL", "IN", "IA", "KS", "KY", "LA", "ME", "MD", "MA", "MI", "MN", "MS", "MO",
    "MT", "NE", "NV", "NH", "NJ", "NM", "NY", "NC", "ND", "OH", "OK", "OR", "PA",
    "RI", "SC", "SD", "TN", "TX", "UT", "VT", "VA", "WA", "WV", "WI", "WY", "PR",
    "GU", "VI", "AS", "MP", "US", "USA",
}
_US_EQUITY_MARKET_TZ = ZoneInfo("America/New_York")


def _latest_years(facts: list[dict], count: int) -> list[dict] | None:
    by_period = {}
    for fact in facts:
        if fact.get("unit") != "USD":
            continue
        period_end = fact.get("period_end")
        if not period_end:
            continue
        current = by_period.get(period_end)
        if current is None or fact["filed"] > current["filed"]:
            by_period[period_end] = fact
    periods = sorted(by_period)
    if len(periods) < count:
        return None
    observations = [by_period[period] for period in periods[-count:]]
    return observations if _comparable_annual_periods(observations) else None


def _latest_period_end(facts: dict[str, list[dict]]) -> str | None:
    periods = [fact["period_end"] for rows in facts.values() for fact in rows
               if fact.get("unit") == "USD" and fact.get("period_end")]
    return max(periods, default=None)


def _comparable_annual_periods(facts: list[dict]) -> bool:
    if any(not fact.get("period_start") for fact in facts):
        return False
    ordered = sorted(facts, key=lambda fact: fact["period_end"])
    starts = [datetime.fromisoformat(fact["period_start"]).date() for fact in ordered]
    ends = [datetime.fromisoformat(fact["period_end"]).date() for fact in ordered]
    if any(start > end for start, end in zip(starts, ends, strict=True)):
        return False
    if any(next_start != previous_end + timedelta(days=1)
           for previous_end, next_start in zip(ends[:-1], starts[1:], strict=True)):
        return False
    durations = [(end - start).days for start, end in zip(starts, ends, strict=True)]
    return all(300 <= days <= 400 for days in durations) and max(durations) - min(durations) <= 15


def _criterion(identifier: str, status: str, value=None, unit=None, periods=None,
               source=None, source_url=None, reason=None, as_of=None) -> dict:
    return {
        "id": identifier,
        "status": status,
        "value": value,
        "unit": unit,
        "periods": periods or [],
        "source": source,
        "source_url": source_url,
        "reason": reason,
        "as_of": as_of or max(
            (period.get("period_end") or period.get("filed") for period in (periods or [])),
            default=None,
        ),
    }


def _periods(facts: list[dict]) -> list[dict]:
    return [{
        "period_start": fact.get("period_start"),
        "period_end": fact["period_end"],
        "filed": fact["filed"],
        "accession": fact.get("accession"),
        "source_url": fact.get("source_url"),
        "inputs": fact.get("inputs", []),
    } for fact in facts]


def _cagr_value(start: int | float, end: int | float) -> float:
    return (end / start) ** (1 / 3) - 1


def _cagr_exceeds(start: int | float, end: int | float, threshold: str) -> bool:
    """Apply a strict CAGR threshold without floating-point boundary drift."""
    return Decimal(str(end)) > Decimal(str(start)) * (Decimal("1") + Decimal(threshold)) ** 3


def _verified_identity(ticker: str, profile: dict, cik: str | None, sec_identity: dict) -> bool:
    quote_type = profile.get("quoteType")
    currency = profile.get("currency")
    security_title = sec_identity.get("security_title") or ""
    common_security = _is_common_equity_security_title(security_title)
    listed_exchanges = [value.lower() for value in sec_identity.get("listed_exchanges", [])]
    sec_exchange_match = _sec_exchange_matches(profile.get("exchange"), listed_exchanges)
    return (
        profile.get("symbol", "").upper() == ticker.upper()
        and quote_type == "EQUITY"
        and profile.get("country") == "United States"
        and currency == "USD"
        and profile.get("exchange") in _US_EXCHANGES
        and bool(cik)
        and sec_identity.get("domestic") is True
        and sec_identity.get("ticker_verified") is True
        and sec_identity.get("ticker_count") == 1
        and ticker.upper() in [item.upper() for item in sec_identity.get("listed_tickers", [])]
        and sec_exchange_match
        and common_security
    )


def _sec_exchange_matches(yahoo_exchange: str | None, sec_exchanges: list[str]) -> bool:
    expected_names = _SEC_EXCHANGE_NAMES.get(yahoo_exchange, ())
    for expected in expected_names:
        for exchange in sec_exchanges:
            if expected == "nyse":
                if exchange.strip().lower() in ("nyse", "new york stock exchange"):
                    return True
            elif expected in exchange.strip().lower():
                return True
    return False


def _is_common_equity_security_title(title: str) -> bool:
    normalized = " ".join(title.split()).lower()
    return (
        ("common stock" in normalized or "capital stock" in normalized)
        and not re.search(
            r"\b(preferred|depositary|adr|warrants?|units?|rights?|subscription|convertible|debenture|notes?)\b",
            normalized,
        )
    )


_MARKET_CAP_PRODUCT_TOLERANCE = 0.01
_MARKET_CAP_SHARE_TOLERANCE = 0.05
_MARKET_CAP_SEC_MAX_AGE_DAYS = 460


def _verified_market_cap(profile: dict, sec_identity: dict, quote_as_of: str | None) -> dict | None:
    """Accept Yahoo's market cap only when its price, shares and SEC shares agree."""
    shares = sec_identity.get("entity_common_shares") or {}
    price = profile.get("regularMarketPrice")
    market_cap = profile.get("marketCap")
    yahoo_shares = profile.get("sharesOutstanding")
    if not quote_as_of or not shares.get("as_of"):
        return None
    if not all(isinstance(value, (int, float)) and not isinstance(value, bool) and value > 0
               for value in (price, market_cap, yahoo_shares, shares.get("value"))):
        return None
    quote_date = datetime.fromisoformat(quote_as_of)
    shares_date = datetime.fromisoformat(shares["as_of"])
    if abs((quote_date.date() - shares_date.date()).days) > _MARKET_CAP_SEC_MAX_AGE_DAYS:
        return None
    calculated = Decimal(str(price)) * Decimal(str(yahoo_shares))
    cap = Decimal(str(market_cap))
    if abs(calculated - cap) > cap * Decimal(str(_MARKET_CAP_PRODUCT_TOLERANCE)):
        return None
    sec_shares = Decimal(str(shares["value"]))
    if abs(Decimal(str(yahoo_shares)) - sec_shares) > sec_shares * Decimal(str(_MARKET_CAP_SHARE_TOLERANCE)):
        return None
    return {
        "value": market_cap,
        "currency": "USD",
        "as_of": quote_as_of,
        "issuer_verified": True,
        "shares_outstanding": shares["value"],
        "shares_as_of": shares["as_of"],
        "shares_filed": shares.get("filed"),
        "shares_accession": shares.get("accession"),
        "share_basis": "weighted_average_basic",
        "yahoo_shares_outstanding": yahoo_shares,
        "calculated_value": float(calculated),
        "source_url": shares.get("source_url"),
        "comparison_tolerance_pct": _MARKET_CAP_PRODUCT_TOLERANCE * 100,
        "share_tolerance_pct": _MARKET_CAP_SHARE_TOLERANCE * 100,
    }


def _score(definitions: dict, results: dict[str, dict], target: int) -> dict:
    criteria = []
    for key, name in definitions.items():
        result = results.get(key, _criterion(key, "unresolved", reason="Evidence not assessed"))
        criteria.append({**result, "name": name, "rule": _RULES[key]})
    supported = sum(item["status"] == "supported" for item in criteria)
    refuted = sum(item["status"] == "refuted" for item in criteria)
    unresolved = len(criteria) - supported - refuted
    return {
        "supported": supported,
        "refuted": refuted,
        "unresolved": unresolved,
        "assessed": supported + refuted,
        "denominator": len(criteria),
        "score": round(10 * supported / len(criteria), 1),
        "target": target,
        "target_met": supported >= target,
        "criteria": criteria,
    }


def evaluate_profile(ticker: str, profile: dict, annual_facts: dict[str, list[dict]],
                     cik: str | None, refreshed_at: str | None = None,
                     sec_identity: dict | None = None,
                     scope_message: str | None = None,
                     providers: dict[str, str | None] | None = None,
                     supplemental_data: dict | None = None) -> dict:
    """Build a versioned snapshot from source data without making provider calls."""
    symbol = ticker.strip().upper()
    quote_type = profile.get("quoteType")
    currency = profile.get("currency")
    exchange = profile.get("exchange") or profile.get("fullExchangeName")
    identity = sec_identity or {}
    identity_ok = _verified_identity(symbol, profile, cik, identity)
    timestamp = datetime.now(UTC).isoformat() if refreshed_at is None else refreshed_at
    quote_time = profile.get("regularMarketTime")
    if isinstance(quote_time, (int, float)):
        quote_as_of = datetime.fromtimestamp(quote_time, UTC).isoformat()
    elif isinstance(quote_time, str):
        if re.fullmatch(r"\d{4}-\d{2}-\d{2}", quote_time):
            quote_as_of = quote_time
        else:
            try:
                quote_as_of = datetime.fromisoformat(
                    quote_time.replace("Z", "+00:00")
                ).isoformat()
            except ValueError:
                quote_as_of = None
    else:
        quote_as_of = None
    market_cap_data = (_verified_market_cap(profile, identity, quote_as_of)
                       if identity_ok else None)

    growth_results = {}
    dividend_results = {}
    latest_period_end = _latest_period_end(annual_facts) if identity_ok else None
    report_date = identity.get("latest_annual_report_date")
    if identity_ok and report_date:
        latest_period_end = report_date
    revenue = _latest_years(annual_facts.get("revenue", []), 4) if identity_ok else None
    income = _latest_years(annual_facts.get("net_income", []), 4) if identity_ok else None
    gross = _latest_years(annual_facts.get("gross_profit", []), 3) if identity_ok else None
    if revenue and (revenue[-1]["period_end"] != latest_period_end
                    or not _comparable_annual_periods(revenue)):
        revenue = None
    if income and (income[-1]["period_end"] != latest_period_end
                   or not _comparable_annual_periods(income)):
        income = None
    if gross and (gross[-1]["period_end"] != latest_period_end
                  or not _comparable_annual_periods(gross)):
        gross = None
    revenue_cagr = None
    if revenue and revenue[0]["value"] > 0 and revenue[-1]["value"] > 0:
        revenue_cagr = _cagr_value(revenue[0]["value"], revenue[-1]["value"])
        common = {"value": revenue_cagr * 100, "unit": "% CAGR",
                  "periods": _periods(revenue), "source": "OpenBB SEC EDGAR",
                  "source_url": revenue[-1].get("source_url")}
        growth_results["G2"] = _criterion("G2", "supported" if _cagr_exceeds(
            revenue[0]["value"], revenue[-1]["value"], "0.10") else "refuted",
                                          reason="Three-year revenue CAGR compared with >10% rule",
                                          **common)
        dividend_results["D5"] = _criterion("D5", "supported" if _cagr_exceeds(
            revenue[0]["value"], revenue[-1]["value"], "0.05") else "refuted",
                                             reason="Three-year revenue CAGR compared with >5% rule",
                                             **common)
    else:
        for key in ("G2",):
            growth_results[key] = _criterion(key, "unresolved", reason="Four consecutive positive annual revenue facts are required")
        dividend_results["D5"] = _criterion("D5", "unresolved", reason="Four consecutive positive annual revenue facts are required")

    if income and income[0]["value"] > 0 and income[-1]["value"] > 0:
        net_cagr = _cagr_value(income[0]["value"], income[-1]["value"])
        dividend_results["D6"] = _criterion(
            "D6", "supported" if _cagr_exceeds(income[0]["value"], income[-1]["value"], "0.05")
            else "refuted", net_cagr * 100, "% CAGR", _periods(income), "OpenBB SEC EDGAR",
            income[-1].get("source_url"), "Three-year net-income CAGR compared with >5% rule",
        )
    else:
        dividend_results["D6"] = _criterion("D6", "unresolved", reason="Four consecutive positive annual net-income facts are required")

    if gross:
        revenues_for_margin = _facts_by_period(annual_facts.get("revenue", []))
        margins = []
        for fact in gross:
            matching = revenues_for_margin.get(fact["period_end"])
            if (matching and matching["unit"] == fact["unit"]
                    and matching.get("period_start") == fact.get("period_start")
                    and matching["value"] > 0):
                margins.append((fact, fact["value"] / matching["value"], matching))
        if len(margins) == 3 and _comparable_annual_periods([fact for fact, _, _ in margins]):
            values = [margin for _, margin, _ in margins]
            if values[0] < values[1] < values[2]:
                status, reason = "supported", "Both consecutive annual gross-margin comparisons rose"
            else:
                status, reason = "refuted", "Both consecutive annual gross-margin comparisons must rise"
            margin_periods = []
            for gross_fact, _, revenue_fact in margins:
                period = _periods([gross_fact])[0]
                period["inputs"] = [
                    _fact_evidence(gross_fact, "Gross profit"),
                    _fact_evidence(revenue_fact, "Revenue"),
                ]
                margin_periods.append(period)
            growth_results["G9"] = _criterion("G9", status, [value * 100 for value in values],
                                              "%", margin_periods,
                                              "OpenBB SEC EDGAR", margins[-1][0].get("source_url"), reason)
        else:
            growth_results["G9"] = _criterion("G9", "unresolved", reason="Three consecutive comparable annual gross margins are required")
    else:
        growth_results["G9"] = _criterion("G9", "unresolved", reason="Comparable annual gross profit and revenue are required")

    free_cash_flow = _free_cash_flow(annual_facts) if identity_ok else []
    fcf_years = _latest_years(free_cash_flow, 4)
    if fcf_years and (fcf_years[-1]["period_end"] != latest_period_end
                      or not _comparable_annual_periods(fcf_years)):
        fcf_years = None
    if fcf_years:
        changes = [fcf_years[index + 1]["value"] - fcf_years[index]["value"] for index in range(3)]
        if all(change >= 0 for change in changes):
            status, reason = "supported", "All three annual free-cash-flow changes were flat or rising"
        elif all(change < 0 for change in changes):
            status, reason = "refuted", "All three annual free-cash-flow changes declined"
        else:
            status, reason = "unresolved", "Annual free-cash-flow changes are mixed"
        dividend_results["D10"] = _criterion(
            "D10", status, [fact["value"] for fact in fcf_years], "USD",
            _periods(fcf_years), "OpenBB SEC EDGAR", fcf_years[-1].get("source_url"), reason,
        )
    else:
        dividend_results["D10"] = _criterion("D10", "unresolved", reason="Four consecutive annual operating-cash-flow and capex facts are required")

    if market_cap_data:
        dividend_results["D8"] = _criterion(
            "D8", "supported" if market_cap_data["value"] > 10_000_000_000 else "refuted",
            market_cap_data["value"], "USD", [
                {"period_start": None, "period_end": quote_as_of, "filed": None,
                 "accession": None, "source_url": None},
                {"period_start": None, "period_end": market_cap_data["shares_as_of"],
                 "filed": market_cap_data["shares_filed"],
                 "accession": market_cap_data["shares_accession"],
                 "source_url": market_cap_data["source_url"]},
            ], "OpenBB yfinance + OpenBB SEC EDGAR", market_cap_data["source_url"],
            "Issuer market capitalization compared with >USD 10 billion rule",
        )
    else:
        dividend_results["D8"] = _criterion(
            "D8", "unresolved",
            reason="Positive USD issuer market capitalization cannot be verified for this security class",
        )

    investing = _latest_years(annual_facts.get("investing_cash_flow", []), 1) if identity_ok else None
    if investing and (investing[-1]["period_end"] != latest_period_end
                      or not _comparable_annual_periods(investing)):
        investing = None
    if investing:
        amount = investing[-1]
        growth_results["G12"] = _criterion(
            "G12", "supported" if amount["value"] < 0 else "refuted", amount["value"],
            amount["unit"], _periods([amount]), "OpenBB SEC EDGAR", amount.get("source_url"),
            "Net investing cash flow is scored on its reported sign",
        )
    else:
        growth_results["G12"] = _criterion("G12", "unresolved", reason="Latest annual net investing cash flow is unavailable")

    if identity_ok and supplemental_data:
        added_growth, added_dividend = _score_openbb_criteria(
            profile, annual_facts, supplemental_data, quote_as_of,
            timestamp, providers or {},
        )
        growth_results.update(added_growth)
        dividend_results.update(added_dividend)

    selected_facts = {key: list(annual_facts.get(key, [])) for key in _ANNUAL_FACT_KEYS}
    selected_facts["free_cash_flow"] = free_cash_flow
    return {
        "schema_version": 1,
        "ticker": symbol,
        "refreshed_at": timestamp,
        "status": "partial",
        "company": {
            "name": profile.get("longName") or profile.get("shortName") or symbol,
            "exchange": exchange,
            "currency": currency,
            "quote_type": quote_type,
            "eligible": identity_ok,
            "scope_message": scope_message or (
                "Some checklist criteria remain unresolved because free-source coverage is limited"
                if identity_ok else "Requires a verified U.S.-listed USD common stock with a matching SEC filer"
            ),
            "sec_identity": identity,
        },
        "quote": {"price": profile.get("regularMarketPrice"), "currency": currency,
                  "as_of": quote_as_of, "retrieved_at": timestamp,
                  "price_basis": profile.get("_quote_price_basis", "provider_quote")},
        "metrics": {
            "market_cap": market_cap_data,
            "revenue_cagr_3y": None if revenue_cagr is None else revenue_cagr,
        },
        "annual_facts": selected_facts,
        "scores": {
            "growth": _score(_GROWTH, growth_results, 13),
            "dividend": _score(_DIVIDEND, dividend_results, 7),
        },
        "sources": _source_records(
            symbol, profile, identity, selected_facts, market_cap_data, quote_as_of, timestamp,
            providers or {}, supplemental_data or {},
        ),
    }


def _facts_by_period(facts: list[dict]) -> dict[str, dict]:
    return {fact["period_end"]: fact for fact in facts if fact.get("unit") == "USD"}


def _fact_evidence(fact: dict, name: str) -> dict:
    return {
        "name": name,
        "value": fact["value"],
        "unit": fact["unit"],
        "period_start": fact.get("period_start"),
        "period_end": fact["period_end"],
        "filed": fact["filed"],
        "accession": fact.get("accession"),
        "source_url": fact.get("source_url"),
    }


def _free_cash_flow(annual_facts: dict[str, list[dict]]) -> list[dict]:
    operating = _facts_by_period(annual_facts.get("operating_cash_flow", []))
    capex = _facts_by_period(annual_facts.get("capital_expenditure", []))
    result = []
    for period, cash_flow in operating.items():
        spending = capex.get(period)
        if (spending is None or spending["value"] < 0
                or spending.get("period_start") != cash_flow.get("period_start")):
            continue
        result.append({
            "value": cash_flow["value"] - spending["value"],
            "unit": "USD",
            "period_end": period,
            "period_start": cash_flow.get("period_start"),
            "filed": max(cash_flow["filed"], spending["filed"]),
            "accession": None,
            "source_url": None,
            "source_urls": [cash_flow.get("source_url"), spending.get("source_url")],
            "inputs": [
                _fact_evidence(cash_flow, "Operating cash flow"),
                _fact_evidence(spending, "Capital expenditure"),
            ],
            "form": cash_flow.get("form"),
            "fiscal_year": cash_flow.get("fiscal_year"),
            "fiscal_period": cash_flow.get("fiscal_period"),
        })
    return sorted(result, key=lambda fact: fact["period_end"])


def _source_records(symbol: str, profile: dict, sec_identity: dict,
                    annual_facts: dict[str, list[dict]], market_cap_data: dict | None,
                    quote_as_of: str | None, retrieved_at: str,
                    providers: dict[str, str | None], supplemental_data: dict) -> list[dict]:
    by_filing = {}
    for metric, facts in annual_facts.items():
        for fact in facts:
            evidence = fact.get("inputs") or [_fact_evidence(fact, metric)]
            for input_fact in evidence:
                url = input_fact.get("source_url")
                if not url:
                    continue
                source = by_filing.setdefault(url, {
                    "name": "SEC EDGAR filing",
                    "provider": providers.get("sec", "sec"),
                    "url": url,
                    "as_of": input_fact["filed"],
                    "periods": [],
                    "metrics": [],
                })
                source["periods"].append({
                    "metric": input_fact.get("name", metric),
                    "period_start": input_fact.get("period_start"),
                    "period_end": input_fact["period_end"],
                    "filed": input_fact["filed"],
                })
                input_name = input_fact.get("name", metric)
                if input_name not in source["metrics"]:
                    source["metrics"].append(input_name)
    sources = list(by_filing.values())
    if sec_identity.get("submissions_url"):
        fact_metrics = [name for name in _ANNUAL_FACT_KEYS if annual_facts.get(name)]
        missing_metrics = [name for name in _ANNUAL_FACT_KEYS if not annual_facts.get(name)]
        note = (
            f"Latest annual report period {sec_identity.get('latest_annual_report_date') or 'unavailable'}. "
            f"Available annual facts: {', '.join(fact_metrics) or 'none'}. "
            f"Unavailable annual facts: {', '.join(missing_metrics) or 'none'}."
        )
        sources.append({
            "name": "SEC EDGAR submissions",
            "provider": providers.get("sec", "sec"),
            "url": sec_identity["submissions_url"],
            "as_of": retrieved_at,
            "note": f"Filer jurisdiction {sec_identity.get('jurisdiction')}; listed tickers and exchanges. {note}",
        })
    if sec_identity.get("security_source_url"):
        sources.append({
            "name": "SEC EDGAR annual filing cover",
            "provider": providers.get("sec", "sec"),
            "url": sec_identity["security_source_url"],
            "as_of": sec_identity.get("latest_annual_report_date"),
            "note": (
                f"Ticker-matched security title. Common shares as of "
                f"{(sec_identity.get('entity_common_shares') or {}).get('as_of') or 'unavailable'}."
            ),
        })
    fields = ["company identity"]
    if profile.get("regularMarketPrice") is not None:
        fields.append("quote price")
    if market_cap_data:
        fields.append("issuer-level market capitalization")
    notes = []
    if not quote_as_of:
        notes.append("OpenBB yfinance did not provide a quote timestamp")
    if not market_cap_data:
        notes.append("Market capitalization withheld because issuer-level basis could not be verified")
    if not any(annual_facts.get(name) for name in _ANNUAL_FACT_KEYS):
        notes.append("No annual filing facts were available for checklist scoring")
    sources.append({
        "name": "Company profile and quote",
        "provider": providers.get("equity", "yfinance"),
        "url": None,
        "as_of": quote_as_of,
        "retrieved_at": retrieved_at,
        "fields": fields,
        "note": ". ".join(notes) if notes else "",
    })
    for key, label in (("dividends", "Historical dividends"),
                       ("splits", "Historical stock splits"),
                       ("historical_prices", "Historical prices"),
                       ("revenue_estimates", "Revenue estimates")):
        covered_empty_history = (
            (key == "dividends" and supplemental_data.get("dividend_coverage"))
            or (key == "splits" and supplemental_data.get("split_coverage"))
        )
        if supplemental_data.get(key) or covered_empty_history:
            dividend_note = ""
            if key == "dividends" and any(
                not event["labeled"]
                for event in _dividend_events(supplemental_data[key])
            ):
                dividend_note = _UNLABELED_DIVIDEND_RULE
            sources.append({
                "name": label,
                "provider": providers.get("equity", "yfinance"),
                "as_of": retrieved_at,
                "retrieved_at": retrieved_at,
                "fields": [key.replace("_", " ")],
                "note": dividend_note,
            })
    return sources


def build_profile(ticker: str) -> dict:
    """Fetch one profile through the local OpenBB service."""
    symbol = ticker.strip().upper()
    profile_data, profile_provider = openbb.equity_profile(symbol)
    quote_data, quote_provider = openbb.equity_quote(symbol)
    profile = _normalize_openbb_profile(profile_data, quote_data)
    if (not isinstance(profile, dict) or not isinstance(profile.get("symbol"), str)
            or profile["symbol"].upper() != symbol
            or not isinstance(profile.get("quoteType"), str) or not profile["quoteType"]):
        raise ValueError("OpenBB returned an invalid company profile")
    scope = None
    if profile["quoteType"] != "EQUITY":
        instrument = "ETF" if profile["quoteType"] == "ETF" else profile["quoteType"]
        scope = f"{instrument} instruments are outside the verified U.S. common-stock profile scope"
    elif any(
        not isinstance(profile.get(field), str) or not profile[field].strip()
        for field in ("country", "currency", "exchange")
    ):
        raise ValueError("OpenBB returned an incomplete equity identity")
    elif profile["country"] != "United States":
        scope = "Only verified U.S.-domiciled issuers are supported"
    elif profile["currency"] != "USD":
        scope = "Only USD-quoted common stocks are supported"
    elif profile["exchange"] not in _US_EXCHANGES:
        scope = "The listing exchange could not be verified as a supported U.S. exchange"
    if scope:
        identity = _empty_identity()
        facts = {name: [] for name in _ANNUAL_FACT_KEYS}
        return evaluate_profile(
            symbol, profile, facts, None, sec_identity=identity, scope_message=scope,
            providers={"equity": quote_provider or profile_provider},
        )
    cik, sec_provider = openbb.sec_cik(symbol)
    raw_facts, fact_providers = _openbb_annual_facts(symbol, cik)
    latest_fact = max(
        (fact for rows in raw_facts.values() for fact in rows
         if str(fact.get("form", "")).startswith("10-K")),
        key=lambda fact: fact["period_end"], default=None,
    )
    filing_headers, _ = _optional_openbb(
        lambda: openbb.sec_filing_headers(latest_fact["source_url"])
    ) if latest_fact and latest_fact.get("source_url") else ({}, None)
    filing_headers = filing_headers if isinstance(filing_headers, dict) else {}
    sec_identity = _openbb_identity(profile, cik, raw_facts, filing_headers)
    facts = raw_facts if sec_identity.get("issuer_facts_verified") else {
        name: [] for name in _ANNUAL_FACT_KEYS
    }
    history_requested_at = datetime.now(UTC)
    today = history_requested_at.date()
    history_start = today - timedelta(days=6 * 366)
    historical_prices, price_provider = _optional_openbb(
        lambda: openbb.equity_historical_prices(
            symbol, history_start.isoformat(), today.isoformat()
        )
    )
    _validate_openbb_symbols(historical_prices, symbol, "historical prices")
    supplemental_data = {"historical_prices": historical_prices}
    if not profile.get("regularMarketTime"):
        latest_price = _latest_historical_price(historical_prices, today, now=history_requested_at)
        if latest_price:
            profile["regularMarketPrice"] = latest_price["close"]
            profile["regularMarketTime"] = latest_price["date"].isoformat()
            profile["_quote_price_basis"] = "daily_close"
    if _verified_identity(symbol, profile, cik, sec_identity):
        diluted_eps_rows, eps_provider = _optional_openbb(
            lambda: openbb.sec_company_facts(symbol, "EarningsPerShareDiluted")
        )
        dividends_start = today - timedelta(days=7 * 366)
        dividends, dividend_provider = _optional_openbb(
            lambda: openbb.equity_dividends(
                symbol, dividends_start.isoformat(), today.isoformat()
            )
        )
        eps_history, eps_history_provider = _optional_openbb(
            lambda: openbb.equity_historical_eps(symbol)
        )
        splits, splits_provider = _optional_openbb(
            lambda: openbb.equity_historical_splits(symbol)
        )
        revenue_estimates, estimate_provider = _optional_openbb(
            lambda: openbb.equity_revenue_estimates(symbol)
        )
        supplemental_data.update({
            "dividends": dividends,
            "diluted_eps": _normalize_sec_facts(diluted_eps_rows, today.isoformat(), symbol, cik),
            "eps_history": eps_history,
            "splits": splits,
            "split_coverage": ("complete_history" if splits_provider else None),
            "revenue_estimates": revenue_estimates,
            "dividend_coverage": ({
                "start_date": dividends_start.isoformat(), "end_date": today.isoformat(),
            } if dividend_provider else None),
        })
        for key in ("dividends", "eps_history", "revenue_estimates"):
            _validate_openbb_symbols(supplemental_data[key], symbol, key)
        _validate_openbb_symbols(supplemental_data["splits"], symbol, "splits")
        fact_providers["eps"] = eps_provider
        fact_providers["equity"] = (dividend_provider or eps_history_provider
                                     or estimate_provider or price_provider
                                     or quote_provider or profile_provider)
    return evaluate_profile(
        symbol, profile, facts, cik, sec_identity=sec_identity,
        providers={"equity": quote_provider or profile_provider,
                   "sec": fact_providers.get("sec") or sec_provider},
        supplemental_data=supplemental_data,
    )


def _normalize_openbb_profile(profile: dict, quote: dict) -> dict:
    """Map OpenBB's provider-neutral models onto the snapshot's legacy schema."""
    profile_symbol = profile.get("symbol")
    quote_symbol = quote.get("symbol")
    if (profile_symbol and quote_symbol
            and str(profile_symbol).upper() != str(quote_symbol).upper()):
        raise ValueError("OpenBB returned a quote for a different ticker")
    normalized = dict(profile)
    aliases = {
        "symbol": ("symbol",),
        "quoteType": ("issue_type", "quote_type", "quoteType"),
        "country": ("hq_country", "country", "country_name"),
        "currency": ("currency",),
        "exchange": ("stock_exchange", "exchange", "primary_exchange"),
        "longName": ("name", "long_name", "longName"),
        "shortName": ("short_name", "shortName"),
        "marketCap": ("market_cap", "marketCap"),
        "sharesOutstanding": ("shares_outstanding", "sharesOutstanding"),
    }
    for target, keys in aliases.items():
        for key in keys:
            if normalized.get(key) is not None:
                normalized[target] = normalized[key]
                break
    normalized["regularMarketPrice"] = _first_value(
        quote, "last_price", "price", "regular_market_price", "regularMarketPrice"
    )
    normalized["regularMarketTime"] = _first_value(
        quote, "last_price_datetime", "timestamp", "regular_market_time", "regularMarketTime"
    )
    if normalized.get("marketCap") is None:
        normalized["marketCap"] = _first_value(quote, "market_cap", "marketCap")
    return normalized


def _first_value(data: dict, *keys):
    return next((data[key] for key in keys if data.get(key) is not None), None)


_OPENBB_FACT_TAGS = {
    "revenue": ("RevenueFromContractWithCustomerExcludingAssessedTax", "Revenues", "SalesRevenueNet"),
    "net_income": ("NetIncomeLoss",),
    "gross_profit": ("GrossProfit",),
    "operating_cash_flow": ("NetCashProvidedByUsedInOperatingActivities",),
    "investing_cash_flow": ("NetCashProvidedByUsedInInvestingActivities",),
    "capital_expenditure": ("PaymentsToAcquirePropertyPlantAndEquipment", "PaymentsToAcquireProductiveAssets"),
}


def _openbb_annual_facts(
    symbol: str, cik: str | None
) -> tuple[dict[str, list[dict]], dict[str, str | None]]:
    cutoff = datetime.now(UTC).date().isoformat()
    output = {key: [] for key in _ANNUAL_FACT_KEYS}
    providers = {}
    if not cik:
        return output, providers
    for key, concepts in _OPENBB_FACT_TAGS.items():
        selected = {}
        selected_tags = {}
        for concept in concepts:
            rows, provider = _optional_openbb(
                lambda concept=concept: openbb.sec_company_facts(symbol, concept)
            )
            providers["sec"] = provider or providers.get("sec")
            facts = _normalize_sec_facts(rows, cutoff, symbol, cik)
            for fact in facts:
                period_key = (fact["period_end"], fact["unit"])
                previous = selected.get(period_key)
                if (previous is None or selected_tags[period_key] == concept
                        and fact["filed"] >= previous["filed"]):
                    selected[period_key] = fact
                    selected_tags[period_key] = concept
        output[key] = sorted(
            selected.values(), key=lambda fact: (fact["period_end"], fact["unit"])
        )
    return output, providers


def _optional_openbb(call) -> tuple[list[dict], str | None]:
    try:
        return call()
    except openbb.OpenBBUnavailableError:
        raise
    except openbb.OpenBBProviderError:
        raise
    except openbb.OpenBBError:
        return [], None


def _normalize_sec_facts(rows: list[dict], cutoff: str,
                         symbol: str | None = None,
                         expected_cik: str | None = None) -> list[dict]:
    latest = {}
    for row in rows:
        row_symbol = row.get("symbol")
        if row_symbol and symbol and str(row_symbol).upper() != symbol.upper():
            raise openbb.OpenBBError("OpenBB returned SEC facts for a different ticker")
        period_end = row.get("period_ending") or row.get("period_end")
        period_start = row.get("period_beginning") or row.get("period_start")
        filed = row.get("reported_date") or row.get("filed")
        form = row.get("form")
        unit = row.get("unit")
        value = row.get("value")
        row_cik = _normalized_cik(row.get("cik"))
        if (not period_end or not period_start or not filed or filed > cutoff
                or not isinstance(form, str)
                or not form.startswith(("10-K", "20-F", "40-F", "8-K")) or not unit
                or not isinstance(value, (int, float))
                or (expected_cik and row_cik != _normalized_cik(expected_cik))):
            continue
        try:
            duration = (datetime.fromisoformat(period_end).date()
                        - datetime.fromisoformat(period_start).date()).days
        except ValueError:
            continue
        if not 300 <= duration <= 400 or row.get("span") not in (None, "annual"):
            continue
        fact = {
            "value": value, "unit": unit, "period_end": period_end,
            "period_start": period_start, "filed": filed,
            "accession": row.get("accession"),
            "source_url": _openbb_filing_url(row), "form": form,
            "fiscal_year": row.get("fiscal_year"),
            "fiscal_period": row.get("fiscal_period"),
        }
        key = (period_end, unit)
        # A 10-K-family row beats an 8-K row for the same period and unit.
        filing_order = (not form.startswith("8-K"), filed, form.endswith("/A"),
                        row.get("accession") or "")
        previous = latest.get(key)
        previous_order = (
            not previous["form"].startswith("8-K"),
            previous["filed"], previous["form"].endswith("/A"),
            previous.get("accession") or "",
        ) if previous else None
        if previous_order is None or filing_order > previous_order:
            latest[key] = fact
    return sorted(latest.values(), key=lambda fact: (fact["period_end"], fact["unit"]))


def _openbb_filing_url(row: dict) -> str | None:
    cik = str(row.get("cik") or "").zfill(10).lstrip("0")
    accession = row.get("accession")
    if not cik or not accession:
        return None
    compact = accession.replace("-", "")
    return f"https://www.sec.gov/Archives/edgar/data/{cik}/{compact}/{accession}-index.html"


def _normalized_cik(value) -> str | None:
    if value is None:
        return None
    digits = re.sub(r"\D", "", str(value))
    return digits.zfill(10) if digits else None


def _validate_openbb_symbols(rows: list[dict], symbol: str, label: str) -> None:
    for row in rows:
        row_symbol = row.get("symbol")
        if row_symbol and str(row_symbol).upper() != symbol.upper():
            raise openbb.OpenBBError(f"OpenBB returned {label} for a different ticker")


def _openbb_identity(profile: dict, cik: str | None,
                     facts: dict[str, list[dict]], filing_headers: dict) -> dict:
    annual = [fact for rows in facts.values() for fact in rows]
    latest = max((fact for fact in annual
                  if str(fact.get("form", "")).startswith("10-K")),
                 key=lambda fact: fact["period_end"], default=None)
    cover = filing_headers.get("cover_page") or {}
    securities = []
    for key in ("12(b) Securities", "12(g) Securities"):
        rows = cover.get(key)
        if isinstance(rows, list):
            securities.extend(row for row in rows if isinstance(row, dict))
    equity_securities = [
        security for security in securities
        if _is_common_equity_security_title(str(security.get("Title") or ""))
        and str(security.get("Symbol") or "").strip()
        and str(security.get("Symbol") or "").strip().upper() != "NO TRADING SYMBOL"
    ]
    matching_security = next((security for security in securities
                              if str(security.get("Symbol", "")).strip().upper()
                              == profile["symbol"].upper()), None)
    shares_rows, _ = _optional_openbb(
        lambda: openbb.sec_company_facts(profile["symbol"], "WeightedAverageNumberOfSharesOutstandingBasic")
    )
    shares = []
    for row in shares_rows:
        date = row.get("period_ending") or row.get("period_end")
        value = row.get("value")
        filed = row.get("reported_date")
        if (date and filed and filed <= datetime.now(UTC).date().isoformat()
                and str(row.get("form", "")).startswith("10-K")
                and row.get("span", "annual") == "annual"
                and isinstance(value, (int, float))
                and _normalized_cik(row.get("cik")) == _normalized_cik(cik)
                and (not row.get("symbol")
                     or str(row["symbol"]).upper() == profile["symbol"].upper())):
            shares.append({"value": value, "as_of": date, "filed": filed,
                           "accession": row.get("accession"), "source_url": _openbb_filing_url(row)})
    share_count = max(shares, key=lambda item: (item["as_of"], item.get("filed", "")), default=None)
    jurisdiction = cover.get("Entity Incorporation, State or Country Code")
    cik_matches = bool(cik and _normalized_cik(filing_headers.get("cik"))
                       == _normalized_cik(cik))
    title = matching_security.get("Title", "") if matching_security else ""
    security_is_common = _is_common_equity_security_title(title)
    security_exchange_matches = bool(
        matching_security
        and _sec_exchange_matches(profile.get("exchange"), [matching_security.get("Exchange", "")])
    )
    listed_equity_tickers = sorted({
        str(security["Symbol"]).strip().upper() for security in equity_securities
    })
    ticker_in_cover = profile["symbol"].upper() in listed_equity_tickers
    issuer_facts_verified = bool(
        cik_matches and ticker_in_cover and matching_security
        and security_is_common and security_exchange_matches
    )
    return {
        "cik": cik,
        "domestic": jurisdiction in _US_JURISDICTIONS,
        "jurisdiction": jurisdiction,
        "security_title": matching_security.get("Title") if matching_security else None,
        "entity_common_shares": share_count,
        "ticker_verified": issuer_facts_verified,
        "issuer_facts_verified": issuer_facts_verified,
        "listed_tickers": listed_equity_tickers,
        "listed_exchanges": [security.get("Exchange", "") for security in equity_securities],
        "ticker_count": len(listed_equity_tickers),
        "latest_annual_report_date": filing_headers.get("period_ending") or (latest.get("period_end") if latest else None),
        "security_source_url": latest.get("source_url") if latest else None,
        "submissions_url": None,
    }


def _score_openbb_criteria(profile: dict, annual_facts: dict[str, list[dict]], data: dict,
                           quote_as_of: str | None, retrieved_at: str,
                           providers: dict[str, str | None]) -> tuple[dict, dict]:
    source = f"OpenBB ({providers.get('equity') or 'yfinance'})"
    growth = {}
    dividend = {}
    periods = _annual_periods(annual_facts.get("revenue", []))
    events = _dividend_events(data.get("dividends", []))
    eps = _annual_eps(data.get("diluted_eps", []))

    latest_period = periods[-1] if periods else None
    previous_period = periods[-2] if len(periods) > 1 else None
    dividend_coverage = data.get("dividend_coverage") or {}
    eps_source = f"OpenBB ({providers.get('equity') or 'yfinance'} and {providers.get('sec') or 'sec'})"
    comparable_dividend_years = (
        latest_period and previous_period
        and _consecutive_annual_periods([previous_period, latest_period])
        and _covered_period(previous_period, dividend_coverage)
        and _covered_period(latest_period, dividend_coverage)
    )
    if comparable_dividend_years:
        latest_dividends = _dividends_in_period(events, latest_period, dividend_coverage)
        previous_dividends = _dividends_in_period(events, previous_period, dividend_coverage)
        if latest_dividends is not None and previous_dividends is not None:
            if previous_dividends > 0:
                ratio = latest_dividends / previous_dividends - 1
                dividend["D3"] = _criterion(
                    "D3", "supported" if ratio >= 0.03 else "refuted", ratio * 100,
                    "% growth", [
                        _dividend_period(latest_period, latest_dividends),
                        _dividend_period(previous_period, previous_dividends),
                    ], source, reason=_with_dividend_rule(
                        "Regular annual dividends per share compared with 3% growth rule",
                        events, latest_period, previous_period),
                    as_of=(_latest_dividend_date(events, latest_period)
                           or latest_period["period_end"]),
                )
            else:
                dividend["D3"] = _criterion("D3", "unresolved", reason="A positive prior-year regular dividend is required")
        else:
            dividend["D3"] = _criterion("D3", "unresolved", reason="Comparable regular dividend history is unavailable")
    else:
        dividend["D3"] = _criterion("D3", "unresolved", reason="Two comparable fiscal years of regular dividends are required")

    matching_eps = next((fact for fact in eps
                         if latest_period
                         and fact["period_end"] == latest_period["period_end"]
                         and fact["period_start"] == latest_period["period_start"]
                         and _eps_unit_is_usd_per_share(fact.get("unit"))), None)
    latest_dividends = (_dividends_in_period(events, latest_period, dividend_coverage)
                        if latest_period and _covered_period(latest_period, dividend_coverage)
                        else None)
    split_basis = _d2_split_basis(
        latest_period, matching_eps, data.get("splits", []), data.get("split_coverage")
    )
    split_evidence = {
        "period_start": latest_period.get("period_start") if latest_period else None,
        "period_end": retrieved_at[:10],
        "filed": None,
        "accession": None,
        "source_url": None,
        "inputs": [{
            "name": "Historical stock split check",
            "provider": providers.get("equity") or "yfinance",
            "coverage": data.get("split_coverage"),
            "events": data.get("splits", []),
        }],
    }
    if (matching_eps and latest_dividends is not None and split_basis
            and _comparable_annual_periods([latest_period])
            and matching_eps["value"] > 0):
        payout = latest_dividends / matching_eps["value"]
        dividend["D2"] = _criterion(
            "D2", "supported" if payout < 0.70 else "refuted", payout * 100,
            "% of diluted EPS", [
                _dividend_period(latest_period, latest_dividends),
                _fact_period(matching_eps),
                split_evidence,
            ], eps_source, matching_eps.get("source_url"),
            _with_dividend_rule(
                "Regular annual dividends per share divided by same-year diluted EPS compared with <70% rule",
                events, latest_period),
            as_of=retrieved_at,
        )
    else:
        reason = "Dividend and EPS share basis cannot be verified across stock splits" if matching_eps and latest_dividends is not None and not split_basis else "Same-period positive diluted EPS and regular dividends are required"
        dividend["D2"] = _criterion("D2", "unresolved", reason=reason)

    quote_date = _as_date(quote_as_of)
    price = profile.get("regularMarketPrice")
    trailing_dividends = None
    if (quote_date and isinstance(price, (int, float)) and price > 0
            and dividend_coverage
            and _covered_window(quote_date - timedelta(days=365), quote_date,
                                dividend_coverage)):
        trailing_dividends = _dividends_in_period(
            events, {"period_start": (quote_date - timedelta(days=365)).isoformat(),
                     "period_end": quote_date.isoformat()}, dividend_coverage,
        )
    if trailing_dividends is not None:
        yield_pct = trailing_dividends / price * 100
        dividend["D4"] = _criterion(
            "D4", "supported" if yield_pct > 3 else "refuted", yield_pct,
            "% yield", [{"period_start": (quote_date - timedelta(days=365)).isoformat(),
                         "period_end": quote_date.isoformat(), "filed": None,
                         "accession": None, "source_url": None}], source,
            reason=_with_dividend_rule(
                "Trailing 12-month regular dividends per share divided by quote price compared with >3% rule",
                events, {"period_start": (quote_date - timedelta(days=365)).isoformat(),
                         "period_end": quote_date.isoformat()}),
            as_of=quote_as_of,
        )
    else:
        dividend["D4"] = _criterion("D4", "unresolved", reason="A dated quote and trailing 12-month dividend history are required")

    five_periods = periods[-5:]
    if (len(five_periods) == 5
            and _consecutive_annual_periods(five_periods)
            and all(_covered_period(period, dividend_coverage) for period in five_periods)):
        amounts = [_dividends_in_period(events, period, dividend_coverage)
                   for period in five_periods]
        paid_years = [None if amount is None else amount > 0 for amount in amounts]
        if any(value is None for value in paid_years):
            dividend["D7"] = _criterion("D7", "unresolved", reason="Five complete annual dividend periods are required")
        else:
            dividend["D7"] = _criterion(
                "D7", "supported" if all(paid_years) else "refuted", paid_years,
                "annual periods paid", [_dividend_period(period, None) for period in five_periods],
                source, reason=_with_dividend_rule(
                    "Regular dividends paid in five consecutive fiscal years",
                    events, *five_periods),
                as_of=(_latest_dividend_date(events, five_periods[-1])
                       or five_periods[-1]["period_end"]),
            )
    else:
        dividend["D7"] = _criterion("D7", "unresolved", reason="Five consecutive fiscal years of dividend evidence are required")

    growth["G3"] = _score_revenue_estimate(
        annual_facts.get("revenue", []), data.get("revenue_estimates", []),
        source, retrieved_at, profile.get("currency"),
    )
    historical_price = _historical_closes(data.get("historical_prices", []))
    valuation = _historical_pe(
        data.get("eps_history", []), historical_price, price, quote_as_of, source
    )
    growth["G6"] = valuation["G6"]
    dividend["D11"] = valuation["D11"]
    return growth, dividend


def _annual_periods(facts: list[dict]) -> list[dict]:
    by_end = {}
    for fact in facts:
        start, end = fact.get("period_start"), fact.get("period_end")
        if fact.get("unit") != "USD" or not start or not end:
            continue
        if end not in by_end or fact.get("filed", "") > by_end[end].get("filed", ""):
            by_end[end] = fact
    return sorted(by_end.values(), key=lambda fact: fact["period_end"])


_UNLABELED_DIVIDEND_RULE = (
    "The provider does not label dividends; each dividend is counted as regular "
    "unless the provider marks it special."
)


def _with_dividend_rule(reason: str, events: list[dict], *periods: dict) -> str:
    """Append the unlabeled-dividend rule when an unlabeled dividend contributed."""
    for period in periods:
        start, end = _as_date(period.get("period_start")), _as_date(period.get("period_end"))
        if start and end and any(not event["labeled"] and start <= event["date"] <= end
                                 for event in events):
            return f"{reason}. {_UNLABELED_DIVIDEND_RULE}"
    return reason


def _dividend_events(rows: list[dict]) -> list[dict]:
    events = []
    for row in rows:
        date = _as_date(row.get("ex_dividend_date") or row.get("date"))
        value = _first_value(row, "amount", "dividend", "value")
        label = str(row.get("type") or row.get("dividend_type") or "").strip().lower()
        if date and isinstance(value, (int, float)) and value > 0:
            events.append({"date": date, "value": float(value),
                           "classification": "special" if "special" in label else "regular",
                           "labeled": bool(label)})
    return sorted(events, key=lambda event: event["date"])


def _dividends_in_period(events: list[dict], period: dict,
                        coverage: dict | None = None) -> float | None:
    start, end = _as_date(period.get("period_start")), _as_date(period.get("period_end"))
    if not start or not end or not _covered_window(start, end, coverage or {}):
        return None
    period_events = [event for event in events if start <= event["date"] <= end]
    return sum(event["value"] for event in period_events
               if event["classification"] == "regular")


def _d2_split_basis(period: dict | None, eps: dict | None,
                    rows: list[dict], coverage: str | None) -> bool:
    """Prove dividends and annual EPS use the same per-share basis.

    OpenBB's Yahoo dividend history is split-adjusted, while SEC EPS is reported
    in the filing's share basis. Without complete split history, or when any
    split overlaps or follows the EPS fiscal period, those values cannot be
    compared safely.
    """
    if not period or not eps or coverage != "complete_history":
        return False
    start, end = _as_date(period.get("period_start")), _as_date(period.get("period_end"))
    filed = _as_date(eps.get("filed"))
    if not start or not end or not filed:
        return False
    for row in rows:
        split_date = _as_date(row.get("date") or row.get("ex_date"))
        ratio = _first_value(row, "split", "split_ratio", "ratio", "numerator")
        denominator = row.get("denominator")
        if isinstance(ratio, str) and ":" in ratio:
            try:
                numerator, denominator_text = ratio.split(":", 1)
                ratio = float(numerator) / float(denominator_text)
            except (ValueError, ZeroDivisionError):
                return False
        elif denominator and isinstance(ratio, (int, float)):
            ratio = float(ratio) / float(denominator)
        if (not split_date or not isinstance(ratio, (int, float))
                or ratio <= 0):
            return False
        # Split-adjusted Yahoo dividends and the filing's annual EPS cannot
        # share a verified basis when a split occurred during or after this
        # fiscal period, including a split between period end and filing.
        if split_date >= start:
            return False
    return True


def _covered_window(start: date, end: date, coverage: dict) -> bool:
    covered_start = _as_date(coverage.get("start_date"))
    covered_end = _as_date(coverage.get("end_date"))
    return bool(covered_start and covered_end and covered_start <= start and covered_end >= end)


def _covered_period(period: dict, coverage: dict) -> bool:
    start, end = _as_date(period.get("period_start")), _as_date(period.get("period_end"))
    return bool(start and end and _covered_window(start, end, coverage))


def _consecutive_annual_periods(periods: list[dict]) -> bool:
    # Fiscal-year metadata can repeat the current filing's `fy` for older
    # comparative periods. Contiguous, annual-length periods prove succession.
    return bool(periods) and _comparable_annual_periods(periods)


def _eps_unit_is_usd_per_share(unit: str | None) -> bool:
    normalized = (unit or "").lower().replace(" ", "")
    return normalized in {"usd/shares", "usd/share", "usd/sh"}


def _latest_dividend_date(events: list[dict], period: dict) -> str | None:
    start, end = _as_date(period.get("period_start")), _as_date(period.get("period_end"))
    if not start or not end:
        return None
    dates = [event["date"] for event in events if start <= event["date"] <= end]
    return max(dates).isoformat() if dates else None


def _annual_eps(rows: list[dict]) -> list[dict]:
    return sorted(
        [fact for fact in rows if fact.get("period_start") and fact.get("period_end")
         and fact.get("filed") and isinstance(fact.get("value"), (int, float))],
        key=lambda fact: fact["period_end"],
    )


def _fact_period(fact: dict) -> dict:
    return {"period_start": fact.get("period_start"), "period_end": fact["period_end"],
            "filed": fact.get("filed"), "accession": fact.get("accession"),
            "source_url": fact.get("source_url")}


def _dividend_period(period: dict, amount: float | None) -> dict:
    return {"period_start": period["period_start"], "period_end": period["period_end"],
            "filed": None, "accession": None, "source_url": None,
            "value": amount, "unit": "USD per share"}


def _score_revenue_estimate(facts: list[dict], estimates: list[dict],
                            source: str, as_of: str,
                            currency: str | None) -> dict:
    actual = _annual_periods(facts)
    if not actual:
        return _criterion("G3", "unresolved", reason="Latest actual annual revenue is unavailable")
    latest = actual[-1]
    fiscal_year = latest.get("fiscal_year")
    if not isinstance(fiscal_year, int) or latest.get("fiscal_period") != "FY":
        return _criterion("G3", "unresolved", reason="The latest actual fiscal year is not identified")
    target_year = fiscal_year + 3
    estimate = next((row for row in estimates
                     if row.get("fiscal_year") == target_year
                     and row.get("period_end")), None)
    value = estimate.get("mean") if estimate else None
    forecast_end = _as_date(estimate.get("period_end")) if estimate else None
    actual_end = _as_date(latest["period_end"])
    if forecast_end and actual_end:
        target_day = min(actual_end.day, calendar.monthrange(target_year, actual_end.month)[1])
        anniversary = date(target_year, actual_end.month, target_day)
        aligned_end = forecast_end.year == target_year and abs((forecast_end - anniversary).days) <= 15
    else:
        aligned_end = False
    if (not isinstance(value, (int, float)) or latest["value"] <= 0 or value <= 0
            or not estimate.get("number_of_analysts")
            or estimate.get("currency") != currency or currency != "USD"
            or not aligned_end):
        return _criterion("G3", "unresolved", reason="A currency-matched year-three fiscal revenue estimate is required")
    cagr = (value / latest["value"]) ** (1 / 3) - 1
    return _criterion(
        "G3", "supported" if _cagr_exceeds(latest["value"], value, "0.10") else "refuted",
        cagr * 100, "% CAGR", [_fact_period(latest), {
            "period_start": latest["period_end"],
            "period_end": forecast_end.isoformat(), "filed": None,
            "accession": None, "source_url": None,
        }], source, reason="Year-three revenue forecast compared with >10% CAGR rule",
        as_of=as_of,
    )


def _historical_closes(rows: list[dict]) -> dict:
    closes = {}
    for row in rows:
        date = _as_date(row.get("date"))
        close = _first_value(row, "close", "adj_close")
        if date and isinstance(close, (int, float)) and close > 0:
            closes[date] = float(close)
    return closes


def _latest_historical_price(
    rows: list[dict], as_of: date | None = None, now: datetime | None = None,
) -> dict | None:
    """Return only a daily bar whose regular U.S. equity session has closed."""
    current = now or datetime.now(UTC)
    if current.tzinfo is None:
        raise ValueError("now must include a timezone")
    market_now = current.astimezone(_US_EQUITY_MARKET_TZ)
    current_date = min(as_of, market_now.date()) if as_of else market_now.date()
    if current_date == market_now.date() and market_now.time() < time(16, 0):
        current_date -= timedelta(days=1)
    prices = _historical_closes(rows)
    prices = {day: close for day, close in prices.items() if day <= current_date}
    if not prices:
        return None
    latest = max(prices)
    return {"date": latest, "close": prices[latest]}


def _historical_pe(rows: list[dict], closes: dict, current_price,
                   quote_as_of: str | None, source: str) -> dict:
    quote_date = _as_date(quote_as_of)
    if quote_date:
        closes = {day: close for day, close in closes.items() if day <= quote_date}
    eps = []
    for row in rows:
        date = _as_date(row.get("date"))
        value = _first_value(row, "eps_actual", "actual_eps", "value")
        if date and (quote_date is None or date <= quote_date) and isinstance(value, (int, float)):
            eps.append({"date": date, "value": float(value)})
    eps_by_date = {item["date"]: item for item in eps}
    eps = [eps_by_date[key] for key in sorted(eps_by_date)]
    samples = []
    for index in range(3, len(eps)):
        trailing = eps[index - 3:index + 1]
        filed = trailing[-1]["date"]
        if (any(item["value"] <= 0 for item in trailing)
                or any(not 60 <= (later["date"] - earlier["date"]).days <= 150
                       for earlier, later in zip(trailing[:-1], trailing[1:], strict=True))):
            continue
        trailing_eps = sum(item["value"] for item in trailing)
        price_date = next((day for day in sorted(closes) if filed <= day <= filed + timedelta(days=7)), None)
        if price_date:
            samples.append({"pe": closes[price_date] / trailing_eps, "date": price_date,
                            "filed": filed, "eps": trailing_eps, "price": closes[price_date]})
    current_events = [item for item in eps if quote_date and item["date"] <= quote_date]
    current_trailing = current_events[-4:]
    current_trailing_is_consecutive = (
        len(current_trailing) == 4
        and all(60 <= (later["date"] - earlier["date"]).days <= 150
                for earlier, later in zip(current_trailing[:-1], current_trailing[1:], strict=True))
        and quote_date - current_trailing[-1]["date"] <= timedelta(days=180)
    )
    current_eps = (sum(item["value"] for item in current_trailing)
                   if current_trailing_is_consecutive else None)
    if (len(samples) < 3 or not isinstance(current_price, (int, float))
            or current_price <= 0 or not current_eps or current_eps <= 0 or not quote_as_of):
        reason = "Three reported trailing-EPS observations and matching prices are required"
        return {
            key: _criterion(key, "unresolved", reason=reason)
            for key in ("D11", "G6")
        }
    ordered_pe = sorted(sample["pe"] for sample in samples)
    midpoint = len(ordered_pe) // 2
    median = (ordered_pe[midpoint] if len(ordered_pe) % 2
              else (ordered_pe[midpoint - 1] + ordered_pe[midpoint]) / 2)
    current = current_price / current_eps
    periods = [{"period_start": None, "period_end": sample["date"].isoformat(),
                "filed": sample["filed"].isoformat(), "accession": None,
                "source_url": None,
                "inputs": [{"name": "Trailing EPS", "value": sample["eps"],
                            "unit": "USD per share", "period_end": sample["filed"].isoformat()},
                           {"name": "Closing price", "value": sample["price"],
                            "period_end": sample["date"].isoformat()}]}
               for sample in samples]
    periods.append({"period_start": None, "period_end": quote_as_of,
                    "filed": None, "accession": None, "source_url": None,
                    "inputs": [{"name": "Current P/E", "value": current},
                               {"name": "Historical median P/E", "value": median}]})
    common = {"value": current, "unit": "P/E", "periods": periods, "source": source,
              "reason": "Current P/E compared with historical annual P/E median",
              "as_of": quote_as_of}
    return {
        "D11": _criterion("D11", "supported" if current <= median else "refuted",
                          **common),
        "G6": _criterion("G6", "supported" if current < median else "refuted",
                         **common),
    }


def _as_date(value) -> date | None:
    if isinstance(value, datetime):
        return value.date()
    if not isinstance(value, str):
        return None
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00")).date()
    except ValueError:
        return None


def _empty_identity() -> dict:
    return {
        "cik": None,
        "domestic": False,
        "jurisdiction": None,
        "security_title": None,
        "entity_common_shares": None,
        "ticker_verified": False,
        "listed_tickers": [],
        "listed_exchanges": [],
        "ticker_count": 0,
        "latest_annual_report_date": None,
        "security_source_url": None,
        "submissions_url": None,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build a free public-data stock profile")
    parser.add_argument("ticker")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    try:
        snapshot = build_profile(args.ticker)
        serialized = json.dumps(snapshot, allow_nan=False, indent=2) + "\n"
        if args.output:
            replace_file(args.output, lambda temp: Path(temp).write_text(serialized, encoding="utf-8"))
        sys.stdout.write(serialized)
        return 0
    except Exception as exc:  # the invoking dashboard owns the user-facing error
        sys.stderr.write(f"Stock profile refresh failed: {exc}\n")
        if isinstance(exc, openbb.OpenBBUnavailableError):
            return 3
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
