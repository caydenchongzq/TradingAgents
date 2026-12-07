"""Free, filing-backed first-pass stock profile and checklist scores."""

from __future__ import annotations

import argparse
import calendar
import json
import re
import sys
from datetime import UTC, date, datetime, time, timedelta
from decimal import Decimal, localcontext
from pathlib import Path
from zoneinfo import ZoneInfo

from tradingagents.dataflows.files import replace_file
from tradingagents.dataflows.vendors import openbb
from tradingagents.stock_profile_forecasts import anchor_annual_estimates

_KNOWN_MULTI_CLASS_CIKS = {"0001652044", "0001067983"}
_KNOWN_BAD_CIK_MAP_TICKERS = {"XOM"}
_AUTOMATED_CHECKS = {
    "growth": (19, {"G2", "G3", "G6", "G9", "G11", "G12", "G16", "G19"}, 13),
    "dividend": (12, {"D2", "D3", "D4", "D5", "D6", "D7", "D8", "D10", "D11", "D12"}, 7),
}
_GROWTH = {
    "G1": "Business understanding", "G2": "Historical revenue growth",
    "G3": "Forecast revenue growth", "G4": "Addressable market growth",
    "G5": "Valuation versus peers", "G6": "Valuation versus history",
    "G7": "Revenue growth versus peers", "G8": "Gross margin versus peers",
    "G9": "Gross margin trend", "G10": "Net margin versus peers",
    "G11": "Interest coverage", "G12": "Investing cash flow",
    "G13": "Network effects or switching costs", "G14": "Brand advantage",
    "G15": "Barriers and competitive threats", "G16": "Issuance and dilution",
    "G17": "Repurchase plan", "G18": "Ten-year product use", "G19": "Implied valuation upside",
}
_DIVIDEND = {
    "D1": "Business understanding", "D2": "Payout ratio", "D3": "Dividend growth",
    "D4": "Dividend yield", "D5": "Historical revenue growth",
    "D6": "Historical net-income growth", "D7": "Dividend history",
    "D8": "Market capitalization", "D9": "Brand recognition",
    "D10": "Free cash flow trend", "D11": "P/E versus history", "D12": "Issuance and dilution",
}
_RULES = {
    "D1": "Human judgement: explain the business and how it generates cash.",
    "D2": "Same-year regular DPS divided by positive diluted EPS is below 70%.",
    "D3": "Regular annual DPS growth is at least 3%.",
    "D4": "Covered trailing 12-month regular dividend yield is above 3%.",
    "D5": "Three-year revenue CAGR is above 5%.",
    "D6": "Three-year net-income CAGR is above 5%, with positive comparable endpoints.",
    "D7": "Regular dividends were paid in five consecutive fiscal years.",
    "D8": "USD market capitalization is above USD 10 billion.",
    "D9": "Human judgement: assess broad customer brand recognition.",
    "D10": "All three changes across four annual FCF values are flat or rising.",
    "D11": "Current P/E is at or below its median from at least three of the last five fiscal years.",
    "D12": "Share CAGR is nonpositive or below half of revenue CAGR.",
    "G1": "Human judgement: explain the business and its likely growth drivers.",
    "G2": "Three-year revenue CAGR is above 10%.",
    "G3": "Confirmed two-year forecast revenue CAGR is above 10%.",
    "G4": "Human judgement: assess addressable-market growth.",
    "G5": "Peer comparison is outside automated scoring.",
    "G6": "Current P/E, or P/S when FY0 EPS is nonpositive, is at or below its historical median.",
    "G7": "Peer comparison is outside automated scoring.",
    "G8": "Peer comparison is outside automated scoring.",
    "G9": "Gross margin rises in both of the last two annual comparisons.",
    "G10": "Peer comparison is outside automated scoring.",
    "G11": "Operating income divided by positive gross interest expense is above 2x.",
    "G12": "Latest annual net investing cash flow is negative.",
    "G13": "Human judgement: assess network effects or switching costs.",
    "G14": "Human judgement: assess a material brand advantage.",
    "G15": "Human judgement: assess barriers and competitive threats.",
    "G16": "Share CAGR is nonpositive or below half of revenue CAGR.",
    "G17": "Human judgement: verify a dated repurchase announcement.",
    "G18": "Human judgement: assess continued product use over ten years.",
    "G19": "Own five-year median P/E times the furthest EPS estimate implies over 15% upside.",
}
_US_EQUITY_MARKET_TZ = ZoneInfo("America/New_York")






def _comparable_annual_periods(facts: list[dict]) -> bool:
    ordered = sorted(facts, key=lambda fact: fact["period_end"])
    ends = [datetime.fromisoformat(fact["period_end"]).date() for fact in ordered]
    if any(not 300 <= (later - earlier).days <= 400
           for earlier, later in zip(ends[:-1], ends[1:], strict=True)):
        return False
    for index, fact in enumerate(ordered):
        start = fact.get("period_start")
        if start:
            start_date = datetime.fromisoformat(start).date()
            if start_date > ends[index]:
                return False
            if index and start_date != ends[index - 1] + timedelta(days=1):
                return False
            if not 300 <= (ends[index] - start_date).days <= 400:
                return False
    return True

def _score_v2(results: dict[str, dict], eligible: bool) -> dict:
    judgement_ids = {"D1", "D9", "G1", "G4", "G13", "G14", "G15", "G17", "G18"}
    peer_ids = {"G5", "G7", "G8", "G10"}
    output = {}
    for name, (count, automated, target) in _AUTOMATED_CHECKS.items():
        criteria = []
        definitions = _GROWTH if name == "growth" else _DIVIDEND
        for identifier, label in definitions.items():
            if identifier in judgement_ids:
                result = {"status": "not_counted", "reason_category": "judgement",
                          "reason": "This check requires human judgement"}
            elif identifier in peer_ids:
                result = {"status": "not_counted", "reason_category": "peer",
                          "reason": "Peer data is outside phase 1"}
            elif not eligible:
                result = {"status": "not_counted", "reason_category": "missing_data",
                          "reason": "No eligible USD SEC statement data is available"}
            else:
                result = results.get(identifier) or {
                    "status": "not_counted", "reason_category": "missing_data",
                    "reason": "Required source data is unavailable",
                }
            periods = result.get("periods", [])
            as_of = max((item.get("period_end") for item in periods
                         if isinstance(item.get("period_end"), str)), default=None)
            criteria.append({"id": identifier, "name": label, "rule": _RULES[identifier],
                "as_of": as_of, "value": None, "unit": None,
                "periods": [], "source": None, "source_url": None, **result})
        not_applicable = sum(item["reason_category"] == "not_applicable"
                             for item in criteria if item["id"] in automated)
        applicable = len(automated) - not_applicable
        evaluable = sum(item["status"] in {"pass", "fail"}
                        for item in criteria if item["id"] in automated)
        passed = sum(item["status"] == "pass"
                     for item in criteria if item["id"] in automated)
        coverage = evaluable / applicable if applicable else None
        ratio = passed / evaluable if evaluable else None
        verdict = _track_verdict(passed, evaluable, applicable, count, target, eligible)
        output[name] = {
            "criteria": criteria,
            "passed": passed,
            "evaluable": evaluable,
            "applicable": applicable,
            "ratio": ratio,
            "coverage": coverage,
            "threshold": target / count,
            "verdict": verdict,
            "label": "Automated screen, not a buy signal",
        }
    return output


def _track_verdict(passed: int, evaluable: int, applicable: int,
                   denominator: int, target: int, eligible: bool = True) -> str:
    if not eligible or not applicable or evaluable * 5 < applicable * 4:
        return "Insufficient data"
    if passed * denominator >= evaluable * target:
        return "Good"
    return "Below target"


def _statement_period(row: dict) -> tuple[int | None, str | None]:
    year = row.get("fiscal_year")
    period_end = row.get("period_ending") or row.get("period_end")
    if isinstance(year, str) and year.isdigit():
        year = int(year)
    if not isinstance(year, int) and isinstance(period_end, str) and len(period_end) >= 4:
        year = int(period_end[:4])
    return year if isinstance(year, int) else None, period_end


def _reconcile_annual_statement_rows(rows: list[dict]) -> list[dict]:
    """Correct duplicate FY labels only when annual end-date chronology proves them wrong."""
    grouped: dict[date, list[dict]] = {}
    for row in rows:
        _, raw_end = _statement_period(row)
        end = _as_date(raw_end)
        if end is not None:
            grouped.setdefault(end, []).append(row)
    ends = sorted(grouped)
    years_by_end = {}
    for end in ends:
        years = set()
        for row in grouped[end]:
            year = row.get("fiscal_year")
            if isinstance(year, str) and year.isdigit():
                year = int(year)
            if type(year) is int:
                years.add(year)
        if len(years) != 1:
            return rows
        years_by_end[end] = next(iter(years))
    if (len(ends) < 3 or len(set(years_by_end.values())) == len(ends)
            or years_by_end[ends[-1]] != max(years_by_end.values())):
        return rows
    intervals = [(later - earlier).days for earlier, later in zip(ends[:-1], ends[1:], strict=True)]
    if any(not 300 <= days <= 400 for days in intervals):
        return rows

    latest_fiscal_year = years_by_end[ends[-1]]
    normalized_years = {
        end: latest_fiscal_year - (len(ends) - index - 1)
        for index, end in enumerate(ends)
    }
    copies = [dict(row) for row in rows]
    index_by_id = {id(row): index for index, row in enumerate(rows)}
    for index, end in enumerate(ends):
        expected_year = normalized_years[end]
        for row in grouped[end]:
            copied = copies[index_by_id[id(row)]]
            original_year = copied.get("fiscal_year")
            if isinstance(original_year, str) and original_year.isdigit():
                original_year = int(original_year)
            if original_year != expected_year:
                copied["source_fiscal_year"] = row.get("source_fiscal_year", original_year)
                copied["fiscal_year"] = expected_year
                copied["fiscal_year_reconciled"] = True
            original_start = copied.get("period_beginning") or copied.get("period_start")
            if not original_start and index > 0:
                expected_start = (ends[index - 1] + timedelta(days=1)).isoformat()
                copied["period_beginning"] = expected_start
                copied["period_start_inferred"] = True
    return copies


def _fact_value(row: dict, key: str, source: str, currency: str | None) -> dict | None:
    year, period_end = _statement_period(row)
    value = row.get(key)
    if year is None or not period_end or not isinstance(value, (int, float)):
        return None
    if key in {"purchase_of_plant_property_and_equipment", "capital_expenditure"}:
        value = abs(value)
    fact = {
        "value": value,
        "unit": row.get("reported_currency") or currency or "USD",
        "fiscal_year": year,
        "fiscal_period": row.get("fiscal_period"),
        "period_end": period_end,
        "period_start": row.get("period_beginning") or row.get("period_start"),
        "source": source,
        "fiscal_year_inferred": row.get("fiscal_year") is None,
    }
    if row.get("fiscal_year_reconciled"):
        fact["source_fiscal_year"] = row.get("source_fiscal_year")
        fact["fiscal_year_reconciled"] = True
    if row.get("period_start_inferred"):
        fact["period_start_inferred"] = True
    return fact


def _annual_facts_from_statements(
    income_rows: list[dict], cash_rows: list[dict], currency: str | None,
    source: str = "sec",
) -> dict[str, list[dict]]:
    candidates_by_source = {
        "sec": {
            "revenue": ("total_revenue", "operating_revenue"),
            "net_income": ("net_income",),
            "gross_profit": ("total_gross_profit",),
            "operating_income": ("total_operating_income",),
            "interest_expense": ("total_interest_expense",),
            "diluted_eps": ("diluted_eps",),
            "dividends_per_share": ("cash_dividends_per_share",),
            "diluted_shares": ("weighted_ave_diluted_shares_os",),
            "operating_cash_flow": ("net_cash_from_operating_activities",),
            "investing_cash_flow": ("net_cash_from_investing_activities",),
            "capital_expenditure": ("purchase_of_plant_property_and_equipment",),
        },
        "yfinance": {
            "revenue": ("total_revenue", "operating_revenue", "revenue"),
            "net_income": ("net_income",),
            "gross_profit": ("gross_profit", "total_gross_profit"),
            "operating_income": ("operating_income", "total_operating_income"),
            "interest_expense": ("interest_expense_non_operating", "total_interest_expense"),
            "diluted_eps": ("diluted_earnings_per_share", "diluted_eps"),
            "dividends_per_share": ("cash_dividends_per_share",),
            "diluted_shares": ("weighted_average_diluted_shares_outstanding",
                               "weighted_ave_diluted_shares_os"),
            "operating_cash_flow": ("operating_cash_flow", "net_cash_from_operating_activities"),
            "investing_cash_flow": ("net_cash_from_investing_activities",),
            "capital_expenditure": ("capital_expenditure",
                                    "purchase_of_plant_property_and_equipment"),
        },
    }
    income_fields = {"revenue", "net_income", "gross_profit", "operating_income",
                     "interest_expense", "diluted_eps", "dividends_per_share", "diluted_shares"}
    fields = {
        name: (income_rows if name in income_fields else cash_rows, candidates)
        for name, candidates in candidates_by_source[source].items()
    }
    output = {key: [] for key in fields}
    for name, (rows, candidates) in fields.items():
        for row in rows:
            for key in candidates:
                fact = _fact_value(row, key, source, currency)
                if fact is not None:
                    fact["provider"] = source
                    fact["route"] = ("equity/fundamental/income" if name in income_fields
                                     else "equity/fundamental/cash")
                    output[name].append(fact)
                    break
        output[name].sort(key=lambda fact: (fact["period_end"], fact["fiscal_year"]))
    return output


def _fallback_yfinance_facts(
    facts: dict[str, list[dict]], sec_income: list[dict], sec_cash: list[dict],
    yf_income: list[dict], yf_cash: list[dict], currency: str | None,
) -> tuple[dict[str, list[dict]], list[dict]]:
    anchors = {}
    for row in sec_income + sec_cash:
        year, period_end = _statement_period(row)
        if year is not None and period_end:
            anchors[(year, period_end)] = row
    yf_facts = _annual_facts_from_statements(
        yf_income, yf_cash, currency, source="yfinance"
    )
    fallback_used = []
    for (year, period_end), anchor in anchors.items():
        for name, fyf in yf_facts.items():
            sec_for_year = [fact for fact in facts[name] if fact["fiscal_year"] == year]
            if any(abs((date.fromisoformat(fact["period_end"])
                        - date.fromisoformat(period_end)).days) <= 7
                   for fact in sec_for_year):
                continue
            if sec_for_year:
                continue
            candidate = next((fact for fact in fyf
                              if (fact["fiscal_year"] == year or fact.get("fiscal_year_inferred"))
                              and abs((date.fromisoformat(fact["period_end"])
                                       - date.fromisoformat(period_end)).days) <= 7
                              and fact["unit"] == (anchor.get("reported_currency") or currency or "USD")), None)
            if candidate:
                fallback = dict(candidate)
                fallback["fiscal_year"] = year
                fallback["anchor_period_end"] = period_end
                fallback["source_period_end"] = fallback["period_end"]
                fallback["period_end"] = period_end
                facts[name].append(fallback)
                fallback_used.append(fallback)
    for name in facts:
        facts[name].sort(key=lambda fact: (fact["period_end"], fact["fiscal_year"]))
    return facts, fallback_used


def _v2_criterion(identifier: str, status: str, *, reason: str,
                  value=None, unit=None, periods=None, source=None,
                  source_url=None, reason_category=None) -> dict:
    return {"status": status, "reason_category": reason_category,
            "reason": reason, "value": value, "unit": unit,
            "periods": periods or [], "source": source,
            "source_url": source_url}


def _annual_window(facts: list[dict], count: int) -> list[dict] | None:
    by_year = {}
    for fact in facts:
        year = fact.get("fiscal_year")
        if isinstance(year, int) and (year not in by_year or fact.get("source") == "sec"):
            by_year[year] = fact
    result = [by_year[year] for year in sorted(by_year)[-count:]]
    if len(result) != count:
        return None
    if any(later["fiscal_year"] != earlier["fiscal_year"] + 1
           for earlier, later in zip(result[:-1], result[1:], strict=True)):
        return None
    return result if _comparable_annual_periods(result) else None


def _annual_tail(facts: list[dict], maximum: int, minimum: int = 1) -> list[dict] | None:
    by_year = {}
    for fact in facts:
        year = fact.get("fiscal_year")
        if isinstance(year, int) and (year not in by_year or fact.get("source") == "sec"):
            by_year[year] = fact
    result = [by_year[year] for year in sorted(by_year)[-maximum:]]
    if len(result) < minimum:
        return None
    if any(later["fiscal_year"] != earlier["fiscal_year"] + 1
           for earlier, later in zip(result[:-1], result[1:], strict=True)):
        return None
    return result if _comparable_annual_periods(result) else None


def _v2_period(fact: dict) -> dict:
    period = {"period_start": fact.get("period_start"), "period_end": fact.get("period_end"),
            "fiscal_year": fact["fiscal_year"], "source": fact["source"],
            "provider": fact.get("provider") or fact.get("source"),
            "route": fact.get("route"),
            "source_url": fact.get("source_url"), "value": fact["value"],
            "unit": fact.get("unit"),
            "period_start_inferred": fact.get("period_start_inferred", False)}
    if fact.get("fiscal_year_reconciled"):
        period["source_fiscal_year"] = fact.get("source_fiscal_year")
        period["fiscal_year_reconciled"] = True
    return period


def _v2_cagr(identifier: str, facts: list[dict] | None, threshold: float,
             label: str) -> dict:
    if not facts or facts[0]["value"] <= 0 or facts[-1]["value"] <= 0:
        return _v2_criterion(identifier, "not_counted", reason_category="missing_data",
            reason="Four consecutive positive annual values are required")
    cagr = (facts[-1]["value"] / facts[0]["value"]) ** (1 / 3) - 1
    passes = Decimal(str(facts[-1]["value"])) > Decimal(str(facts[0]["value"])) * (
        Decimal("1") + Decimal(str(threshold))) ** 3
    return _v2_criterion(identifier, "pass" if passes else "fail",
        reason=f"{label} compared with its strict threshold", value=cagr * 100,
        unit="% CAGR", periods=[_v2_period(fact) for fact in facts],
        source=facts[-1]["source"], source_url=facts[-1].get("source_url"))


def _decimal_cagr(start, end):
    with localcontext() as ctx:
        ctx.prec = 60
        return ((Decimal(str(end)) / Decimal(str(start))).ln() / Decimal(3)).exp() - Decimal(1)


def _score_v2_criteria(profile: dict, annual_facts: dict[str, list[dict]],
                       supplemental: dict) -> dict[str, dict]:
    results = {}
    revenue4 = _annual_window(annual_facts.get("revenue", []), 4)
    income4 = _annual_window(annual_facts.get("net_income", []), 4)
    latest_revenue = max(annual_facts.get("revenue", []),
        key=lambda fact: fact["fiscal_year"], default=None)
    latest_net_income = max(annual_facts.get("net_income", []),
        key=lambda fact: fact["fiscal_year"], default=None)
    results["G2"] = _v2_cagr("G2", revenue4, 0.10, "Revenue CAGR >10%")
    results["D5"] = _v2_cagr("D5", revenue4, 0.05, "Revenue CAGR >5%")
    if (latest_net_income and latest_revenue
            and (latest_net_income["fiscal_year"], latest_net_income["period_end"])
                != (latest_revenue["fiscal_year"], latest_revenue["period_end"])):
        results["D6"] = _v2_criterion("D6", "not_counted", reason_category="missing_data",
            reason="Net income is not reported for the latest revenue fiscal year")
    elif latest_net_income and latest_net_income["value"] <= 0:
        results["D6"] = _v2_criterion("D6", "fail",
            reason="Latest annual net income must be positive for D6", value=None,
            periods=[_v2_period(latest_net_income)], source=latest_net_income["source"])
    else:
        results["D6"] = _v2_cagr("D6", income4, 0.05, "Net income CAGR >5%")

    gross3 = _annual_window(annual_facts.get("gross_profit", []), 3)
    revenue_by_year = {fact["fiscal_year"]: fact for fact in annual_facts.get("revenue", [])}
    margins = [(fact["value"] / revenue_by_year[fact["fiscal_year"]]["value"], fact,
                revenue_by_year[fact["fiscal_year"]]) for fact in gross3 or []
               if fact["fiscal_year"] in revenue_by_year
               and fact["period_end"] == revenue_by_year[fact["fiscal_year"]]["period_end"]
               and revenue_by_year[fact["fiscal_year"]]["value"] > 0]
    if (len(margins) == 3 and latest_revenue
            and margins[-1][2]["fiscal_year"] == latest_revenue["fiscal_year"]
            and margins[-1][2]["period_end"] == latest_revenue["period_end"]):
        rising = margins[0][0] < margins[1][0] < margins[2][0]
        results["G9"] = _v2_criterion("G9", "pass" if rising else "fail",
            reason="Gross margin must rise in both consecutive annual comparisons",
            value=[ratio * 100 for ratio, _, _ in margins], unit="% gross margin",
            periods=[{**_v2_period(fact), "inputs": [_v2_period(fact), _v2_period(revenue)]}
                     for _, fact, revenue in margins], source=margins[-1][1]["source"],
            source_url=margins[-1][1].get("source_url"))
    else:
        has_gross = bool(annual_facts.get("gross_profit"))
        results["G9"] = _v2_criterion("G9", "not_counted",
            reason_category="missing_data" if has_gross else "not_applicable",
            reason="Comparable gross margin history is unavailable" if has_gross
                   else "Gross profit is not reported")

    latest = lambda key: max(annual_facts.get(key, []),
        key=lambda fact: fact["fiscal_year"], default=None)
    same_latest_period = lambda fact: bool(fact and latest_revenue
        and fact["fiscal_year"] == latest_revenue["fiscal_year"]
        and fact["period_end"] == latest_revenue["period_end"])
    op_income, interest = latest("operating_income"), latest("interest_expense")
    if (op_income and interest and interest["value"] != 0
            and same_latest_period(op_income) and same_latest_period(interest)
            and op_income["fiscal_year"] == interest["fiscal_year"]
            and op_income["period_end"] == interest["period_end"]):
        coverage = op_income["value"] / abs(interest["value"])
        passes = Decimal(str(op_income["value"])) > Decimal("2") * abs(Decimal(str(interest["value"])))
        results["G11"] = _v2_criterion("G11", "pass" if passes else "fail",
            reason="Operating income divided by interest expense must exceed 2x",
            value=coverage if coverage != float("inf") else None, unit="x",
            periods=[_v2_period(op_income), _v2_period(interest)],
            source=op_income["source"], source_url=op_income.get("source_url"))
    elif (op_income and interest and interest["value"] == 0
          and same_latest_period(op_income) and same_latest_period(interest)):
        results["G11"] = _v2_criterion("G11", "not_counted", reason_category="not_applicable",
            reason="Reported interest expense is zero, so an interest coverage ratio is undefined")
    else:
        results["G11"] = _v2_criterion("G11", "not_counted", reason_category="missing_data",
            reason="Latest annual operating income and interest expense are required")
    investing = latest("investing_cash_flow")
    results["G12"] = (_v2_criterion("G12", "pass" if investing["value"] < 0 else "fail",
        reason="Latest annual net investing cash flow must be negative", value=investing["value"],
        unit=investing.get("unit"), periods=[_v2_period(investing)], source=investing["source"],
        source_url=investing.get("source_url")) if investing and same_latest_period(investing) else
        _v2_criterion("G12", "not_counted", reason_category="missing_data",
            reason="Latest annual net investing cash flow is unavailable"))

    operating_by_year = {fact["fiscal_year"]: fact for fact in annual_facts.get("operating_cash_flow", [])}
    capex_by_year = {fact["fiscal_year"]: fact for fact in annual_facts.get("capital_expenditure", [])}
    fcf = []
    for year in sorted(operating_by_year.keys() & capex_by_year.keys()):
        operating, capex = operating_by_year[year], capex_by_year[year]
        if abs((date.fromisoformat(operating["period_end"])
                - date.fromisoformat(capex["period_end"])).days) <= 7:
            fcf.append({"fiscal_year": year, "period_end": operating["period_end"],
                "period_start": operating.get("period_start"),
                "value": operating["value"] - abs(capex["value"]), "unit": "USD",
                "source": "derived", "source_url": operating.get("source_url"),
                "inputs": [_v2_period(operating), _v2_period(capex)]})
    fcf.sort(key=lambda fact: fact["fiscal_year"])
    annual_facts["free_cash_flow"] = fcf
    fcf4 = _annual_window(fcf, 4)
    latest_dps = latest("dividends_per_share")
    dividends = _dividend_events(supplemental.get("dividends", []))
    price = profile.get("regularMarketPrice")
    quote_date = _as_date(profile.get("regularMarketTime"))
    start = quote_date - timedelta(days=365) if quote_date else None
    ttm = (sum((Decimal(str(event["value"])) for event in dividends
                if event["classification"] == "regular" and start <= event["date"] <= quote_date),
                Decimal(0))
           if quote_date and start else None)
    coverage = supplemental.get("dividend_coverage") or {}
    covered_ttm = bool(quote_date and coverage.get("start_date")
                       and date.fromisoformat(coverage["start_date"]) <= start
                       and coverage.get("end_date")
                       and date.fromisoformat(coverage["end_date"]) >= quote_date)
    nonpayer = bool(latest_dps and same_latest_period(latest_dps)
                    and latest_dps.get("split_status") != "ambiguous"
                    and latest_dps["value"] <= 0 and covered_ttm and ttm == 0)
    if nonpayer:
        for identifier in ("D2", "D10"):
            results[identifier] = _v2_criterion(identifier, "not_counted",
                reason_category="not_applicable",
                reason="No regular dividend in the trailing year and no current fiscal-year DPS")
    if fcf4 and same_latest_period(fcf4[-1]) and not nonpayer:
        changes = [b["value"] - a["value"] for a, b in zip(fcf4[:-1], fcf4[1:], strict=True)]
        status = "pass" if all(change >= 0 for change in changes) else (
            "fail" if all(change < 0 for change in changes) else "not_counted")
        results["D10"] = _v2_criterion("D10", status,
            reason="Four fiscal-year FCF trend must be flat or rising",
            reason_category="mixed_result" if status == "not_counted" else None,
            value=[fact["value"] for fact in fcf4], unit="USD",
            periods=[_v2_period(fact) for fact in fcf4], source="derived",
            source_url=fcf4[-1].get("source_url"))
    else:
        results.setdefault("D10", _v2_criterion("D10", "not_counted",
            reason_category="missing_data", reason="Four comparable annual FCF values are required"))

    dps2 = _annual_window(annual_facts.get("dividends_per_share", []), 2)
    if dps2 and same_latest_period(dps2[-1]) and dps2[0]["value"] > 0 and all(
        fact.get("split_status") != "ambiguous" for fact in dps2
    ):
        growth = dps2[-1]["value"] / dps2[0]["value"] - 1
        passes = Decimal(str(dps2[-1]["value"])) >= Decimal(str(dps2[0]["value"])) * Decimal("1.03")
        results["D3"] = _v2_criterion("D3", "pass" if passes else "fail",
            reason="Annual DPS growth must be at least 3%", value=growth * 100,
            unit="% growth", periods=[_v2_period(fact) for fact in dps2],
            source=dps2[-1]["source"], source_url=dps2[-1].get("source_url"))
    elif nonpayer:
        results["D3"] = _v2_criterion("D3", "fail", reason="Non-payers fail dividend growth", value=0,
            unit="% growth")
    else:
        results["D3"] = _v2_criterion("D3", "not_counted", reason_category="missing_data",
            reason="Two consecutive annual DPS values are required")
    latest_eps = latest("diluted_eps")
    if (not nonpayer and same_latest_period(latest_dps) and same_latest_period(latest_eps)
            and latest_dps["fiscal_year"] == latest_eps["fiscal_year"]
            and latest_dps["period_end"] == latest_eps["period_end"]
            and latest_eps["value"] > 0
            and latest_dps.get("split_status") != "ambiguous"
            and latest_eps.get("split_status") != "ambiguous"):
        payout = latest_dps["value"] / latest_eps["value"]
        passes = Decimal(str(latest_dps["value"])) < Decimal(str(latest_eps["value"])) * Decimal("0.70")
        results["D2"] = _v2_criterion("D2", "pass" if passes else "fail",
            reason="DPS divided by same-year diluted EPS must be below 70%",
            value=payout * 100, unit="%", periods=[_v2_period(latest_dps), _v2_period(latest_eps)],
            source=latest_eps["source"], source_url=latest_eps.get("source_url"))
    elif not nonpayer:
        results["D2"] = _v2_criterion("D2", "not_counted", reason_category="missing_data",
            reason="Same-year DPS and positive diluted EPS with unambiguous split basis are required")

    if nonpayer:
        results["D4"] = _v2_criterion("D4", "fail", reason="Non-payers fail dividend yield", value=0, unit="%")
        results["D7"] = _v2_criterion("D7", "fail", reason="Non-payers fail dividend continuity", value=0)
    elif covered_ttm and ttm is not None and isinstance(price, (int, float)) and price > 0:
        yield_pct = float(ttm / Decimal(str(price)) * Decimal(100))
        results["D4"] = _v2_criterion("D4", "pass" if Decimal(str(ttm)) > Decimal(str(price)) * Decimal("0.03") else "fail",
            reason="Trailing 12-month yield must exceed 3%", value=yield_pct,
            unit="% yield", source="yfinance",
            source_url=f"https://finance.yahoo.com/quote/{profile.get('symbol', '')}/history/",
            periods=[{"period_start": start.isoformat(), "period_end": quote_date.isoformat(),
                      "source": "yfinance", "provider": "yfinance",
                      "route": "equity/fundamental/dividends"}])
    else:
        results["D4"] = _v2_criterion("D4", "not_counted", reason_category="missing_data",
            reason="Dated quote and trailing 12-month dividend history are required")
    dps5 = _annual_window(annual_facts.get("dividends_per_share", []), 5)
    if (dps5 and not nonpayer and same_latest_period(dps5[-1])
            and all(fact.get("split_status") != "ambiguous" for fact in dps5)):
        paid = all(fact["value"] > 0 for fact in dps5)
        results["D7"] = _v2_criterion("D7", "pass" if paid else "fail",
            reason="Dividend must be paid in five consecutive fiscal years",
            value=sum(fact["value"] > 0 for fact in dps5), unit="paid fiscal years",
            periods=[_v2_period(fact) for fact in dps5], source=dps5[-1]["source"],
            source_url=dps5[-1].get("source_url"))
    elif not nonpayer:
        results["D7"] = _v2_criterion("D7", "not_counted", reason_category="missing_data",
            reason="Five consecutive annual DPS records are required")

    cap = profile.get("marketCap")
    if isinstance(cap, (int, float)) and profile.get("currency") == "USD":
        results["D8"] = _v2_criterion("D8", "pass" if cap > 10_000_000_000 else "fail",
            reason="Market capitalization must exceed USD 10 billion", value=cap, unit="USD",
            source="yfinance", source_url=f"https://finance.yahoo.com/quote/{profile['symbol']}/")
    else:
        results["D8"] = _v2_criterion("D8", "not_counted", reason_category="missing_data",
            reason="USD market capitalization is unavailable")

    shares4 = _annual_window(annual_facts.get("diluted_shares", []), 4)
    if (shares4 and revenue4
            and [fact["fiscal_year"] for fact in shares4]
                == [fact["fiscal_year"] for fact in revenue4]
            and same_latest_period(shares4[-1])
            and all(fact.get("split_status") != "ambiguous" for fact in shares4)
            and shares4[0]["value"] > 0 and shares4[-1]["value"] > 0):
        shares_cagr_d = _decimal_cagr(shares4[0]["value"], shares4[-1]["value"])
        shares_cagr = float(shares_cagr_d)
        if shares_cagr_d <= 0:
            status = "pass"
        elif revenue4 and revenue4[0]["value"] > 0 and revenue4[-1]["value"] > 0:
            revenue_cagr_d = _decimal_cagr(revenue4[0]["value"], revenue4[-1]["value"])
            status = "pass" if shares_cagr_d < revenue_cagr_d / Decimal(2) - Decimal("1e-40") else "fail"
        else:
            status = "not_counted"
        for identifier in ("D12", "G16"):
            results[identifier] = _v2_criterion(identifier, status,
                reason="Diluted-share CAGR must be nonpositive or below half revenue CAGR",
                reason_category="missing_data" if status == "not_counted" else None,
                value=shares_cagr * 100, unit="% diluted-share CAGR",
                periods=[_v2_period(fact) for fact in shares4], source=shares4[-1]["source"],
                source_url=shares4[-1].get("source_url"))
    else:
        for identifier in ("D12", "G16"):
            results[identifier] = _v2_criterion(identifier, "not_counted",
                reason_category="missing_data", reason="Four consecutive diluted-share and revenue years are required")

    historical = _v2_pe_history(annual_facts.get("diluted_eps", []),
        supplemental.get("historical_prices", []), price, profile.get("regularMarketTime"),
        annual_anchor=latest_revenue)
    if historical and historical[0] is not None:
        current_pe, median_pe, periods = historical
        results["D11"] = _v2_criterion("D11", "pass" if current_pe <= median_pe else "fail",
            reason="Current P/E must be at or below the stock's five-year median", value=current_pe,
            unit="P/E", periods=periods, source="yfinance")
    else:
        results["D11"] = _v2_criterion("D11", "not_counted",
            reason_category="missing_data", reason="Positive FY0 EPS and a dated quote are required for current P/E")
    latest_eps = latest("diluted_eps")
    if historical and historical[0] is not None:
        current_pe, median_pe, periods = historical
        results["G6"] = _v2_criterion("G6", "pass" if current_pe <= median_pe else "fail",
            reason="Current P/E must be at or below the stock's five-year median", value=current_pe,
            unit="P/E", periods=periods, source="yfinance")
    elif latest_eps and latest_eps["value"] <= 0 and same_latest_period(latest_eps):
        ps_history = _v2_ps_history(annual_facts.get("revenue", []),
            supplemental.get("historical_market_cap", []), profile.get("marketCap"),
            profile.get("currency"), supplemental.get("splits", []),
            supplemental.get("split_coverage"), profile.get("regularMarketTime"),
            latest_revenue.get("period_end") if latest_revenue else None)
        if ps_history:
            current_ps, median_ps, periods = ps_history
            results["G6"] = _v2_criterion("G6", "pass" if current_ps <= median_ps else "fail",
                reason="Current P/S must be at or below the stock's five-year median",
                value=current_ps, unit="P/S", periods=periods, source="yfinance")
        else:
            results["G6"] = _v2_criterion("G6", "not_counted", reason_category="missing_data",
                reason="At least three dated fiscal-year-end P/S observations are required")
    else:
        results["G6"] = _v2_criterion("G6", "not_counted", reason_category="missing_data",
            reason="Current P/E is unavailable and the FY0 EPS does not allow a P/S fallback")
    revenue_forecasts, eps_forecasts = _anchored_forecasts(
        annual_facts.get("revenue", []), supplemental.get("revenue_estimates", []),
        supplemental.get("earnings_estimates", []), profile.get("_snapshot_date"))
    results["G3"] = _v2_revenue_forecast(annual_facts.get("revenue", []), revenue_forecasts)
    results["G19"] = _v2_implied_upside(eps_forecasts,
        historical[1] if historical else None, price,
        profile.get("regularMarketTime"), latest_revenue.get("period_end") if latest_revenue else None)
    return results


def _v2_pe_history(eps_facts, price_rows, current_price, quote_time, annual_anchor=None):
    eps5 = []
    closes = _historical_closes(price_rows)
    if annual_anchor:
        by_year = {}
        for fact in eps_facts:
            year = fact.get("fiscal_year")
            if (type(year) is int and annual_anchor["fiscal_year"] - 4 <= year <= annual_anchor["fiscal_year"]
                    and (year not in by_year or fact.get("source") == "sec")):
                by_year[year] = fact
        eps5 = [by_year[year] for year in sorted(by_year)]
    else:
        eps5 = _annual_tail(eps_facts, 5, 3) or []
    if not eps5:
        return None
    samples = []
    for fact in eps5:
        if fact["value"] <= 0 or fact.get("split_status") == "ambiguous":
            continue
        end = date.fromisoformat(fact["period_end"])
        days = [day for day in closes if 0 <= (end - day).days <= 7]
        if days:
            market_day = min(days, key=lambda day: abs((day - end).days))
            samples.append((closes[market_day] / fact["value"], fact, market_day))
    if len(samples) < 3:
        return None
    p_es = sorted(item[0] for item in samples)
    middle = len(p_es) // 2
    median = p_es[middle] if len(p_es) % 2 else (p_es[middle - 1] + p_es[middle]) / 2
    fy0_eps = next((fact for fact in eps5 if annual_anchor
        and fact["fiscal_year"] == annual_anchor["fiscal_year"]
        and fact["period_end"] == annual_anchor["period_end"]
        and fact["value"] > 0 and fact.get("split_status") != "ambiguous"), None)
    quote_date = _as_date(quote_time)
    current = (current_price / fy0_eps["value"]
               if fy0_eps and quote_date and isinstance(current_price, (int, float))
               and current_price > 0 and annual_anchor
               and quote_date >= date.fromisoformat(annual_anchor["period_end"]) else None)
    periods = [{"period_end": day.isoformat(), "fiscal_year": fact["fiscal_year"],
                "historical_pe": pe, "source": fact["source"],
                "source_url": fact.get("source_url")} for pe, fact, day in samples]
    if current is not None:
        periods.append({"period_end": quote_time, "current_pe": current, "median_pe": median})
    return current, median, periods


def _v2_ps_history(revenue_facts, market_cap_rows, current_market_cap,
                   current_currency="USD", splits=None, split_coverage=None,
                   quote_time=None, latest_period_end=None):
    quote_date, actual_date = _as_date(quote_time), _as_date(latest_period_end)
    if (split_coverage != "complete_history" or not quote_date or not actual_date
            or quote_date < actual_date):
        return None
    from tradingagents.stock_profile_splits import _split_events
    split_events = _split_events(splits or [])
    latest_split_date = split_events[-1]["date"] if split_events else None
    latest_revenue = max(revenue_facts, key=lambda fact: fact.get("fiscal_year", 0), default=None)
    if not latest_revenue:
        return None
    floor_year = latest_revenue["fiscal_year"] - 4
    by_year = {}
    for fact in revenue_facts:
        year = fact.get("fiscal_year")
        if (type(year) is int and floor_year <= year <= latest_revenue["fiscal_year"]
                and (year not in by_year or fact.get("source") == "sec")):
            by_year[year] = fact
    revenues = [by_year[year] for year in sorted(by_year)]
    if (not revenues or revenues[-1]["value"] <= 0 or current_currency != "USD"
            or not isinstance(current_market_cap, (int, float)) or current_market_cap <= 0):
        return None
    samples = []
    for fact in revenues:
        if fact["value"] <= 0:
            continue
        end = date.fromisoformat(fact["period_end"])
        matching = []
        for row in market_cap_rows:
            day = _as_date(row.get("date") or row.get("period_ending"))
            value = _first_value(row, "market_cap", "marketCap", "value")
            if (day and 0 <= (end - day).days <= 7
                    and (latest_split_date is None or day >= latest_split_date)
                    and row.get("currency") in (None, "USD")
                    and isinstance(value, (int, float)) and value > 0):
                matching.append((day, value))
        if matching:
            day, value = max(matching, key=lambda item: item[0])
            samples.append((value / fact["value"], fact, day))
    if len(samples) < 3:
        return None
    values = sorted(item[0] for item in samples)
    middle = len(values) // 2
    median = values[middle] if len(values) % 2 else (values[middle - 1] + values[middle]) / 2
    current = current_market_cap / revenues[-1]["value"]
    periods = [{"period_end": day.isoformat(), "fiscal_year": fact["fiscal_year"],
                "historical_ps": ratio, "source": fact["source"],
                "source_url": fact.get("source_url")} for ratio, fact, day in samples]
    periods.append({"current_ps": current, "median_ps": median})
    return current, median, periods


def _v2_revenue_forecast(facts, estimates):
    actual = _annual_window(facts, 1)
    if not actual:
        return _v2_criterion("G3", "not_counted", reason_category="missing_data",
            reason="Latest annual revenue is unavailable")
    estimate = next((row for row in estimates if row.get("horizon_years") == 2), None)
    horizon = estimate.get("horizon_years") if estimate else None
    forecast = estimate.get("value") if estimate else None
    if not isinstance(forecast, (int, float)) or forecast <= 0 or actual[-1]["value"] <= 0:
        return _v2_criterion("G3", "not_counted", reason_category="missing_data",
            reason="Currency-matched annual revenue forecast is unavailable")
    cagr = (forecast / actual[-1]["value"]) ** (1 / horizon) - 1
    passes = Decimal(str(forecast)) > Decimal(str(actual[-1]["value"])) * Decimal("1.10") ** horizon
    return _v2_criterion("G3", "pass" if passes else "fail",
        reason="Two-year forecast revenue CAGR must exceed 10%", value=cagr * 100,
        unit="% CAGR", periods=[_v2_period(actual[-1]), estimate],
        source="yfinance")


def _anchored_forecasts(revenue_facts, revenue_rows, eps_rows, as_of):
    actual = max(revenue_facts, key=lambda fact: fact["fiscal_year"], default=None)
    if actual is None or not isinstance(actual.get("fiscal_year"), int):
        return [], []
    if as_of is None:
        as_of = datetime.now(UTC).date()
    revenue_estimates = anchor_annual_estimates(
        revenue_rows, actual["fiscal_year"], actual["period_end"], as_of=as_of,
        year_ago_field="year_ago_revenue", actual_value=actual["value"])
    anchors = {row.get("period"): row for row in revenue_estimates if row.get("period")}
    eps_estimates = anchor_annual_estimates(
        eps_rows, actual["fiscal_year"], actual["period_end"], as_of=as_of,
        relative_anchors=anchors)
    return revenue_estimates, eps_estimates


def _v2_implied_upside(estimates, median_pe, current_price, quote_time=None,
                       latest_period_end=None):
    estimate = max(estimates, key=lambda row: row.get("fiscal_year", 0), default=None)
    eps = estimate.get("value") if estimate else None
    quote_date, actual_date = _as_date(quote_time), _as_date(latest_period_end)
    if (not isinstance(median_pe, (int, float)) or not isinstance(current_price, (int, float))
            or current_price <= 0 or not isinstance(eps, (int, float)) or eps <= 0
            or not quote_date or not actual_date or quote_date < actual_date):
        return _v2_criterion("G19", "not_counted", reason_category="missing_data",
            reason="Historical median P/E, positive annual EPS estimate, and quote are required")
    upside = median_pe * eps / current_price - 1
    passes = Decimal(str(median_pe)) * Decimal(str(eps)) > Decimal(str(current_price)) * Decimal("1.15")
    return _v2_criterion("G19", "pass" if passes else "fail",
        reason="Own five-year median P/E times furthest annual EPS estimate must exceed 15% upside",
        value=upside * 100, unit="% implied upside", source="yfinance",
        periods=[{"median_pe": median_pe, "forecast_eps": eps,
                  "estimate_period": estimate.get("period"),
                  "fiscal_year": estimate.get("fiscal_year"),
                  "period_end": estimate.get("period_end"),
                  "forecast_basis": estimate.get("basis"),
                  "current_price": current_price}])


def _empty_v2_criteria(eligible: bool = True):
    return _score_v2({}, eligible)


def _build_profile_v2(ticker: str) -> dict:
    symbol = ticker.strip().upper().replace(".", "-")
    profile_data, profile_provider = openbb.equity_profile(symbol)
    quote_data, quote_provider = openbb.equity_quote(symbol)
    profile = _normalize_openbb_profile(profile_data, quote_data)
    if (not isinstance(profile, dict) or not isinstance(profile.get("symbol"), str)
            or profile["symbol"].upper() != symbol
            or not isinstance(profile.get("quoteType"), str) or not profile["quoteType"]):
        raise ValueError("OpenBB returned an invalid company profile")
    now = datetime.now(UTC)
    refreshed_at = now.isoformat()
    profile["_snapshot_date"] = now.date().isoformat()
    quote_time = profile.get("regularMarketTime")
    if isinstance(quote_time, str):
        try:
            profile["regularMarketTime"] = datetime.fromisoformat(
                quote_time.replace("Z", "+00:00")
            ).isoformat()
        except ValueError:
            profile["regularMarketTime"] = None
    status = "scored"
    status_reason = ""
    eligible = True
    cik = None
    multi_class = False
    mapped_symbol = None
    facts: dict[str, list[dict]] = {}
    supplemental = {}
    income_rows: list[dict] = []
    cash_rows: list[dict] = []
    sources = [{
        "name": "Company profile and quote",
        "provider": quote_provider or profile_provider,
        "as_of": profile.get("regularMarketTime"),
        "fields": ["company identity", "quote price", "market capitalization"],
    }]
    if profile["quoteType"] != "EQUITY":
        status = "out_of_scope"
        status_reason = f"{profile['quoteType']} instruments are outside the equity screen"
        eligible = False
    else:
        cik, sec_provider = openbb.sec_cik(symbol)
        if symbol in _KNOWN_BAD_CIK_MAP_TICKERS:
            cik = None
        income_rows, income_provider = _optional_openbb(
            lambda: openbb.sec_statements(symbol, "income")
        )
        cash_rows, cash_provider = _optional_openbb(
            lambda: openbb.sec_statements(symbol, "cash")
        )
        _validate_openbb_symbols(income_rows, symbol, "SEC income statements")
        _validate_openbb_symbols(cash_rows, symbol, "SEC cash statements")
        income_rows = _reconcile_annual_statement_rows(income_rows)
        cash_rows = _reconcile_annual_statement_rows(cash_rows)
        statement_rows = income_rows + cash_rows
        currencies = {row.get("reported_currency") for row in statement_rows
                      if isinstance(row.get("reported_currency"), str)}
        if not statement_rows:
            status, status_reason, eligible = (
                "insufficient_data", "No SEC annual statements were returned", False
            )
        elif currencies != {"USD"}:
            currency_names = ", ".join(sorted(currencies)) or "unreported"
            status, status_reason, eligible = (
                "insufficient_data", f"SEC statements use {currency_names}; only USD scoring is supported", False
            )
        else:
            if cik:
                mapped_symbol, _ = _optional_openbb(lambda: openbb.sec_symbol_map(cik))
                known_multi_class_cik = cik.zfill(10) in _KNOWN_MULTI_CLASS_CIKS
                if mapped_symbol and mapped_symbol != symbol and not known_multi_class_cik:
                    cik = None
                else:
                    multi_class = known_multi_class_cik
            yfinance_income, yf_income_provider = _optional_openbb(
                lambda: openbb.yfinance_statements(symbol, "income")
            )
            yfinance_cash, yf_cash_provider = _optional_openbb(
                lambda: openbb.yfinance_statements(symbol, "cash")
            )
            _validate_openbb_symbols(yfinance_income, symbol, "yfinance income statements")
            _validate_openbb_symbols(yfinance_cash, symbol, "yfinance cash statements")
            facts = _annual_facts_from_statements(income_rows, cash_rows, "USD")
            facts, fallback = _fallback_yfinance_facts(
                facts, income_rows, cash_rows, yfinance_income, yfinance_cash, "USD"
            )
            fiscal_ends = {}
            for row in income_rows + cash_rows:
                year, period_end = _statement_period(row)
                if year is not None and period_end:
                    fiscal_ends[year] = period_end
            for metric_facts in facts.values():
                for fact in metric_facts:
                    year = fact["fiscal_year"]
                    previous_end = fiscal_ends.get(year - 1)
                    if previous_end and fact.get("period_start_inferred"):
                        fact.pop("period_start", None)
                        fact.pop("period_start_inferred", None)
                    if not fact.get("period_start") and previous_end:
                        fact["period_start"] = (
                            date.fromisoformat(previous_end) + timedelta(days=1)
                        ).isoformat()
                        fact["period_start_inferred"] = True
            for metric_facts in facts.values():
                for fact in metric_facts:
                    fact["source_url"] = (
                        f"https://www.sec.gov/edgar/search/#/q={symbol}"
                        if fact["source"] == "sec"
                        else f"https://finance.yahoo.com/quote/{symbol}/financials/"
                    )
            sources.append({
                "name": "Annual statements",
                "provider": sec_provider or income_provider or cash_provider,
                "route": "equity/fundamental/income and equity/fundamental/cash",
                "mode": "pit_mode=true",
                "note": f"{len(fallback)} values filled by yfinance within seven days of fiscal period end",
            })
            if mapped_symbol:
                sources.append({
                    "name": "SEC symbol map",
                    "provider": sec_provider or "sec",
                    "note": "The route returns one symbol per CIK and cannot enumerate all share classes",
                })
            if fallback:
                sources.append({
                    "name": "Yfinance statement fallback",
                    "provider": yf_income_provider or yf_cash_provider,
                    "route": "equity/fundamental/income and equity/fundamental/cash",
                    "note": f"Filled {len(fallback)} values aligned to SEC fiscal-year period ends",
                })
            today = now.date()
            dividend_start = today - timedelta(days=7 * 366)
            history_start = today - timedelta(days=6 * 366)
            dividends, dividend_provider = _optional_openbb(lambda: openbb.equity_dividends(
                symbol, dividend_start.isoformat(), today.isoformat()))
            splits, split_provider = _optional_openbb(
                lambda: openbb.equity_historical_splits(symbol))
            prices, price_provider = _optional_openbb(lambda: openbb.equity_historical_prices(
                symbol, history_start.isoformat(), today.isoformat()))
            market_cap_history, market_cap_history_provider = _optional_openbb(
                lambda: openbb.equity_historical_market_cap(
                    symbol, history_start.isoformat(), today.isoformat()))
            revenue_estimates, revenue_provider = _optional_openbb(
                lambda: openbb.equity_revenue_estimates(symbol))
            earnings_estimates, earnings_provider = _optional_openbb(
                lambda: openbb.equity_eps_estimates(symbol))
            for label, rows in (("dividends", dividends), ("splits", splits),
                                ("historical prices", prices),
                                ("historical market cap", market_cap_history),
                                ("revenue estimates", revenue_estimates),
                                ("EPS estimates", earnings_estimates)):
                _validate_openbb_symbols(rows, symbol, label)
            if not profile.get("regularMarketTime"):
                latest_bar = _latest_historical_price(prices, today, now=now)
                if latest_bar:
                    profile["regularMarketPrice"] = latest_bar["close"]
                    profile["regularMarketTime"] = latest_bar["date"].isoformat()
                    profile["_quote_price_basis"] = "daily_close"
            supplemental = {
                "dividends": dividends,
                "dividend_coverage": ({"start_date": dividend_start.isoformat(),
                                       "end_date": today.isoformat()}
                                      if dividend_provider in {"yfinance", "sec"} else None),
                "splits": splits,
                "split_coverage": "complete_history" if split_provider else None,
                "historical_prices": prices,
                "historical_market_cap": market_cap_history,
                "revenue_estimates": revenue_estimates,
                "earnings_estimates": earnings_estimates,
            }
            from tradingagents.stock_profile_splits import _split_adjust
            facts = _split_adjust(facts, splits)
            if not split_provider:
                for name in ("diluted_eps", "diluted_shares", "dividends_per_share"):
                    for fact in facts.get(name, []):
                        if fact.get("source") == "sec":
                            fact["split_status"] = "ambiguous"
                            fact["split_factor"] = None
                            fact["split_reason"] = "Split history provider did not confirm available history"
            annual_dps_years = {fact["fiscal_year"]
                                for fact in facts["dividends_per_share"]}
            dividend_events = _dividend_events(dividends)
            for period in facts["revenue"]:
                if (period["fiscal_year"] in annual_dps_years
                        or not period.get("period_start")):
                    continue
                if not supplemental["dividend_coverage"]:
                    continue
                amount = _dividends_in_period(dividend_events, period,
                                               supplemental["dividend_coverage"])
                if amount is not None:
                    facts["dividends_per_share"].append({
                        "value": amount,
                        "unit": "USD",
                        "fiscal_year": period["fiscal_year"],
                        "fiscal_period": "FY",
                        "period_start": period["period_start"],
                        "period_end": period["period_end"],
                        "source": "yfinance",
                        "provider": "yfinance",
                        "route": "equity/fundamental/dividends",
                        "source_url": f"https://finance.yahoo.com/quote/{symbol}/history/",
                        "period_start_inferred": period.get("period_start_inferred", False),
                        "split_factor": 1.0,
                        "split_status": "already_adjusted",
                    })
            facts["dividends_per_share"].sort(key=lambda fact: fact["fiscal_year"])
            for name, provider, route in (
                ("Historical dividends", dividend_provider, "equity/fundamental/dividends"),
                ("Historical splits", split_provider, "equity/fundamental/historical_splits"),
                ("Historical prices", price_provider, "equity/price/historical"),
                ("Historical market capitalization", market_cap_history_provider,
                 "equity/historical_market_cap"),
                ("Revenue estimates", revenue_provider, "yfinance/estimates/revenue"),
                ("EPS estimates", earnings_provider, "yfinance/estimates/earnings"),
            ):
                if provider:
                    sources.append({"name": name, "provider": provider, "route": route})
            providers = {"sec": sec_provider or income_provider or cash_provider,
                         "equity": quote_provider or profile_provider}
            results = _score_v2_criteria(profile, facts, supplemental)
    if not eligible:
        results = {}
    scores = _score_v2(results, eligible)
    if not eligible:
        facts = {key: [] for key in (
            "revenue", "net_income", "gross_profit", "operating_cash_flow",
            "investing_cash_flow", "capital_expenditure", "operating_income",
            "interest_expense", "diluted_eps", "dividends_per_share", "diluted_shares",
        )}
    facts.setdefault("free_cash_flow", [])
    return {
        "schema_version": 2,
        "ticker": symbol,
        "refreshed_at": refreshed_at,
        "status": status,
        "status_reason": status_reason,
        "company": {
            "name": profile.get("longName") or profile.get("shortName") or symbol,
            "exchange": profile.get("exchange"),
            "currency": profile.get("currency"),
            "quote_type": profile.get("quoteType"),
            "eligible": eligible,
            "scope_message": status_reason,
            "multi_class": multi_class,
            "cik": cik,
        },
        "quote": {
            "price": profile.get("regularMarketPrice"),
            "currency": profile.get("currency"),
            "as_of": profile.get("regularMarketTime"),
            "price_basis": profile.get("_quote_price_basis", "provider_quote"),
        },
        "metrics": {
            "market_cap": ({
                "value": profile["marketCap"],
                "currency": profile.get("currency"),
                "as_of": profile.get("regularMarketTime"),
                "source": "yfinance",
                "source_url": f"https://finance.yahoo.com/quote/{symbol}/",
            } if isinstance(profile.get("marketCap"), (int, float)) else None),
            "revenue_cagr_3y": (
                results["D5"]["value"] / 100
                if results.get("D5", {}).get("value") is not None else None
            ),
        },
        "annual_facts": facts,
        "scores": scores,
        "sources": sources,
    }


def build_profile(ticker: str) -> dict:
    """Fetch one profile through OpenBB within one shared job deadline."""
    with openbb.job_deadline():
        return _build_profile_v2(ticker)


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




def _optional_openbb(call) -> tuple[list[dict], str | None]:
    try:
        return call()
    except openbb.OpenBBUnavailableError:
        raise
    except openbb.OpenBBProviderError:
        raise
    except openbb.OpenBBError:
        return [], None








def _validate_openbb_symbols(rows: list[dict], symbol: str, label: str) -> None:
    for row in rows:
        row_symbol = row.get("symbol")
        if row_symbol and str(row_symbol).upper() != symbol.upper():
            raise openbb.OpenBBError(f"OpenBB returned {label} for a different ticker")








_UNLABELED_DIVIDEND_RULE = (
    "The provider does not label dividends; each dividend is counted as regular "
    "unless the provider marks it special."
)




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
    return float(sum((Decimal(str(event["value"])) for event in period_events
                      if event["classification"] == "regular"), Decimal(0)))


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




def _as_date(value) -> date | None:
    if isinstance(value, datetime):
        return value.date()
    if not isinstance(value, str):
        return None
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00")).date()
    except ValueError:
        return None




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
