"""Company statements as they were filed, from SEC EDGAR.

Every other fundamentals vendor serves a period's current value and cuts the
statement at the fiscal period end. That is two claims a run should not make: a
period that has ended is not public until the company files, weeks later, and a
figure that was later restated is not what investors saw at the time.

EDGAR reports every fact with the date it was filed, so a run dated ``as_of_date``
serves exactly what was on file by then, restatements included at the vintage
that was current: Apple's 2008 total assets read 39.6B until the 2010 amendment
restated them to 36.2B.

Access needs no key or account, only a User-Agent identifying the caller, which
SEC requires and refuses requests without. US filers only: anything absent from
EDGAR's ticker map falls through to the next configured vendor.
"""

from __future__ import annotations

import json
import logging
import math
import os
import time
from datetime import date, datetime
from decimal import Decimal
from html.parser import HTMLParser
from pathlib import Path

import requests

from tradingagents import __version__
from tradingagents.dataflows.config import get_config
from tradingagents.dataflows.errors import NoMarketDataError, VendorUnavailableError
from tradingagents.dataflows.files import replace_file

logger = logging.getLogger(__name__)

_TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
_FACTS_URL = "https://data.sec.gov/api/xbrl/companyfacts/CIK{cik}.json"
_SUBMISSIONS_URL = "https://data.sec.gov/submissions/CIK{cik}.json"

# A filing history only changes when something new is filed, so one fetch per
# company per day serves every date a run asks about.
_CACHE_TTL_SECONDS = 24 * 60 * 60

# Line items, each with the tags filers use for it, best first. First match wins
# and values are never summed across tags: a company reporting revenue under two
# tags would otherwise be counted twice.
_STATEMENTS: dict[str, list[tuple[str, tuple[str, ...]]]] = {
    "balance_sheet": [
        ("Total Assets", ("Assets",)),
        ("Current Assets", ("AssetsCurrent",)),
        ("Cash and Equivalents", ("CashAndCashEquivalentsAtCarryingValue",)),
        ("Total Liabilities", ("Liabilities",)),
        ("Current Liabilities", ("LiabilitiesCurrent",)),
        ("Stockholders Equity", ("StockholdersEquity",
                                 "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest")),
    ],
    "income_statement": [
        ("Revenue", ("RevenueFromContractWithCustomerExcludingAssessedTax", "Revenues",
                     "SalesRevenueNet")),
        ("Cost of Revenue", ("CostOfRevenue", "CostOfGoodsAndServicesSold")),
        ("Gross Profit", ("GrossProfit",)),
        ("Operating Income", ("OperatingIncomeLoss",)),
        ("Net Income", ("NetIncomeLoss",)),
        ("Diluted EPS", ("EarningsPerShareDiluted",)),
    ],
    "cashflow": [
        ("Operating Cash Flow", ("NetCashProvidedByUsedInOperatingActivities",
                                 "NetCashProvidedByUsedInOperatingActivitiesContinuingOperations")),
        ("Investing Cash Flow", ("NetCashProvidedByUsedInInvestingActivities",)),
        ("Financing Cash Flow", ("NetCashProvidedByUsedInFinancingActivities",)),
        ("Capital Expenditure", ("PaymentsToAcquirePropertyPlantAndEquipment",
                                 "PaymentsToAcquireProductiveAssets")),
    ],
}

# A statement's figures cover a span: a quarter is about 90 days, a year about
# 365. One filing reports both the quarter and the year to date under the same
# end date, so a match on the end date alone can report half a year as a quarter.
_SPANS = {"quarterly": (60, 115), "annual": (300, 400)}

# A 10-Q's cash flows are often filed only year to date. A quarterly table takes
# the quarter where filed, else the span to date, named in the column; it never
# subtracts one filing from another, which would give a figure no filing states.
_YEAR_TO_DATE = ((150, 200, 6), (240, 290, 9))

# A fiscal year is a period an annual report covers. A 10-Q balance has no span
# to reject, and some filers' 10-Qs report twelve-month totals that pass the span
# check, so either would read as a fiscal year. The value is still the latest
# filing of any form: a recast after a split or spin-off counts from its filing.
_ANNUAL_FORMS = ("10-K", "20-F", "40-F")


def _user_agent() -> str:
    """Who SEC sees. No account or key exists; callers identify themselves.

    www.sec.gov, which serves the ticker map, refuses a User-Agent carrying no
    contact address: a client name alone or with a project URL gets 403, one
    with an address gets 200. So the default carries a placeholder address and
    the package version. Set SEC_EDGAR_USER_AGENT to your own name and address
    so SEC can reach you about your traffic rather than the project.
    """
    configured = os.getenv("SEC_EDGAR_USER_AGENT", "").strip()
    return configured or f"TradingAgents/{__version__} (contact@example.com)"




def _fetch_json(url: str) -> dict:
    """Read a public EDGAR document, respecting SEC's identification rule."""
    try:
        response = requests.get(url, headers={"User-Agent": _user_agent()}, timeout=30)
        response.raise_for_status()
        return response.json()
    except requests.RequestException as exc:
        status = getattr(getattr(exc, "response", None), "status_code", None)
        # Every failure here is "this vendor cannot serve it now", so the router
        # moves on instead of seeing a transport exception it has no rule for.
        raise VendorUnavailableError(f"SEC EDGAR request failed ({status or type(exc).__name__})") from exc
    except ValueError as exc:
        raise VendorUnavailableError("SEC EDGAR returned an unreadable response") from exc


def _fetch_text(url: str) -> str:
    try:
        response = requests.get(url, headers={"User-Agent": _user_agent()}, timeout=30)
        response.raise_for_status()
        return response.text
    except requests.RequestException as exc:
        status = getattr(getattr(exc, "response", None), "status_code", None)
        raise VendorUnavailableError(f"SEC EDGAR request failed ({status or type(exc).__name__})") from exc


def _cached_text(url: str, name: str, validator=None) -> str:
    path = Path(get_config()["data_cache_dir"]) / "sec_edgar" / name
    if path.exists() and time.time() - path.stat().st_mtime < _CACHE_TTL_SECONDS:
        try:
            content = path.read_text(encoding="utf-8")
            if validator is None or validator(content):
                return content
        except OSError:
            pass
    content = _fetch_text(url)
    if validator is not None and not validator(content):
        raise VendorUnavailableError("SEC EDGAR returned an incomplete filing document")
    path.parent.mkdir(parents=True, exist_ok=True)
    replace_file(path, lambda temp: Path(temp).write_text(content, encoding="utf-8"))
    return content


def _cached_json(url: str, name: str, validator=None) -> dict:
    path = Path(get_config()["data_cache_dir"]) / "sec_edgar" / name
    if path.exists() and time.time() - path.stat().st_mtime < _CACHE_TTL_SECONDS:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if validator is None or validator(data):
                return data
        except ValueError:
            pass  # a truncated file is a miss, not a failure
    data = _fetch_json(url)
    if validator is not None and not validator(data):
        raise VendorUnavailableError("SEC EDGAR returned incomplete company submissions")
    path.parent.mkdir(parents=True, exist_ok=True)
    replace_file(path, lambda temp: Path(temp).write_text(json.dumps(data), encoding="utf-8"))
    return data


def cik_for(ticker: str) -> str | None:
    """The filer's CIK, or None when the ticker is not a US filer."""
    table = _cached_json(_TICKERS_URL, "company_tickers.json")
    wanted = ticker.strip().upper()
    for entry in table.values():
        if entry.get("ticker", "").upper() == wanted:
            return f"{int(entry['cik_str']):010d}"
    return None


_PROFILE_FACTS = {
    "revenue": ("RevenueFromContractWithCustomerExcludingAssessedTax", "Revenues",
                "SalesRevenueNet"),
    "net_income": ("NetIncomeLoss",),
    "gross_profit": ("GrossProfit",),
    "operating_cash_flow": (
        "NetCashProvidedByUsedInOperatingActivities",
    ),
    "investing_cash_flow": ("NetCashProvidedByUsedInInvestingActivities",),
    "capital_expenditure": ("PaymentsToAcquirePropertyPlantAndEquipment",),
}


def get_annual_facts(ticker: str, as_of_date: str | None = None) -> dict[str, list[dict]]:
    """Return unscaled annual company facts with their filing provenance.

    The same CIK map, cache, annual forms, filing cutoff and amendment ordering
    used by the statement adapter apply here. Facts from different units are
    retained as separate observations so consumers can reject incomparable data.
    """
    cutoff = as_of_date or datetime.now().strftime("%Y-%m-%d")
    cik = cik_for(ticker)
    if cik is None:
        raise NoMarketDataError(ticker, ticker, "not a US SEC filer")
    document = _cached_json(_FACTS_URL.format(cik=cik), f"CIK{cik}.json")
    us_gaap = (document.get("facts") or {}).get("us-gaap")
    if not us_gaap:
        raise NoMarketDataError(ticker, ticker, "US filer with no us-gaap facts")

    output = {}
    for label, tags in _PROFILE_FACTS.items():
        by_period: dict[tuple[str, str], dict] = {}
        selected_tags = {}
        for tag in tags:
            for unit, observations in ((us_gaap.get(tag) or {}).get("units") or {}).items():
                for item in observations:
                    if item.get("filed", "") > cutoff or not item.get("filed"):
                        continue
                    if not item.get("form", "").startswith(_ANNUAL_FORMS):
                        continue
                    if _span_index(item, (_SPANS["annual"],)) is None:
                        continue
                    period = item.get("end")
                    if not period:
                        continue
                    key = (period, unit)
                    previous = by_period.get(key)
                    if (previous is None or selected_tags[key] == tag
                            and item["filed"] >= previous["filed"]):
                        selected_tags[key] = tag
                        by_period[key] = {
                            "value": item["val"],
                            "unit": unit,
                            "period_start": item.get("start"),
                            "period_end": period,
                            "filed": item["filed"],
                            "accession": item.get("accn"),
                            "source_url": _filing_url(cik, item.get("accn")),
                            "form": item.get("form"),
                            "fiscal_year": item.get("fy"),
                            "fiscal_period": item.get("fp"),
                        }
        output[label] = sorted(by_period.values(), key=lambda fact: (fact["period_end"], fact["unit"]))
    return output


_US_JURISDICTIONS = {
    "AL", "AK", "AZ", "AR", "CA", "CO", "CT", "DE", "DC", "FL", "GA", "HI", "ID",
    "IL", "IN", "IA", "KS", "KY", "LA", "ME", "MD", "MA", "MI", "MN", "MS", "MO",
    "MT", "NE", "NV", "NH", "NJ", "NM", "NY", "NC", "ND", "OH", "OK", "OR", "PA",
    "RI", "SC", "SD", "TN", "TX", "UT", "VT", "VA", "WA", "WV", "WI", "WY", "PR",
    "GU", "VI", "AS", "MP", "US",
}


def _valid_submissions(data: dict) -> bool:
    if not isinstance(data, dict):
        return False
    filings = data.get("filings")
    if not isinstance(filings, dict):
        return False
    recent = filings.get("recent")
    if (not isinstance(data.get("name"), str)
            or not isinstance(data.get("stateOfIncorporation"), str)
            or not isinstance(data.get("tickers"), list)
            or not isinstance(data.get("exchanges"), list)
            or not isinstance(recent, dict)):
        return False
    fields = ("form", "filingDate", "reportDate", "accessionNumber", "primaryDocument")
    arrays = [recent.get(field) for field in fields]
    return (
        all(isinstance(values, list) for values in arrays)
        and len({len(values) for values in arrays}) == 1
        and all(isinstance(value, str) for values in arrays for value in values)
        and all(isinstance(value, str) for value in data["tickers"] + data["exchanges"])
    )


def _valid_ticker_map(data: dict) -> bool:
    if not isinstance(data, dict) or not data:
        return False
    for entry in data.values():
        if not isinstance(entry, dict):
            return False
        try:
            cik = int(entry.get("cik_str"))
        except (TypeError, ValueError):
            return False
        if (cik <= 0 or not isinstance(entry.get("ticker"), str) or not entry["ticker"].strip()
                or not isinstance(entry.get("title"), str) or not entry["title"].strip()):
            return False
    return True


def _supported_sec_exchange(exchange: str) -> bool:
    value = exchange.lower()
    return any(name in value for name in ("nasdaq", "nyse", "cboe"))


def _empty_company_identity() -> dict:
    return {
        "cik": None, "domestic": False, "jurisdiction": None, "security_title": None,
        "entity_common_shares": None, "ticker_verified": False, "listed_tickers": [],
        "listed_exchanges": [], "ticker_count": 0, "latest_annual_report_date": None,
        "security_source_url": None, "submissions_url": None,
    }


def _valid_security_filing(document: str) -> bool:
    lowered = document.lower()
    return "dei:tradingsymbol" in lowered and "dei:security12btitle" in lowered


def get_company_identity(ticker: str, as_of_date: str | None = None) -> dict:
    """Return SEC evidence for a domestic filer and its listed security title."""
    cutoff = as_of_date or datetime.now().strftime("%Y-%m-%d")
    ticker_map = _cached_json(_TICKERS_URL, "company_tickers.json", validator=_valid_ticker_map)
    wanted = ticker.strip().upper()
    cik = next((f"{int(entry['cik_str']):010d}" for entry in ticker_map.values()
                if entry["ticker"].upper() == wanted), None)
    if cik is None:
        return _empty_company_identity()
    submissions_url = _SUBMISSIONS_URL.format(cik=cik)
    submissions = _cached_json(
        submissions_url, f"CIK{cik}-submissions.json", validator=_valid_submissions
    )
    jurisdiction = submissions.get("stateOfIncorporation")
    listed_tickers = [str(value).upper() for value in submissions.get("tickers", [])]
    listed_exchanges = submissions.get("exchanges", [])
    domestic = jurisdiction in _US_JURISDICTIONS
    ticker_verified = wanted in listed_tickers
    listing_supported = any(_supported_sec_exchange(exchange) for exchange in listed_exchanges)
    recent = (submissions.get("filings") or {}).get("recent") or {}
    filings = []
    forms = recent.get("form", [])
    filing_dates = recent.get("filingDate", [])
    report_dates = recent.get("reportDate", [])
    accessions = recent.get("accessionNumber", [])
    documents = recent.get("primaryDocument", [])
    for index, form in enumerate(forms):
        if form not in _ANNUAL_FORMS or index >= len(filing_dates) or filing_dates[index] > cutoff:
            continue
        if index < len(accessions) and index < len(documents):
            report_date = report_dates[index] if index < len(report_dates) else None
            filings.append((filing_dates[index], accessions[index], documents[index], report_date))
    title = None
    entity_shares = None
    latest_report_date = None
    filing_source_url = None
    if filings and domestic and ticker_verified and listing_supported:
        filed, accession, primary_document, latest_report_date = max(filings)
        accession_path = accession.replace("-", "")
        url = (f"https://www.sec.gov/Archives/edgar/data/{int(cik)}/{accession_path}/"
               f"{primary_document}")
        filing_source_url = url
        html = _cached_text(
            url, f"{accession_path}-{Path(primary_document).name}", validator=_valid_security_filing
        )
        title = _security_title_for_ticker(html, ticker)
        entity_shares = _entity_shares_from_filing(html)
        if entity_shares:
            entity_shares["source_url"] = url
            entity_shares["filed"] = filed
            entity_shares["accession"] = accession
    ticker_count = sum(
        str(int(entry.get("cik_str", 0))).zfill(10) == cik
        for entry in ticker_map.values()
    )
    return {
        "cik": cik,
        "entity_name": submissions.get("name"),
        "domestic": domestic,
        "jurisdiction": jurisdiction,
        "security_title": title,
        "entity_common_shares": entity_shares,
        "security_source_url": filing_source_url,
        "submissions_url": _SUBMISSIONS_URL.format(cik=cik),
        "ticker_verified": ticker_verified,
        "listed_tickers": listed_tickers,
        "listed_exchanges": listed_exchanges,
        "ticker_count": ticker_count,
        "latest_annual_report_date": latest_report_date,
    }


class _FilingTableParser(HTMLParser):
    """Collect inline XBRL security facts from a filing cover page."""

    def __init__(self):
        super().__init__()
        self.inline_facts: list[dict[str, str]] = []
        self.inline_fact: dict[str, str] | None = None
        self.entity_share_facts: list[dict[str, str]] = []
        self.entity_share_fact: dict[str, str] | None = None
        self.contexts: dict[str, dict[str, object]] = {}
        self.context_id: str | None = None
        self.context_instant = False

    def handle_starttag(self, tag, attrs):
        if tag == "ix:nonnumeric":
            attributes = dict(attrs)
            name = attributes.get("name", "")
            if name in ("dei:TradingSymbol", "dei:Security12bTitle"):
                self.inline_fact = {
                    "name": name,
                    "context_ref": attributes.get("contextref", ""),
                    "value": "",
                }
        elif tag == "ix:nonfraction":
            attributes = dict(attrs)
            if attributes.get("name") == "dei:EntityCommonStockSharesOutstanding":
                self.entity_share_fact = {
                    "context_ref": attributes.get("contextref", ""),
                    "scale": attributes.get("scale", "0"),
                    "sign": attributes.get("sign", ""),
                    "value": "",
                }
        elif tag == "xbrli:context":
            self.context_id = dict(attrs).get("id")
            if self.context_id:
                self.contexts[self.context_id] = {"instant": None, "dimensioned": False}
        elif tag.rsplit(":", 1)[-1] in ("explicitmember", "typedmember") and self.context_id:
            self.contexts[self.context_id]["dimensioned"] = True
        elif tag == "xbrli:instant" and self.context_id:
            self.context_instant = True

    def handle_data(self, data):
        if self.inline_fact is not None:
            self.inline_fact["value"] += data
        if self.entity_share_fact is not None:
            self.entity_share_fact["value"] += data
        if self.context_instant and self.context_id and data.strip():
            self.contexts[self.context_id]["instant"] = data.strip()

    def handle_endtag(self, tag):
        if tag == "ix:nonnumeric" and self.inline_fact is not None:
            self.inline_fact["value"] = " ".join(self.inline_fact["value"].split())
            self.inline_facts.append(self.inline_fact)
            self.inline_fact = None
        if tag == "ix:nonfraction" and self.entity_share_fact is not None:
            self.entity_share_fact["value"] = " ".join(self.entity_share_fact["value"].split())
            self.entity_share_facts.append(self.entity_share_fact)
            self.entity_share_fact = None
        if tag == "xbrli:instant":
            self.context_instant = False
        if tag == "xbrli:context":
            self.context_id = None


def _security_title_for_ticker(document: str, ticker: str) -> str | None:
    parser = _FilingTableParser()
    parser.feed(document)
    wanted = ticker.strip().upper()
    symbols = {fact["context_ref"] for fact in parser.inline_facts
               if fact["context_ref"] and fact["name"] == "dei:TradingSymbol"
               and fact["value"].upper() == wanted}
    for fact in parser.inline_facts:
        if (fact["context_ref"] and fact["name"] == "dei:Security12bTitle"
                and fact["context_ref"] in symbols):
            return fact["value"]
    return None


def _entity_shares_from_filing(document: str) -> dict | None:
    parser = _FilingTableParser()
    parser.feed(document)
    candidates = []
    for fact in parser.entity_share_facts:
        context = parser.contexts.get(fact["context_ref"])
        if not context or context["dimensioned"] or not context["instant"]:
            continue
        raw = fact["value"].replace(",", "").replace(" ", "")
        try:
            value = Decimal(raw) * (Decimal(10) ** int(fact["scale"]))
        except (ArithmeticError, ValueError):
            continue
        if fact["sign"] == "-":
            value = -value
        if value > 0:
            candidates.append({"value": int(value), "as_of": context["instant"]})
    return max(candidates, key=lambda row: row["as_of"], default=None)


def _filing_url(cik: str, accession: str | None) -> str | None:
    if not accession:
        return None
    accession_number = accession.replace("-", "")
    return (f"https://www.sec.gov/Archives/edgar/data/{int(cik)}/"
            f"{accession_number}/{accession}-index.html")


def _span_index(fact: dict, spans: tuple[tuple[int, int], ...]) -> int | None:
    """Which of ``spans`` a duration fact covers (0 for an instant fact), or None."""
    if "start" not in fact:
        return 0
    days = (date.fromisoformat(fact["end"]) - date.fromisoformat(fact["start"])).days
    return next((i for i, (low, high) in enumerate(spans) if low <= days <= high), None)


def _as_of(facts: dict, tags: tuple[str, ...], as_of_date: str, spans: tuple[tuple[int, int], ...],
           forms: tuple[str, ...] = ()) -> tuple[dict, str]:
    """({(period end, span index): value}, unit) for the tags the filer reports, as known then.

    A period reported more than once takes its latest filing on or before the
    date, so an amendment counts from the day it was filed and not before. The
    unit comes from the filing: most lines are USD, earnings per share are
    USD/shares, and scaling those alike would print a real figure as zero. A
    duration fact (revenue, cash flow) must cover one of ``spans``; an instant
    fact (a balance) has no span and serves any.
    """
    values: dict[tuple[str, int], float] = {}
    chosen_unit = "USD"
    # Tags are tried in order and a period keeps the first one that reports it:
    # filers renamed lines over the years, so one tag covers only part of the
    # history. Values are never added across tags, which would double count.
    for tag in tags:
        for unit, unit_values in ((facts.get(tag) or {}).get("units", {})).items():
            latest: dict[tuple[str, int], dict] = {}
            covered: set[tuple[str, int]] = set()   # periods a filing of ``forms`` reports
            for fact in unit_values:
                index = _span_index(fact, spans)
                key = (fact["end"], index)
                if fact["filed"] > as_of_date or index is None or key in values:
                    continue
                if not forms or fact.get("form", "").startswith(forms):
                    covered.add(key)
                seen = latest.get(key)
                if seen is None or fact["filed"] >= seen["filed"]:
                    latest[key] = fact
            latest = {key: fact for key, fact in latest.items() if key in covered}
            if latest:
                chosen_unit = unit
                values.update({key: fact["val"] for key, fact in latest.items()})
    return dict(sorted(values.items())), chosen_unit


def _statement(kind: str, ticker: str, freq: str, as_of_date: str, title: str) -> str:
    as_of_date = as_of_date or datetime.now().strftime("%Y-%m-%d")
    cik = cik_for(ticker)
    if cik is None:
        raise NoMarketDataError(ticker, ticker, "not a US SEC filer")

    facts = _cached_json(_FACTS_URL.format(cik=cik), f"CIK{cik}.json")
    us_gaap = (facts.get("facts") or {}).get("us-gaap")
    if not us_gaap:
        raise NoMarketDataError(ticker, ticker, "US filer with no us-gaap facts")

    quarterly = freq.lower() == "quarterly"
    if quarterly:
        spans = (_SPANS["quarterly"], *((low, high) for low, high, _ in _YEAR_TO_DATE))
        names = ["", *(f" ({months} months)" for _, _, months in _YEAR_TO_DATE)]
    else:
        spans, names = (_SPANS["annual"],), [""]
    forms = () if quarterly else _ANNUAL_FORMS
    lines = {label: _as_of(us_gaap, tags, as_of_date, spans, forms) for label, tags in _STATEMENTS[kind]}
    # Each row takes the shortest span it reports for a period, and a column
    # holds one span of one period, so a row filed only to date keeps its figure
    # beside a row filed by quarter.
    chosen = {label: {} for label in lines}
    for label, (values, _) in lines.items():
        for end, index in values:
            chosen[label][end] = min(index, chosen[label].get(end, index))
    periods = sorted({(end, index) for spans_of in chosen.values() for end, index in spans_of.items()})
    if not periods:
        raise NoMarketDataError(ticker, ticker, f"no {freq} {title.lower()} filed by {as_of_date}")
    tagged = {label: line for label, line in lines.items() if line[0]}
    untagged = [label for label in lines if label not in tagged]
    header = (
        f"# {title} for {ticker.upper()} ({freq}), USD in millions unless the column says otherwise\n"
        f"# SEC EDGAR facts filed on or before {as_of_date}, at the values filed then\n"
        + (f"# Not tagged by this filer: {', '.join(untagged)}\n" if untagged else "")
        + "\n"
    )
    # One row per period, so every figure sits beside its own date: across a
    # filer's whole history a row per line item ran to dozens of columns and was
    # read a column off (#1517).
    rows = [",".join(["Period"] + [label if unit == "USD" else f"{label} ({unit})"
                                   for label, (_, unit) in tagged.items()])]
    for end, index in periods:
        cells = []
        for label, (values, unit) in tagged.items():
            value = values.get((end, index)) if chosen[label].get(end) == index else None
            cells.append("" if value is None else _millions(value) if unit == "USD" else f"{value:.2f}")
        rows.append(",".join([end + names[index]] + cells))
    return header + "\n".join(rows) + "\n"


def _millions(value: float) -> str:
    """USD in millions; under a million, three significant digits, so it is not printed as 0.

    Plain numbers: a thousands separator would split the CSV field.
    """
    millions = value / 1e6
    if millions == 0 or abs(millions) >= 1:
        return f"{millions:.0f}"
    return f"{millions:.{2 - math.floor(math.log10(abs(millions)))}f}"


def get_balance_sheet(ticker: str, freq: str = "quarterly", as_of_date: str | None = None) -> str:
    """Balance sheet as filed on or before ``as_of_date``."""
    return _statement("balance_sheet", ticker, freq, as_of_date, "Balance Sheet")


def get_income_statement(ticker: str, freq: str = "quarterly", as_of_date: str | None = None) -> str:
    """Income statement as filed on or before ``as_of_date``.

    A fourth quarter is never derived: filers report it only inside the annual
    figure, and subtracting three separately filed quarters would invent a number
    with no filing date behind it.
    """
    return _statement("income_statement", ticker, freq, as_of_date, "Income Statement")


def get_cashflow(ticker: str, freq: str = "quarterly", as_of_date: str | None = None) -> str:
    """Cash flow statement as filed on or before ``as_of_date``."""
    return _statement("cashflow", ticker, freq, as_of_date, "Cash Flow Statement")
