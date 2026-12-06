"""Small client for the local OpenBB REST API used by Stock Profile."""

from __future__ import annotations

import os
from urllib.parse import urljoin

import requests


class OpenBBError(RuntimeError):
    """OpenBB returned an error response or unusable payload."""


class OpenBBUnavailableError(OpenBBError):
    """The OpenBB service or its upstream provider could not be reached."""


class OpenBBProviderError(OpenBBError):
    """OpenBB returned data from a provider other than the requested one."""


_TIMEOUT = (2.0, 8.0)


def _base_url() -> str:
    return os.getenv("OPENBB_API_URL", "http://127.0.0.1:6900").rstrip("/")


def _request(route: str, **params) -> tuple[dict | list, str | None]:
    url = urljoin(f"{_base_url()}/api/v1/", route.lstrip("/"))
    try:
        response = requests.get(
            url, params=params, timeout=_TIMEOUT, allow_redirects=False
        )
    except requests.RequestException as exc:
        raise OpenBBUnavailableError("OpenBB could not be reached") from exc

    if response.status_code in (502, 503, 504):
        raise OpenBBUnavailableError(f"OpenBB is unavailable ({response.status_code})")
    if response.status_code == 204:
        return [], None
    try:
        payload = response.json()
    except ValueError as exc:
        raise OpenBBError("OpenBB returned an unreadable response") from exc
    if not isinstance(payload, dict):
        if not response.ok:
            raise OpenBBError(f"OpenBB request failed ({response.status_code})")
        raise OpenBBError("OpenBB returned an invalid response")
    if not response.ok:
        detail = payload.get("detail") or payload.get("message") or payload.get("error")
        if response.status_code >= 500:
            raise OpenBBUnavailableError(f"OpenBB request failed ({response.status_code})")
        raise OpenBBError(str(detail or f"OpenBB request failed ({response.status_code})"))
    if payload.get("errors") or payload.get("error") or payload.get("detail"):
        detail = payload.get("errors") or payload.get("error") or payload.get("detail")
        raise OpenBBError(str(detail))
    provider = payload.get("provider")
    if provider is not None and not isinstance(provider, str):
        provider = None
    results = payload.get("results")
    if not isinstance(results, (dict, list)):
        raise OpenBBError("OpenBB response did not contain results")
    return results, provider


def equity_profile(symbol: str) -> tuple[dict, str | None]:
    results, provider = _request("equity/profile", symbol=symbol, provider="yfinance")
    _require_provider(provider, "yfinance")
    if isinstance(results, list):
        if not results or not isinstance(results[0], dict):
            raise OpenBBError("OpenBB returned no company profile")
        return results[0], provider
    return results, provider


def equity_quote(symbol: str) -> tuple[dict, str | None]:
    results, provider = _request("equity/price/quote", symbol=symbol, provider="yfinance")
    _require_provider(provider, "yfinance")
    if isinstance(results, list):
        if not results or not isinstance(results[0], dict):
            raise OpenBBError("OpenBB returned no equity quote")
        return results[0], provider
    raise OpenBBError("OpenBB returned an invalid equity quote")


def sec_cik(symbol: str) -> tuple[str | None, str | None]:
    results, provider = _request("sec/cik_map", symbol=symbol, provider="sec")
    _require_provider(provider, "sec")
    if isinstance(results, list):
        results = results[0] if results and isinstance(results[0], dict) else {}
    cik = results.get("cik") if isinstance(results, dict) else None
    return (str(cik).zfill(10) if cik else None), provider


def sec_filing_headers(url: str) -> tuple[dict, str | None]:
    if not url.startswith("https://www.sec.gov/Archives/edgar/data/"):
        raise OpenBBError("OpenBB SEC filing URL is outside the SEC archive")
    results, provider = _request("sec/filing_headers", url=url, provider="sec")
    _require_provider(provider, "sec")
    if isinstance(results, list):
        results = results[0] if results and isinstance(results[0], dict) else {}
    if not isinstance(results, dict):
        raise OpenBBError("OpenBB returned invalid SEC filing headers")
    return results, provider


def sec_company_facts(symbol: str, fact: str) -> tuple[list[dict], str | None]:
    results, provider = _request(
        "equity/compare/company_facts", symbol=symbol, fact=fact, provider="sec"
    )
    _require_provider(provider, "sec")
    if isinstance(results, dict):
        results = [results]
    if not all(isinstance(item, dict) for item in results):
        raise OpenBBError("OpenBB returned invalid company facts")
    return results, provider


def equity_dividends(
    symbol: str, start_date: str, end_date: str
) -> tuple[list[dict], str | None]:
    results, provider = _request(
        "equity/fundamental/dividends", symbol=symbol, start_date=start_date,
        end_date=end_date, provider="yfinance",
    )
    _require_provider(provider, "yfinance")
    return _rows(results, "dividends"), provider


def equity_historical_splits(symbol: str) -> tuple[list[dict], str | None]:
    results, provider = _request(
        "equity/fundamental/historical_splits", symbol=symbol, provider="yfinance"
    )
    _require_provider(provider, "yfinance")
    return _rows(results, "historical splits"), provider


def equity_historical_eps(symbol: str) -> tuple[list[dict], str | None]:
    results, provider = _request(
        "equity/fundamental/historical_eps", symbol=symbol, provider="yfinance"
    )
    _require_provider(provider, "yfinance")
    return _rows(results, "historical EPS"), provider


def equity_historical_prices(
    symbol: str, start_date: str, end_date: str
) -> tuple[list[dict], str | None]:
    results, provider = _request(
        "equity/price/historical", symbol=symbol, start_date=start_date,
        end_date=end_date, interval="1d", provider="yfinance",
    )
    _require_provider(provider, "yfinance")
    return _rows(results, "historical prices"), provider


def equity_revenue_estimates(symbol: str) -> tuple[list[dict], str | None]:
    results, provider = _request(
        "yfinance/estimates/revenue", symbol=symbol, provider="yfinance"
    )
    _require_provider(provider, "yfinance")
    return _rows(results, "revenue estimates"), provider


def _require_provider(actual: str | None, expected: str) -> None:
    if actual is not None and actual.lower() != expected:
        raise OpenBBProviderError(
            f"OpenBB returned provider {actual!r}, expected {expected!r}"
        )


def _rows(results: dict | list, label: str) -> list[dict]:
    if isinstance(results, dict):
        results = [results]
    if not all(isinstance(item, dict) for item in results):
        raise OpenBBError(f"OpenBB returned invalid {label}")
    return results
