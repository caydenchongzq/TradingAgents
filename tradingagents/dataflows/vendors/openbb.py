"""Small client for the local OpenBB REST API used by Stock Profile."""

from __future__ import annotations

import os
import time
from contextlib import contextmanager
from contextvars import ContextVar
from urllib.parse import urljoin

import requests


class OpenBBError(RuntimeError):
    """OpenBB returned an error response or unusable payload."""


class OpenBBUnavailableError(OpenBBError):
    """The OpenBB service or its upstream provider could not be reached."""


class OpenBBProviderError(OpenBBError):
    """OpenBB returned data from a provider other than the requested one."""


_CONNECT_TIMEOUT = 3.0
_READ_TIMEOUT = 30.0
_JOB_TIMEOUT = 150.0
_RETRIES = 1
_DEADLINE: ContextVar[float | None] = ContextVar("openbb_deadline", default=None)


def _base_url() -> str:
    return os.getenv("OPENBB_API_URL", "http://127.0.0.1:6900").rstrip("/")


@contextmanager
def job_deadline(seconds: float = _JOB_TIMEOUT):
    """Share one monotonic request deadline across a profile refresh."""
    token = _DEADLINE.set(time.monotonic() + seconds)
    try:
        yield
    finally:
        _DEADLINE.reset(token)


def _remaining_timeout() -> tuple[float, float]:
    deadline = _DEADLINE.get()
    if deadline is None:
        return _CONNECT_TIMEOUT, _READ_TIMEOUT
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise OpenBBUnavailableError("OpenBB job timed out")
    connect = min(_CONNECT_TIMEOUT, remaining / 2 if remaining <= _CONNECT_TIMEOUT * 2 else remaining)
    read = min(_READ_TIMEOUT, max(0.001, remaining - connect))
    return connect, read


def _request(route: str, **params) -> tuple[dict | list, str | None]:
    url = urljoin(f"{_base_url()}/api/v1/", route.lstrip("/"))
    for attempt in range(_RETRIES + 1):
        timeout = _remaining_timeout()
        try:
            response = requests.get(
                url, params=params, timeout=timeout, allow_redirects=False
            )
        except (requests.ConnectionError, requests.Timeout) as exc:
            if attempt < _RETRIES:
                continue
            _remaining_timeout()
            raise OpenBBUnavailableError("OpenBB could not be reached") from exc
        if response.status_code in (502, 503, 504):
            if attempt < _RETRIES:
                continue
            _remaining_timeout()
            raise OpenBBUnavailableError(
                f"OpenBB is unavailable ({response.status_code})"
            )
        break
    _remaining_timeout()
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
    try:
        results, provider = _request("sec/cik_map", symbol=symbol, provider="sec")
    except OpenBBError as exc:
        if str(exc) == f"Symbol '{symbol}' not found in SEC database.":
            return None, None
        raise
    _require_provider(provider, "sec")
    if isinstance(results, list):
        results = results[0] if results and isinstance(results[0], dict) else {}
    cik = results.get("cik") if isinstance(results, dict) else None
    return (str(cik).zfill(10) if cik else None), provider


def sec_symbol_map(cik: str) -> tuple[str | None, str | None]:
    results, provider = _request("sec/symbol_map", query=cik, provider="sec")
    _require_provider(provider, "sec")
    if isinstance(results, list):
        results = results[0] if results and isinstance(results[0], dict) else {}
    symbol = results.get("symbol") if isinstance(results, dict) else None
    return (symbol.upper() if isinstance(symbol, str) and symbol else None), provider






def sec_statements(symbol: str, statement: str, limit: int = 20) -> tuple[list[dict], str | None]:
    results, provider = _request(
        f"equity/fundamental/{statement}", provider="sec", symbol=symbol,
        period="annual", limit=limit, pit_mode=True,
    )
    _require_provider(provider, "sec")
    return _rows(results, "SEC statements"), provider


def yfinance_statements(symbol: str, statement: str, limit: int = 5) -> tuple[list[dict], str | None]:
    results, provider = _request(
        f"equity/fundamental/{statement}", provider="yfinance", symbol=symbol,
        period="annual", limit=limit,
    )
    _require_provider(provider, "yfinance")
    return _rows(results, "yfinance statements"), provider


def equity_eps_estimates(symbol: str) -> tuple[list[dict], str | None]:
    results, provider = _request(
        "yfinance/estimates/earnings", symbol=symbol, provider="yfinance"
    )
    _require_provider(provider, "yfinance")
    return _rows(results, "EPS estimates"), provider


def equity_historical_market_cap(
    symbol: str, start_date: str, end_date: str
) -> tuple[list[dict], str | None]:
    results, provider = _request(
        "equity/historical_market_cap", symbol=symbol, start_date=start_date,
        end_date=end_date, provider="yfinance",
    )
    _require_provider(provider, "yfinance")
    return _rows(results, "historical market capitalization"), provider


def equity_dividends(
    symbol: str, start_date: str, end_date: str
) -> tuple[list[dict], str | None]:
    try:
        results, provider = _request(
            "equity/fundamental/dividends", symbol=symbol, start_date=start_date,
            end_date=end_date, provider="yfinance",
        )
    except OpenBBError as exc:
        if "No dividend data found" not in str(exc):
            raise
        return [], "yfinance"
    _require_provider(provider, "yfinance")
    return _rows(results, "dividends"), provider


def equity_historical_splits(symbol: str) -> tuple[list[dict], str | None]:
    try:
        results, provider = _request(
            "equity/fundamental/historical_splits", symbol=symbol, provider="yfinance"
        )
    except OpenBBError as exc:
        if "No split data found" not in str(exc):
            raise
        return [], "yfinance"
    _require_provider(provider, "yfinance")
    return _rows(results, "historical splits"), provider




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
