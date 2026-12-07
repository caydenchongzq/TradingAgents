"""Anchor the annual forecasts returned by OpenBB's Yahoo Finance routes."""

from __future__ import annotations

import math
import re
from datetime import date, datetime, timedelta
from typing import Mapping

_MAX_REPORT_AGE_DAYS = 120
_MAX_REPORT_FUTURE_DAYS = 7
_PERIOD_LABEL = re.compile(r"^(0|\+1)y$")
_ACTUAL_MATCH_TOLERANCE = 0.07
_ESTIMATE_CHAIN_TOLERANCE = 0.01


def anchor_annual_estimates(
    rows: list[dict],
    actual_fiscal_year: int,
    actual_period_end: str,
    *,
    as_of: date | datetime | str,
    value_field: str = "mean",
    year_ago_field: str | None = None,
    actual_value: int | float | None = None,
    relative_anchors: Mapping[str, Mapping] | None = None,
) -> list[dict]:
    """Normalize supported USD annual estimates against the latest actual year.

    Yahoo's ``0y`` and ``+1y`` rows are relative labels. Revenue rows can
    establish their fiscal years only when ``year_ago_revenue`` matches the
    latest actual revenue and then chains to the previous estimate. Other
    estimate routes can reuse those confirmed labels through ``relative_anchors``.
    Explicit fiscal years and period ends are accepted when they align with the
    actual fiscal-year-end anniversary.

    Relative revenue anchors allow a 7% difference from reported actual revenue
    and a 1% difference from the previous forecast's ``year_ago_revenue``.
    """
    if type(actual_fiscal_year) is not int:
        return []
    anchor_end = _parse_date(actual_period_end)
    today = _parse_date(as_of)
    if (anchor_end is None or today is None or actual_fiscal_year < 1
            or anchor_end > today):
        return []
    if not isinstance(value_field, str) or not value_field:
        return []
    if actual_value is not None and not _positive_finite(actual_value):
        return []

    relative_label_counts: dict[str, int] = {}
    explicit_years: set[int] = set()
    for row in rows if isinstance(rows, list) else []:
        if not isinstance(row, dict):
            continue
        year = _integer_year(row.get("fiscal_year"))
        if year is not None and any(key in row for key in ("period_end", "period_ending")):
            explicit_years.add(year)
        label = _relative_label(row.get("period"))
        if label is not None:
            relative_label_counts[label] = relative_label_counts.get(label, 0) + 1

    def sort_key(indexed_row: tuple[int, object]) -> tuple[int, int]:
        index, row = indexed_row
        if isinstance(row, dict):
            label = _relative_label(row.get("period"))
            if label is not None:
                return (0 if label == "0y" else 1, index)
            year = _integer_year(row.get("fiscal_year"))
            if year is not None:
                return (10 + year, index)
        return (999, index)

    accepted: list[dict] = []
    accepted_by_label: dict[str, dict] = {}
    if not isinstance(rows, list):
        return []
    for _, row in sorted(enumerate(rows), key=sort_key):
        if not isinstance(row, dict) or row.get("currency") != "USD":
            continue
        value = row.get(value_field)
        if not _positive_finite(value) or not _has_analysts(row):
            continue
        if not _fresh_report(row, today):
            continue

        fiscal_year = _integer_year(row.get("fiscal_year"))
        period_end_value = row.get("period_end") if "period_end" in row else row.get("period_ending")
        period_end = _parse_date(period_end_value)
        period_label = row.get("period")
        basis = "explicit_fiscal_period"
        explicit_metadata = any(key in row for key in ("fiscal_year", "period_end", "period_ending"))
        if explicit_metadata:
            if fiscal_year is None or period_end is None:
                continue
            alternate_end = _parse_date(row.get("period_ending")) if "period_end" in row else None
            if alternate_end is not None and alternate_end != period_end:
                continue
            if fiscal_year <= actual_fiscal_year or fiscal_year > actual_fiscal_year + 2:
                continue
            if not _aligned_period_end(anchor_end, period_end, actual_fiscal_year, fiscal_year):
                continue
        else:
            label = _relative_label(period_label)
            if label is None or relative_label_counts.get(label) != 1:
                continue
            if relative_anchors is not None:
                confirmed = relative_anchors.get(label)
                if not isinstance(confirmed, Mapping):
                    continue
                if (confirmed.get("source") != "yfinance"
                        or confirmed.get("unit") != "USD"
                        or confirmed.get("basis") not in {
                            "year_ago_matches_actual", "year_ago_matches_prior_estimate",
                            "explicit_fiscal_period",
                        }
                        or not _positive_finite(confirmed.get("value"))):
                    continue
                fiscal_year = _integer_year(confirmed.get("fiscal_year"))
                period_end = _parse_date(confirmed.get("period_end"))
                horizon = _integer_year(confirmed.get("horizon_years"))
                if (fiscal_year is None or period_end is None or horizon is None
                        or horizon not in (1, 2)
                        or fiscal_year != actual_fiscal_year + horizon
                        or not _aligned_period_end(anchor_end, period_end,
                                                   actual_fiscal_year, fiscal_year)):
                    continue
                basis = "revenue_confirmed_fiscal_label"
            else:
                label_match = _PERIOD_LABEL.fullmatch(label)
                if label_match is None or year_ago_field is None or actual_value is None:
                    continue
                horizon = 1 + (1 if label_match.group(1) == "+1" else 0)
                fiscal_year = actual_fiscal_year + horizon
                if fiscal_year in explicit_years:
                    continue
                period_end = _anniversary(anchor_end, actual_fiscal_year, fiscal_year)
                previous_value = (actual_value if horizon == 1 else
                                  accepted_by_label.get("0y", {}).get("value"))
                prior_reported = row.get(year_ago_field)
                if (previous_value is None or not _positive_finite(prior_reported)
                        or not _approximately_equal(
                            prior_reported, previous_value,
                            _ACTUAL_MATCH_TOLERANCE if horizon == 1
                            else _ESTIMATE_CHAIN_TOLERANCE,
                        )):
                    continue
                basis = ("year_ago_matches_actual" if horizon == 1
                         else "year_ago_matches_prior_estimate")

        if fiscal_year is None or period_end is None:
            continue
        horizon = fiscal_year - actual_fiscal_year
        if horizon not in (1, 2):
            continue
        normalized = {
            "value": float(value),
            "unit": "USD",
            "currency": "USD",
            "fiscal_year": fiscal_year,
            "period_end": period_end.isoformat(),
            "horizon_years": horizon,
            "period": period_label,
            "source": "yfinance",
            "analyst_count": row.get("number_of_analysts"),
            "basis": basis,
        }
        if year_ago_field is not None and period_label == "0y":
            accepted_by_label[period_label] = normalized
        if period_end > today:
            accepted.append(normalized)

    unique: dict[int, dict] = {}
    duplicate_years: set[int] = set()
    for estimate in accepted:
        year = estimate["fiscal_year"]
        if year in unique or year in duplicate_years:
            unique.pop(year, None)
            duplicate_years.add(year)
            continue
        unique[year] = estimate
    return [unique[year] for year in sorted(unique)]


def _relative_label(value: object) -> str | None:
    return value if isinstance(value, str) and _PERIOD_LABEL.fullmatch(value) else None


def _integer_year(value: object) -> int | None:
    if type(value) is int:
        return value
    if isinstance(value, str) and value.isdigit():
        return int(value)
    return None


def _parse_date(value: object) -> date | None:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    if not isinstance(value, str):
        return None
    try:
        return date.fromisoformat(value[:10])
    except ValueError:
        return None


def _anniversary(anchor: date, actual_fiscal_year: int, target_fiscal_year: int) -> date:
    year = anchor.year + (target_fiscal_year - actual_fiscal_year)
    try:
        return anchor.replace(year=year)
    except ValueError:
        if anchor.month == 2 and anchor.day == 29:
            return date(year, 2, 28)
        raise


def _aligned_period_end(anchor: date, period_end: date,
                        actual_fiscal_year: int, target_fiscal_year: int) -> bool:
    expected = _anniversary(anchor, actual_fiscal_year, target_fiscal_year)
    return abs((period_end - expected).days) <= 7


def _positive_finite(value: object) -> bool:
    return (type(value) in {int, float} and math.isfinite(value) and value > 0)


def _approximately_equal(left: object, right: object, tolerance: float) -> bool:
    if not _positive_finite(left) or not _positive_finite(right):
        return False
    return abs(left - right) <= abs(right) * tolerance


def _has_analysts(row: dict) -> bool:
    count = row.get("number_of_analysts")
    if count is None:
        return True
    return type(count) is int and count > 0


def _fresh_report(row: dict, as_of: date) -> bool:
    reported = row.get("as_of") or row.get("updated_at")
    if reported is None:
        return True
    report_date = _parse_date(reported)
    if report_date is None:
        return False
    age = (as_of - report_date).days
    return -_MAX_REPORT_FUTURE_DAYS <= age <= _MAX_REPORT_AGE_DAYS
