"""Split-adjust annual per-share facts using observed share-count continuity."""

from __future__ import annotations

from datetime import date
from math import isfinite

_PER_SHARE_FACTS = {"diluted_eps", "dividends_per_share"}
_SHARE_COUNT_FACTS = {"diluted_shares"}
_CONTINUITY_TOLERANCE = 0.25


def _split_adjust(annual_facts: dict[str, list[dict]], splits: list[dict]) -> dict[str, list[dict]]:
    """Return copied annual facts with split basis evidence.

    Each annual row is compared with the closest same-source diluted-share row
    after the split. A split applies only to rows whose share count is still on
    the old basis. This handles filings where earlier years remain unadjusted
    while later comparative years have already been restated.
    """
    events = _split_events(splits)
    adjusted = {name: [dict(fact) for fact in facts] for name, facts in annual_facts.items()}
    share_rows = {}
    share_values = {}
    source_share_rows = {}
    for fact in adjusted.get("diluted_shares", []):
        source = _source_key(fact.get("source"))
        key = _fact_key(fact)
        if (source is None or key is None or _fact_date(fact) is None
                or not _positive_number(fact.get("value"))):
            continue
        share_rows.setdefault((source, key), []).append(fact)
        source_share_rows.setdefault(source, []).append(fact)
        share_values[(source, key)] = float(fact["value"])

    originals = {}
    event_evidence = {}
    ambiguous_facts = set()
    for facts in adjusted.values():
        for fact in facts:
            originals[id(fact)] = fact.get("value")
            event_evidence[id(fact)] = []

    for event_index, event in enumerate(events):
        for source, rows in source_share_rows.items():
            target = _split_target(event, events, event_index, rows)
            target_value = None if target is None else share_values[(source, _fact_key(target))]
            for name, facts in adjusted.items():
                kind = _fact_kind(name)
                if kind is None:
                    continue
                for fact in facts:
                    if _source_key(fact.get("source")) != source:
                        continue
                    period_end = _fact_date(fact)
                    if period_end is None:
                        ambiguous_facts.add(id(fact))
                        continue
                    if period_end >= event["date"]:
                        continue
                    row_key = _fact_key(fact)
                    candidates = share_rows.get((source, row_key), [])
                    matching_shares = (
                        candidates
                        if len(candidates) == 1
                        and abs((_fact_date(candidates[0]) - period_end).days) <= 7
                        else []
                    )
                    row_value = share_values.get((source, row_key))
                    decision = _row_decision(
                        event, target, target_value, matching_shares, row_value
                    )
                    event_evidence[id(fact)].append(decision)
                    if decision["decision"] == "ambiguous":
                        ambiguous_facts.add(id(fact))
                    elif decision["decision"] == "unadjusted":
                        if kind == "per_share":
                            fact["value"] /= event["ratio"]
                        else:
                            fact["value"] *= event["ratio"]
            if target is not None:
                for row_key, rows_for_year in share_rows.items():
                    if row_key[0] != source or _fact_date(rows_for_year[0]) >= event["date"]:
                        continue
                    if not rows_for_year or not _positive_number(share_values.get(row_key)):
                        continue
                    row_value = share_values[row_key]
                    decision = _row_decision(
                        event, target, target_value, rows_for_year, row_value
                    )
                    if decision["decision"] == "unadjusted":
                        share_values[row_key] *= event["ratio"]

    for name, facts in adjusted.items():
        kind = _fact_kind(name)
        if kind is None:
            continue
        for fact in facts:
            evidence = event_evidence[id(fact)]
            ambiguous = id(fact) in ambiguous_facts
            period_end = _fact_date(fact)
            if period_end is None and events:
                ambiguous = True
            elif period_end is not None and not evidence and any(
                period_end < event["date"] for event in events
            ):
                ambiguous = True
            factor = 1.0
            for item in evidence:
                if item["decision"] == "unadjusted":
                    factor *= item["ratio"]
            if ambiguous:
                fact["value"] = originals[id(fact)]
                fact["split_factor"] = None
                fact["split_status"] = "ambiguous"
            else:
                fact["split_factor"] = factor
                if factor != 1:
                    fact["split_status"] = "adjusted"
                elif any(item["decision"] == "already_adjusted" for item in evidence):
                    fact["split_status"] = "already_adjusted"
                else:
                    fact["split_status"] = "no_split"
            fact["split_evidence"] = [_evidence(item) for item in evidence]

    return adjusted


def _split_events(rows: list[dict]) -> list[dict]:
    events = []
    for row in rows:
        event_date = _as_date(row.get("date") or row.get("ex_date"))
        ratio = _split_ratio(row)
        if event_date is None or ratio is None:
            continue
        events.append({"date": event_date, "ratio": ratio})
    return sorted(events, key=lambda event: event["date"])


def _split_target(event: dict, events: list[dict], event_index: int,
                  shares: list[dict]) -> dict | None:
    after = [fact for fact in shares if _fact_date(fact) >= event["date"]]
    if not after:
        return None
    target = min(after, key=_fact_date)
    if (_fact_date(target) - event["date"]).days > 400:
        return None
    if any(event["date"] < other["date"] <= _fact_date(target)
           for other in events[event_index + 1:]):
        return None
    return target


def _row_decision(event: dict, target: dict | None, target_value: float | None,
                  matching_shares: list[dict], row_value: float | None) -> dict:
    decision = {**event, "decision": "ambiguous", "before_shares": row_value,
                "after_shares": target_value, "observed_ratio": None}
    if target is None or len(matching_shares) != 1 or not _positive_number(row_value):
        return decision
    observed = target_value / row_value
    decision["observed_ratio"] = observed
    matches_split = _near(observed, event["ratio"])
    matches_unchanged = _near(observed, 1.0)
    if matches_split and matches_unchanged:
        return decision
    if matches_split:
        decision["decision"] = "unadjusted"
    elif matches_unchanged:
        decision["decision"] = "already_adjusted"
    return decision


def _fact_key(fact: dict) -> tuple[str, str | int] | None:
    fiscal_year = fact.get("fiscal_year")
    if isinstance(fiscal_year, (int, str)):
        return "fiscal_year", fiscal_year
    period_end = _fact_date(fact)
    return ("period_end", period_end.isoformat()) if period_end else None


def _split_ratio(row: dict) -> float | None:
    ratio = row.get("split_ratio") or row.get("split") or row.get("ratio")
    if isinstance(ratio, str) and ":" in ratio:
        numerator, denominator = ratio.split(":", 1)
        try:
            ratio = float(numerator) / float(denominator)
        except (ValueError, ZeroDivisionError):
            return None
    elif row.get("numerator") is not None:
        try:
            ratio = float(row["numerator"]) / float(row.get("denominator", 1))
        except (TypeError, ValueError, ZeroDivisionError):
            return None
    if not isinstance(ratio, (int, float)) or not isfinite(ratio) or ratio <= 0:
        return None
    return float(ratio)


def _fact_kind(name: str) -> str | None:
    if name in _PER_SHARE_FACTS:
        return "per_share"
    if name in _SHARE_COUNT_FACTS:
        return "shares"
    return None


def _source_key(value) -> str | None:
    if isinstance(value, str):
        return value.strip().lower()
    if isinstance(value, dict):
        provider = value.get("provider") or value.get("name")
        return str(provider).strip().lower() if provider else None
    return None


def _fact_date(fact: dict) -> date | None:
    return _as_date(fact.get("period_end"))


def _as_date(value) -> date | None:
    if not isinstance(value, str):
        return None
    try:
        return date.fromisoformat(value[:10])
    except ValueError:
        return None


def _positive_number(value) -> bool:
    return isinstance(value, (int, float)) and isfinite(value) and value > 0


def _near(value: float, expected: float) -> bool:
    return abs(value - expected) <= abs(expected) * _CONTINUITY_TOLERANCE


def _evidence(decision: dict) -> dict:
    return {
        "date": decision["date"].isoformat(),
        "ratio": decision["ratio"],
        "decision": decision["decision"],
        "before_shares": decision["before_shares"],
        "after_shares": decision["after_shares"],
        "observed_ratio": decision["observed_ratio"],
    }
