from __future__ import annotations

from datetime import date

from tradingagents.stock_profile_forecasts import anchor_annual_estimates


def _revenue_row(period, mean, year_ago, *, currency="USD", analysts=12):
    return {
        "period": period,
        "mean": mean,
        "year_ago_revenue": year_ago,
        "number_of_analysts": analysts,
        "currency": currency,
    }


def test_relative_revenue_labels_require_actual_and_chained_provider_evidence():
    rows = [
        _revenue_row("+1y", 132, 120),
        _revenue_row("0q", 30, 25),
        _revenue_row("0y", 120, 100),
    ]

    estimates = anchor_annual_estimates(
        rows, 2024, "2024-12-31", as_of="2025-01-02",
        year_ago_field="year_ago_revenue", actual_value=100,
    )

    assert [(row["fiscal_year"], row["period_end"], row["horizon_years"])
            for row in estimates] == [
        (2025, "2025-12-31", 1),
        (2026, "2026-12-31", 2),
    ]
    assert [row["basis"] for row in estimates] == [
        "year_ago_matches_actual", "year_ago_matches_prior_estimate"
    ]
    assert estimates[1]["value"] == 132
    assert estimates[1]["unit"] == "USD"


def test_relative_eps_uses_revenue_confirmed_labels():
    revenue = anchor_annual_estimates(
        [_revenue_row("0y", 120, 100), _revenue_row("+1y", 132, 120)],
        2024, "2024-12-31", as_of=date(2025, 1, 2),
        year_ago_field="year_ago_revenue", actual_value=100,
    )
    anchors = {row["period"]: row for row in revenue}
    estimates = anchor_annual_estimates(
        [
            {"period": "0y", "mean": 5.0, "currency": "USD", "number_of_analysts": 8},
            {"period": "+1y", "mean": 6.0, "currency": "USD", "number_of_analysts": 7},
        ],
        2024, "2024-12-31", as_of="2025-01-02", relative_anchors=anchors,
    )

    assert [(row["fiscal_year"], row["horizon_years"], row["period_end"])
            for row in estimates] == [
        (2025, 1, "2025-12-31"),
        (2026, 2, "2026-12-31"),
    ]
    assert all(row["basis"] == "revenue_confirmed_fiscal_label" for row in estimates)


def test_explicit_annual_periods_align_to_leap_day_anniversary():
    estimates = anchor_annual_estimates(
        [{"fiscal_year": 2025, "period_end": "2025-02-28", "mean": 4.5,
          "currency": "USD", "number_of_analysts": 3}],
        2024, "2024-02-29", as_of="2025-01-01",
    )

    assert len(estimates) == 1
    assert estimates[0]["period_end"] == "2025-02-28"
    assert estimates[0]["horizon_years"] == 1


def test_rejects_stale_undated_non_usd_and_invalid_estimates():
    rows = [
        _revenue_row("0y", 120, 100, currency="EUR"),
        _revenue_row("+1y", 132, 120, analysts=0),
        _revenue_row("0q", 30, 25),
        {"fiscal_year": 2025, "mean": 110, "currency": "USD"},
        {"fiscal_year": 2025, "period_end": "2025-12-31", "mean": float("inf"),
         "currency": "USD"},
        {"fiscal_year": 2025, "period_end": "2025-11-30", "mean": 110,
         "currency": "USD"},
        {"fiscal_year": 2025, "period_end": "2025-12-31", "mean": 110,
         "currency": "USD", "as_of": "2024-08-01"},
    ]

    estimates = anchor_annual_estimates(
        rows, 2024, "2024-12-31", as_of="2025-01-02",
    )

    assert estimates == []


def test_relative_periods_without_matching_history_are_rejected():
    estimates = anchor_annual_estimates(
        [_revenue_row("0y", 120, 70), _revenue_row("+1y", 132, 115)],
        2024, "2024-12-31", as_of="2025-01-02",
        year_ago_field="year_ago_revenue", actual_value=100,
    )

    assert estimates == []


def test_rejects_conflicting_relative_anchors_and_malformed_explicit_metadata():
    conflicting_rows = [
        _revenue_row("0y", 120, 100),
        _revenue_row("0y", 121, 100),
        _revenue_row("+1y", 132, 120),
    ]

    assert anchor_annual_estimates(
        conflicting_rows, 2024, "2024-12-31", as_of="2025-01-02",
        year_ago_field="year_ago_revenue", actual_value=100,
    ) == []
    malformed_explicit = [{"period": "0y", "fiscal_year": None, "mean": 120,
                           "year_ago_revenue": 100, "currency": "USD"}]
    assert anchor_annual_estimates(
        malformed_explicit, 2024, "2024-12-31", as_of="2025-01-02",
        year_ago_field="year_ago_revenue", actual_value=100,
    ) == []



def test_relative_actual_match_uses_tighter_documented_tolerance():
    rows = [
        _revenue_row("0y", 120, 106),
        _revenue_row("+1y", 132, 121.5),
    ]

    estimates = anchor_annual_estimates(
        rows, 2024, "2024-12-31", as_of="2025-01-02",
        year_ago_field="year_ago_revenue", actual_value=100,
    )

    assert [row["fiscal_year"] for row in estimates] == [2025]


def test_past_current_year_forecast_can_confirm_next_horizon_without_being_returned():
    rows = [
        _revenue_row("0y", 120, 100),
        _revenue_row("+1y", 132, 120),
    ]

    estimates = anchor_annual_estimates(
        rows, 2024, "2024-12-31", as_of="2026-01-02",
        year_ago_field="year_ago_revenue", actual_value=100,
    )

    assert [(row["fiscal_year"], row["horizon_years"])
            for row in estimates] == [(2026, 2)]


def test_explicit_estimate_must_be_future_to_as_of_and_within_two_years():
    rows = [
        {"fiscal_year": 2025, "period_end": "2025-12-31", "mean": 110, "currency": "USD"},
        {"fiscal_year": 2027, "period_end": "2027-12-31", "mean": 150, "currency": "USD"},
    ]

    estimates = anchor_annual_estimates(
        rows, 2024, "2024-12-31", as_of="2025-12-31",
    )

    assert estimates == []


def test_relative_annual_forecasts_follow_fiscal_year_label_not_end_calendar_year():
    rows = [
        _revenue_row("0y", 120, 100),
        _revenue_row("+1y", 132, 120),
    ]

    estimates = anchor_annual_estimates(
        rows, 2025, "2026-01-31", as_of="2026-03-01",
        year_ago_field="year_ago_revenue", actual_value=100,
    )

    assert [(row["fiscal_year"], row["period_end"], row["horizon_years"])
            for row in estimates] == [
        (2026, "2027-01-31", 1), (2027, "2028-01-31", 2),
    ]
