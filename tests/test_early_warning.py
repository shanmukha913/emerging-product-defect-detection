import numpy as np
import pandas as pd

from src.early_warning import (
    _history_statistics,
    _is_complete_calendar_month,
    _previous_months,
)


def test_previous_six_months_exclude_the_current_month():
    current = pd.Period("2024-06", freq="M")

    history = _previous_months(current)

    assert history == [
        pd.Period("2023-12", freq="M"),
        pd.Period("2024-01", freq="M"),
        pd.Period("2024-02", freq="M"),
        pd.Period("2024-03", freq="M"),
        pd.Period("2024-04", freq="M"),
        pd.Period("2024-05", freq="M"),
    ]
    assert current not in history


def test_threshold_requires_six_observed_historical_months():
    complete_history = pd.Series([1, 2, 3, 4, 5, 6], dtype="float64")
    missing_month_history = pd.Series([1, 2, np.nan, 4, 5, 6], dtype="float64")

    observed, average, standard_deviation, threshold = _history_statistics(
        complete_history
    )
    assert observed == 6
    assert average == 3.5
    assert np.isclose(standard_deviation, np.std([1, 2, 3, 4, 5, 6], ddof=1))
    assert np.isclose(threshold, average + 2 * standard_deviation)

    observed, average, standard_deviation, threshold = _history_statistics(
        missing_month_history
    )
    assert observed == 5
    assert np.isnan(average)
    assert np.isnan(standard_deviation)
    assert np.isnan(threshold)


def test_partial_boundary_months_are_not_complete_history():
    first_month = pd.Period("2011-03", freq="M")
    latest_month = pd.Period("2026-11", freq="M")
    earliest_date = pd.Timestamp("2011-03-11")
    latest_date = pd.Timestamp("2026-11-24")

    assert not _is_complete_calendar_month(
        first_month,
        first_month=first_month,
        latest_month=latest_month,
        earliest_date=earliest_date,
        latest_date=latest_date,
    )
    assert _is_complete_calendar_month(
        pd.Period("2011-04", freq="M"),
        first_month=first_month,
        latest_month=latest_month,
        earliest_date=earliest_date,
        latest_date=latest_date,
    )
    assert not _is_complete_calendar_month(
        latest_month,
        first_month=first_month,
        latest_month=latest_month,
        earliest_date=earliest_date,
        latest_date=latest_date,
    )
