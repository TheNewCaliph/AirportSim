"""The data pipeline: labels, cleaning, features built with our structures, no leakage."""

import pytest

from aom.ml.features import (
    APPROVED_FEATURES,
    FORBIDDEN,
    check_no_leakage,
    congestion,
    group_rare,
    previous_delay,
)

pd = pytest.importorskip("pandas")


def test_feature_list_contains_nothing_measured_after_departure() -> None:
    check_no_leakage(APPROVED_FEATURES)
    for column in FORBIDDEN:
        with pytest.raises(ValueError):
            check_no_leakage([*APPROVED_FEATURES, column])


def test_congestion_counts_departures_per_airport_date_and_hour() -> None:
    counts = congestion(["ATL", "ATL", "ATL", "ORD"], [1, 1, 2, 1], [8, 8, 8, 8])
    assert counts == [2, 2, 1, 1]


def test_previous_delay_walks_each_aircraft_s_day_in_time_order() -> None:
    tails = ["N1", "N1", "N2", "N1", "", "N1"]
    dates = [1, 1, 1, 1, 1, 2]
    times = [900, 600, 700, 1200, 800, 500]
    delays = [10.0, 45.0, 5.0, 0.0, 30.0, 99.0]
    prev, has, missing = previous_delay(tails, dates, times, delays)
    # N1 on day 1 flies 600 (45 late), 900, 1200; day 2 starts fresh.
    assert prev[0] == 45.0 and has[0] == 1
    assert prev[3] == 10.0 and has[3] == 1
    assert has[1] == 0 and has[2] == 0 and has[5] == 0
    assert missing == [0, 0, 0, 0, 1, 0]


def test_group_rare() -> None:
    assert group_rare(["A", "B", "C"], ["A", "C"]) == ["A", "other", "C"]


def test_label_boundaries_and_cleaning() -> None:
    from aom.ml.dataset import clean, engineer, label, split

    assert label(pd.Series([-5, 14, 15, 60, 61])).tolist() == [0, 0, 1, 1, 2]
    raw = pd.DataFrame(
        {
            "Month": [1, 1, 1, 9, 11],
            "DayofMonth": [3, 3, 3, 4, 5],
            "DayOfWeek": [5, 5, 5, 4, 3],
            "Reporting_Airline": ["AA", "AA", "DL", "UA", "WN"],
            "Tail_Number": ["N1", "N1", "N2", None, "N3"],
            "Origin": ["ATL", "ATL", "ATL", "ORD", "DEN"],
            "Dest": ["ORD", "DEN", "LAX", "ATL", "ATL"],
            "CRSDepTime": [800, 1100, 805, 1300, 2359],
            "DepDelay": [20.0, 5.0, None, 70.0, 0.0],
            "Cancelled": [0, 0, 0, 0, 1],
            "Diverted": [0, 0, 0, 0, 0],
            "Distance": [600.0, 1200.0, 1900.0, 600.0, 1200.0],
        }
    )
    flown, cancelled = clean(raw)
    assert len(flown) == 3 and len(cancelled) == 1  # missing delay and cancellation removed
    table = engineer(flown)
    check_no_leakage([c for c in table.columns if c != "label"])
    assert table["congestion"].tolist() == [1, 1, 1]
    assert table["prev_delay"].tolist() == [0.0, 20.0, 0.0]
    assert table["tail_missing"].tolist() == [0, 0, 1]
    train, valid, test = split(table)
    assert set(train["month"]) == {1} and set(valid["month"]) == {9} and test.empty
