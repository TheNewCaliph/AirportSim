"""Features known before scheduled departure, built with our own structures (Scope 5.8).

* **Congestion**: departures scheduled at the same airport in the same hour of
  the same day, counted in our hash table keyed by (airport, date, hour).
* **Inbound delay**: the departure delay of the same aircraft's previous flight
  that day, found by sorting flights by (tail number, date, scheduled time)
  with our merge sort and walking each aircraft's sequence.

Only columns on the approved list may reach a model. Anything measured after
the flight left (actual departure time, taxi times, delay causes...) would let
the model peek at the answer, so :func:`check_no_leakage` fails loudly if one
appears.
"""

from __future__ import annotations

from collections.abc import Sequence

from aom.core.dynamic_array import DynamicArray
from aom.core.hash_table import HashTable
from aom.core.sorting import merge_sort

# Every column a model may use. Each is known before the scheduled departure.
APPROVED_FEATURES: tuple[str, ...] = (
    "hour",
    "day_of_week",
    "month",
    "airline",
    "origin",
    "dest",
    "distance",
    "congestion",
    "prev_delay",
    "has_prev",
    "tail_missing",
)
CATEGORICAL: tuple[str, ...] = ("airline", "origin", "dest")
NUMERIC: tuple[str, ...] = (
    "hour",
    "day_of_week",
    "month",
    "distance",
    "congestion",
    "prev_delay",
    "has_prev",
    "tail_missing",
)
# Columns that would leak the outcome: never allowed as features.
FORBIDDEN: tuple[str, ...] = (
    "DepTime",
    "DepDelay",
    "DepDelayMinutes",
    "DepDel15",
    "TaxiOut",
    "WheelsOff",
    "WheelsOn",
    "ArrTime",
    "ArrDelay",
    "CarrierDelay",
    "WeatherDelay",
    "NASDelay",
    "LateAircraftDelay",
    "label",
)
OTHER = "other"


def check_no_leakage(columns: Sequence[str]) -> None:
    """Raise ValueError if any feature column is not on the approved list. O(c)."""
    for column in columns:
        if column not in APPROVED_FEATURES:
            raise ValueError(f"column {column!r} is not an approved pre-departure feature")


def congestion(airports: Sequence[str], dates: Sequence[int], hours: Sequence[int]) -> list[int]:
    """For each flight, departures scheduled at its airport in the same hour that day.

    Two passes over our hash table: count, then look up. O(n) average.
    """
    counts: HashTable[tuple[str, int, int], int] = HashTable()
    for airport, date, hour in zip(airports, dates, hours, strict=True):
        key = (airport, date, hour)
        counts.put(key, (counts.get(key) if key in counts else 0) + 1)
    return [counts.get((a, d, h)) for a, d, h in zip(airports, dates, hours, strict=True)]


def previous_delay(
    tails: Sequence[str],
    dates: Sequence[int],
    times: Sequence[int],
    delays: Sequence[float],
) -> tuple[list[float], list[int], list[int]]:
    """(previous flight's delay, has a previous flight, tail missing) for each flight.

    Flights are sorted by (tail, date, scheduled time) with our merge sort; then
    each aircraft's day is walked in order. A missing tail number gets a
    "missing" indicator rather than a made-up zero. O(n log n).
    """
    n = len(tails)
    order: DynamicArray[int] = DynamicArray(range(n))
    merge_sort(order, key=lambda i: (tails[i], dates[i], times[i]))
    prev = [0.0] * n
    has = [0] * n
    missing = [0] * n
    last = -1
    for i in order:
        tail = tails[i]
        if not tail:
            missing[i] = 1
            last = -1
            continue
        if last >= 0 and tails[last] == tail and dates[last] == dates[i]:
            previous = delays[last]
            prev[i] = previous if previous == previous else 0.0  # NaN-safe
            has[i] = 1
        last = i
    return prev, has, missing


def group_rare(values: Sequence[str], keep: Sequence[str]) -> list[str]:
    """Replace values outside ``keep`` with "other". O(n) average."""
    allowed: HashTable[str, bool] = HashTable()
    for value in keep:
        allowed.put(value, True)
    return [v if v in allowed else OTHER for v in values]
