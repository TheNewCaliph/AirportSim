"""Sorted boards for the dashboard, using our own sorts (Project Scope 5.1)."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from aom.core.dynamic_array import DynamicArray
from aom.core.searching import lower_bound
from aom.core.sorting import (
    bubble_sort,
    insertion_sort,
    merge_sort,
    quick_sort,
    selection_sort,
)
from aom.model.entities import Flight
from aom.model.state import AirportState

ALGORITHMS: dict[str, Callable[..., None]] = {
    "insertion": insertion_sort,
    "selection": selection_sort,
    "bubble": bubble_sort,
    "merge": merge_sort,
    "quick": quick_sort,
}


def sorted_flights(
    flights: DynamicArray[Flight], key: Callable[[Flight], Any], algorithm: str = "merge"
) -> DynamicArray[Flight]:
    """A sorted copy using the chosen algorithm. O(n log n) merge and quick, O(n^2) the rest."""
    copy = flights.copy()
    ALGORITHMS[algorithm](copy, key=key)
    return copy


def _time_key(flight: Flight) -> tuple[int, str]:
    return (flight.est_local_time, flight.flight_id)


def departure_board(state: AirportState, algorithm: str = "merge") -> DynamicArray[Flight]:
    """Departures by estimated time. O(f log f) with merge or quick sort."""
    return sorted_flights(state.departures(), _time_key, algorithm)


def arrival_board(state: AirportState, algorithm: str = "merge") -> DynamicArray[Flight]:
    """Arrivals by estimated time. O(f log f) with merge or quick sort."""
    return sorted_flights(state.arrivals(), _time_key, algorithm)


def resort_after_delays(board: DynamicArray[Flight]) -> None:
    """Restore a nearly sorted board in place. Close to O(f) after a few delays."""
    insertion_sort(board, key=_time_key)


def by_airline(state: AirportState) -> DynamicArray[Flight]:
    """Grouped by airline, in time order within each (merge sort is stable). O(f log f)."""
    ordered = sorted_flights(state.flights, _time_key)
    merge_sort(ordered, key=lambda f: f.airline)
    return ordered


def by_gate(state: AirportState) -> DynamicArray[Flight]:
    """Grouped by gate, in time order within each; unassigned flights first. O(f log f)."""
    ordered = sorted_flights(state.flights, _time_key)
    merge_sort(ordered, key=lambda f: f.gate_id or "")
    return ordered


def first_departure_at_or_after(board: DynamicArray[Flight], minute: int) -> int:
    """Index into a departure board of the first departure from ``minute``. O(log f)."""
    return lower_bound(board, minute, key=lambda f: f.est_local_time)
