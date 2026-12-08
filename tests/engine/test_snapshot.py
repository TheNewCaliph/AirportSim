"""The airport view's phase function at every boundary."""

import pytest

from aom.engine.snapshot import flight_phase
from aom.model.entities import Direction, Flight, FlightStatus


def leg(direction: Direction) -> Flight:
    return Flight("PK1", "PK", "AP-BAA", "LHE", "KHI", direction, 500, 600, False, 174)


@pytest.mark.parametrize(
    ("now", "phase"),
    [
        (584, None),
        (585, "approach"),
        (598, "landing"),
        (601, "taxi_in"),
        (609, "at_gate"),
        (699, "at_gate"),
        (700, None),
    ],
)
def test_arrival_phases(now: int, phase: str | None) -> None:
    assert flight_phase(leg(Direction.ARRIVAL), now, next_departure=700)[0] == phase


@pytest.mark.parametrize(
    ("now", "phase"),
    [
        (499, "at_gate"),
        (500, "pushback"),
        (504, "taxi_out"),
        (514, "holding"),
        (530, "take_off"),
        (532, None),
    ],
)
def test_departure_phases_with_a_hold(now: int, phase: str | None) -> None:
    assert flight_phase(leg(Direction.DEPARTURE), now, hold_until=530)[0] == phase


def test_departure_with_inbound_is_not_drawn_twice() -> None:
    assert flight_phase(leg(Direction.DEPARTURE), 499, has_inbound=True) == (None, 0.0)


def test_progress_runs_from_zero_towards_one() -> None:
    assert flight_phase(leg(Direction.DEPARTURE), 500) == ("pushback", 0.0)
    assert flight_phase(leg(Direction.DEPARTURE), 502) == ("pushback", 0.5)


def test_cancelled_flight_is_not_on_the_field() -> None:
    flight = leg(Direction.DEPARTURE)
    flight.status = FlightStatus.CANCELLED
    assert flight_phase(flight, 400) == (None, 0.0)
