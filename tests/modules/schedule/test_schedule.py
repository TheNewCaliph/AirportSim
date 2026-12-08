"""M1: indexes, sorted views and the module (Project Scope 5.1)."""

import math
import random

import pytest

from aom.engine.events import flight_cancelled, flight_delayed
from aom.engine.simulator import Simulator
from aom.model.entities import Aircraft, AircraftSize, Direction, Flight
from aom.model.generator import DayConfig, generate_day
from aom.model.state import AirportState
from aom.modules.schedule.indexes import ScheduleIndexes
from aom.modules.schedule.module import ScheduleModule
from aom.modules.schedule.views import (
    ALGORITHMS,
    by_airline,
    by_gate,
    departure_board,
    first_departure_at_or_after,
    resort_after_delays,
)


@pytest.fixture
def day() -> AirportState:
    return generate_day(7, DayConfig(n_flights=60))


def brute(state: AirportState, lo: int, hi: int) -> list[str]:
    hits = [f for f in state.departures() if lo <= f.est_dep <= hi]
    return [f.flight_id for f in sorted(hits, key=lambda f: (f.est_dep, f.flight_id))]


def test_indexes_survive_random_delays(day: AirportState) -> None:
    indexes = ScheduleIndexes(day)
    rng = random.Random(1)
    scheduled = {f.flight_id: (f.sched_dep, f.sched_arr) for f in day.flights}
    for _ in range(300):
        flight = day.flights[rng.randrange(len(day.flights))]
        minutes = rng.randint(1, 90)
        flight.est_dep += minutes
        flight.est_arr += minutes
        indexes.update(flight)
    tree = indexes.estimated_departures
    assert len(tree) == len(day.departures())
    assert tree.height() <= 1.44 * math.log2(len(tree) + 2)
    assert list(tree.keys()) == sorted(tree.keys())
    for lo in range(0, 1800, 150):
        found = [f.flight_id for f in indexes.departing_between(lo, lo + 120)]
        assert found == brute(day, lo, lo + 120)
    assert {f.flight_id: (f.sched_dep, f.sched_arr) for f in day.flights} == scheduled


def test_arrivals_and_scheduled_windows(day: AirportState) -> None:
    indexes = ScheduleIndexes(day)
    expected = sorted((f.sched_arr, f.flight_id) for f in day.arrivals() if f.sched_arr <= 700)
    found = indexes.arriving_between(0, 700, estimated=False)
    assert [(f.sched_arr, f.flight_id) for f in found] == expected


def test_rotation_is_in_time_order(day: AirportState) -> None:
    indexes = ScheduleIndexes(day)
    for aircraft in day.aircraft:
        times = [day.flight(i).local_time for i in indexes.rotation(aircraft.tail)]
        assert times == sorted(times)


@pytest.mark.parametrize("algorithm", list(ALGORITHMS))
def test_every_sort_matches_sorted(day: AirportState, algorithm: str) -> None:
    expected = sorted(day.departures(), key=lambda f: (f.est_dep, f.flight_id))
    assert departure_board(day, algorithm).to_list() == expected


def test_grouped_views_keep_time_order(day: AirportState) -> None:
    for i, flight in enumerate(day.flights):
        flight.gate_id = day.gates[i % 3].gate_id
    for view, group in ((by_airline(day), "airline"), (by_gate(day), "gate_id")):
        keys = [(getattr(f, group), f.est_local_time) for f in view]
        assert keys == sorted(keys)


def test_resort_and_binary_search(day: AirportState) -> None:
    board = departure_board(day)
    board[0].est_dep += 600
    resort_after_delays(board)
    assert board.to_list() == departure_board(day).to_list()
    i = first_departure_at_or_after(board, 840)
    assert all(f.est_dep < 840 for f in board.to_list()[:i])
    assert all(f.est_dep >= 840 for f in board.to_list()[i:])


def test_duplicate_flight_id_is_rejected(day: AirportState) -> None:
    with pytest.raises(ValueError, match="duplicate flight"):
        day.add_flight(day.flights[0])


def test_overnight_flight_with_no_passengers_is_valid() -> None:
    state = AirportState("KHI", 1)
    state.add_aircraft(Aircraft("AP-BAA", "PK", "A320", AircraftSize.NARROW, 174, 35))
    state.add_flight(
        Flight("PK1", "PK", "AP-BAA", "KHI", "LHE", Direction.DEPARTURE, 1400, 1505, False, 174)
    )
    snapshot = ScheduleModule().snapshot(state)
    assert snapshot["overnight"] == ["PK1"]
    assert state.flight("PK1").booked == 0


def test_module_follows_delays_and_cancellations(day: AirportState) -> None:
    module = ScheduleModule()
    simulator = Simulator(day, [module])
    first, second = departure_board(day)[0], departure_board(day)[1]
    simulator.schedule(flight_delayed(0, first.flight_id, 500))
    simulator.schedule(flight_cancelled(0, second.flight_id))
    simulator.run(1)
    assert module.indexes is not None
    live = [f.flight_id for f in module.indexes.departing_between(0, 3000)]
    assert second.flight_id not in live
    assert live.index(first.flight_id) > 0
    assert simulator.snapshot is not None
    board = simulator.snapshot.modules["schedule"]["next_departures"]  # type: ignore[index]
    assert len(board) == 10 and second.flight_id not in board


def test_board_skips_flights_already_gone(day: AirportState) -> None:
    module = ScheduleModule()
    simulator = Simulator(day, [module])
    first = departure_board(day)[0]
    simulator.run(first.est_dep)
    assert simulator.snapshot is not None
    board = simulator.snapshot.modules["schedule"]["next_departures"]  # type: ignore[index]
    assert first.flight_id not in board
