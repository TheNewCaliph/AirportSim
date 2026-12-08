"""The immutable picture of the airport published every tick (Project Scope 4.7).

The dashboard only ever sees these records, never ``AirportState``, so the two
threads share nothing that can change.

``flight_phase`` says where an aircraft is on the field, which is what the
airport view animates. It is a pure function, testable without a screen.

Optional keys the builder reads from module snapshots:

* ``delays``: ``weather`` (str) and ``probability`` (flight id -> float)
* ``slots``: ``holds`` (flight id -> take-off minute)
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from types import MappingProxyType

from aom.model.entities import Flight, FlightStatus
from aom.model.state import AirportState

# Minutes each ground phase lasts (simplified).
APPROACH = 15
LANDING_BEFORE = 2
LANDING_AFTER = 1
TAXI_IN = 8
PUSHBACK = 4
TAXI_OUT = 10
TAKE_OFF = 2


@dataclass(frozen=True, slots=True)
class FlightView:
    """One flight as the dashboard sees it."""

    flight_id: str
    airline: str
    tail: str
    origin: str
    destination: str
    arrival: bool
    scheduled: int
    estimated: int
    delay: int
    status: str
    gate_id: str | None
    delay_probability: float | None
    phase: str | None
    progress: float


@dataclass(frozen=True, slots=True)
class Snapshot:
    """Everything the dashboard draws for one minute."""

    clock: int
    weather: str
    flights: tuple[FlightView, ...]
    modules: Mapping[str, object]
    metrics: Mapping[str, int]


def freeze(value: object) -> object:
    """A read-only copy: mappings become proxies, sequences tuples. O(n)."""
    if isinstance(value, Mapping):
        return MappingProxyType({k: freeze(v) for k, v in value.items()})
    if isinstance(value, Iterable) and not isinstance(value, str | bytes):
        return tuple(freeze(v) for v in value)
    return value


def _step(now: int, start: int, end: int) -> float:
    return round((now - start) / (end - start), 3)


def flight_phase(
    flight: Flight,
    now: int,
    next_departure: int | None = None,
    has_inbound: bool = False,
    hold_until: int | None = None,
) -> tuple[str | None, float]:
    """Where this leg's aircraft is at minute ``now``, and how far through. O(1).

    An arriving leg owns the aircraft from the approach until its next
    departure (``next_departure``) pushes back. A departing leg shows at the
    gate before pushback only if no arrival brought the aircraft in
    (``has_inbound`` false), so one aircraft is never drawn twice. Returns
    ``(None, 0.0)`` when the aircraft is not on the field.
    """
    if flight.status is FlightStatus.CANCELLED:
        return None, 0.0

    if flight.is_arrival:
        touch = flight.est_arr
        landing, taxi, gate = touch - LANDING_BEFORE, touch + LANDING_AFTER, touch + LANDING_AFTER
        gate += TAXI_IN
        if now < touch - APPROACH:
            return None, 0.0
        if now < landing:
            return "approach", _step(now, touch - APPROACH, landing)
        if now < taxi:
            return "landing", _step(now, landing, taxi)
        if now < gate:
            return "taxi_in", _step(now, taxi, gate)
        if next_departure is not None and now >= next_departure:
            return None, 0.0
        return "at_gate", 0.0

    push = flight.est_dep
    if now < push:
        return (None, 0.0) if has_inbound else ("at_gate", 0.0)
    if now < push + PUSHBACK:
        return "pushback", _step(now, push, push + PUSHBACK)
    ready = push + PUSHBACK + TAXI_OUT
    if now < ready:
        return "taxi_out", _step(now, push + PUSHBACK, ready)
    take_off = ready if hold_until is None else max(ready, hold_until)
    if now < take_off:
        return "holding", _step(now, ready, take_off)
    if now < take_off + TAKE_OFF:
        return "take_off", _step(now, take_off, take_off + TAKE_OFF)
    return None, 0.0


def build_snapshot(
    state: AirportState,
    parts: Mapping[str, dict[str, object]],
    metrics: Mapping[str, int],
    links: Mapping[str, tuple[str | None, bool]],
) -> Snapshot:
    """Freeze the state and each module's part into one record. O(f + size of parts).

    ``links`` maps a flight id to (its aircraft's next departure id, whether an
    arrival precedes it).
    """
    delays = parts.get("delays", {})
    probability = delays.get("probability", {})
    holds = parts.get("slots", {}).get("holds", {})
    assert isinstance(probability, Mapping) and isinstance(holds, Mapping)

    views: list[FlightView] = []
    for flight in state.flights:
        next_id, has_inbound = links.get(flight.flight_id, (None, False))
        next_departure = None
        if next_id is not None:
            following = state.flight(next_id)
            if following.status is not FlightStatus.CANCELLED:
                next_departure = following.est_dep
        phase, progress = flight_phase(
            flight, state.now, next_departure, has_inbound, holds.get(flight.flight_id)
        )
        views.append(
            FlightView(
                flight_id=flight.flight_id,
                airline=flight.airline,
                tail=flight.tail,
                origin=flight.origin,
                destination=flight.destination,
                arrival=flight.is_arrival,
                scheduled=flight.local_time,
                estimated=flight.est_local_time,
                delay=flight.delay,
                status=flight.status.value,
                gate_id=flight.gate_id,
                delay_probability=probability.get(flight.flight_id),
                phase=phase,
                progress=progress,
            )
        )
    modules = freeze(parts)
    assert isinstance(modules, Mapping)
    return Snapshot(
        clock=state.now,
        weather=str(delays.get("weather", "clear")),
        flights=tuple(views),
        modules=modules,
        metrics=MappingProxyType(dict(metrics)),
    )
