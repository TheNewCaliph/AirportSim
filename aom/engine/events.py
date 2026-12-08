"""Builders for the events that carry data, so every payload has one spelling.

The event types and their tie-break order live in ``aom.model.entities``.
Payloads hold JSON-friendly values only, because every event is written to the
run log.
"""

from __future__ import annotations

from aom.model.entities import Event, EventType


def schedule_loaded(time: int, flight_count: int) -> Event:
    """The day's flights are ready. O(1)."""
    return Event(time, EventType.SCHEDULE_LOADED, payload={"flights": flight_count})


def flight_delayed(time: int, flight_id: str, minutes: int, cause: str = "") -> Event:
    """Make a flight ``minutes`` later than its current estimate. O(1).

    The engine turns ``minutes`` into the new ``est_dep`` and ``est_arr``
    before any module sees the event.
    """
    return Event(time, EventType.FLIGHT_DELAYED, flight_id, cause, {"minutes": minutes})


def flight_cancelled(time: int, flight_id: str, cause: str = "") -> Event:
    """Cancel a flight. O(1)."""
    return Event(time, EventType.FLIGHT_CANCELLED, flight_id, cause)


def gate_change_requested(time: int, flight_id: str, gate_id: str) -> Event:
    """A user asks to move a flight to another gate. O(1)."""
    return Event(time, EventType.GATE_CHANGE_REQUESTED, flight_id, payload={"gate": gate_id})


def undo_gate_change(time: int) -> Event:
    """A user asks to take back the last manual gate move. O(1)."""
    return Event(time, EventType.GATE_CHANGE_REQUESTED, payload={"undo": True})


def gate_conflict(time: int, gate_id: str, flight_ids: list[str], turn_ids: list[str]) -> Event:
    """Two or more turns now overlap on one gate. O(k) for k flights."""
    return Event(
        time,
        EventType.GATE_CONFLICT,
        flight_ids[0] if flight_ids else "",
        gate_id,
        {"gate": gate_id, "flights": flight_ids, "turns": turn_ids},
    )


def gate_assigned(time: int, flight_id: str, gate_id: str, turn_id: str) -> Event:
    """A flight has been given its first gate. O(1)."""
    return Event(
        time, EventType.GATE_ASSIGNED, flight_id, gate_id, {"gate": gate_id, "turn": turn_id}
    )


def gate_changed(time: int, flight_id: str, gate_id: str, old: str, manual: bool = False) -> Event:
    """A flight has been moved from ``old`` to ``gate_id``. O(1)."""
    return Event(
        time,
        EventType.GATE_CHANGED,
        flight_id,
        gate_id,
        {"gate": gate_id, "old": old, "manual": manual},
    )


def weather_changed(time: int, hour: int, state: str, source: str = "world") -> Event:
    """The weather in ``hour`` (0-23) is ``state``; ``source`` is "world" or "user". O(1)."""
    return Event(
        time,
        EventType.WEATHER_CHANGED,
        detail=state,
        payload={"hour": hour, "state": state, "source": source},
    )


def delay_predicted(
    time: int,
    flight_id: str,
    probabilities: tuple[float, float, float],
    expected: float,
    model: str,
) -> Event:
    """M4's forecast for one flight. ``probability`` is P(delay of 15 minutes or more). O(1)."""
    late = round(probabilities[1] + probabilities[2], 4)
    return Event(
        time,
        EventType.DELAY_PREDICTED,
        flight_id,
        model,
        {
            "probability": late,
            "expected": round(expected, 1),
            "distribution": [round(p, 4) for p in probabilities],
            "model": model,
        },
    )


def slot_shortage(time: int, start: int, end: int, capacity: int, flights: list[str]) -> Event:
    """A storm leaves ``capacity`` departure slots in [``start``, ``end``) for them. O(k)."""
    return Event(
        time,
        EventType.SLOT_SHORTAGE,
        detail="storm",
        payload={"start": start, "end": end, "capacity": capacity, "flights": flights},
    )
