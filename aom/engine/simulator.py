"""The discrete-event simulation loop (Project Scope 4.6 and 5.5).

Time jumps from one event to the next. The queue is our binary min-heap keyed
by (minute, type priority, sequence number), so a run is fully determined by
the seed and the commands given to it.

The engine alone writes the facts an event states (new estimated times,
cancelled, departed, arrived) into ``AirportState`` before any module hears of
it. Modules then decide what to do about them.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable

from aom.core.hash_table import HashTable
from aom.core.heap import HeapEntry, MinHeap
from aom.engine.bus import EventBus, Module
from aom.engine.commands import Call, CallQueue, CommandQueue
from aom.engine.runlog import RunLog
from aom.engine.snapshot import Snapshot, build_snapshot
from aom.model.entities import MINUTES_PER_DAY, Event, EventType, Flight, FlightStatus
from aom.model.state import AirportState

BOARDING_WINDOW = 30  # a departure shows as boarding this many minutes before pushback
SPEEDS = (1, 10, 60)  # simulated minutes per real second on the dashboard
_FINISHED = (FlightStatus.DEPARTED, FlightStatus.ARRIVED, FlightStatus.CANCELLED)

Key = tuple[int, int, int]


class Simulator:
    """Runs one day: queues events, delivers them and publishes snapshots."""

    def __init__(
        self,
        state: AirportState,
        modules: Iterable[Module] = (),
        seed: int | None = None,
        log: RunLog | None = None,
        publish: Callable[[Snapshot], None] | None = None,
    ) -> None:
        """Register the modules and queue the day's first events. O(f log f)."""
        self.state = state
        self.bus = EventBus(seed if seed is not None else (state.seed or 0))
        for module in modules:
            self.bus.register(module)
        self.commands = CommandQueue()
        self.calls = CallQueue()
        self.paused = False
        self.speed = SPEEDS[0]
        self.log = log
        self.publish = publish
        self.snapshot: Snapshot | None = None
        self._queue: MinHeap[Key, Event] = MinHeap()
        self._movement: HashTable[str, HeapEntry[Key, Event]] = HashTable()
        self._links = _rotation_links(state)
        self._seq = 0
        self.metrics: dict[str, int] = {
            "events": 0,
            "departed": 0,
            "arrived": 0,
            "delayed": 0,
            "cancelled": 0,
            "delay_minutes": 0,
            "ignored": 0,
        }

        for event in self.bus.initial_events(state):
            self.schedule(event)
        for flight in state.flights:
            self._schedule_movement(flight)
        self.schedule(Event(state.now, EventType.TICK))

    # ------------------------------------------------------------------ queueing

    def schedule(self, event: Event) -> HeapEntry[Key, Event]:
        """Queue an event; one in the past is a bug and raises. O(log q)."""
        if event.time < self.state.now:
            raise ValueError(
                f"{event.type.value} at {event.time} is before the clock ({self.state.now})"
            )
        self._seq += 1
        event.seq = self._seq
        return self._queue.push(event.sort_key, event)

    def _schedule_movement(self, flight: Flight) -> None:
        """Queue the flight's departure or arrival at its estimated time."""
        if flight.status in _FINISHED:
            return
        kind = EventType.ARRIVAL if flight.is_arrival else EventType.DEPARTURE
        when = max(flight.est_local_time, self.state.now)
        self._movement.put(flight.flight_id, self.schedule(Event(when, kind, flight.flight_id)))

    def _drop_movement(self, flight_id: str) -> None:
        try:
            entry = self._movement.remove(flight_id)
        except KeyError:
            return
        if self._queue.contains(entry):
            self._queue.remove(entry)

    def call(self, function: Call) -> None:
        """Run ``function(state)`` on the engine thread before the next event. O(1)."""
        self.calls.put(function)

    def _take_commands(self) -> None:
        for function in self.calls.drain():
            function(self.state)
        for command in self.commands.drain():
            command.time = self.state.now
            self.schedule(command)

    # ------------------------------------------------------------------- running

    def peek_time(self) -> int | None:
        """Minute of the next event, or None if the queue is empty. O(1)."""
        return None if self._queue.is_empty() else self._queue.peek().priority[0]

    def step(self) -> Event | None:
        """Process one event and return it; None when paused or finished. O(log q + work)."""
        if self.paused:
            return None
        self._take_commands()
        if self._queue.is_empty():
            return None
        event = self._queue.pop().item
        self.state.now = event.time
        if not self._apply(event):
            self.metrics["ignored"] += 1
            return event
        self.metrics["events"] += 1
        if self.log is not None and event.type is not EventType.TICK:
            self.log.event(event)
        for module in self.bus.subscribers(event.type):
            for new_event in module.on_event(event, self.state, self.bus) or ():
                self.schedule(new_event)
        if event.type is EventType.TICK:
            self._finish_tick(event.time)
        return event

    def step_minute(self) -> Snapshot | None:
        """Process events up to and including the next tick. O(e log q) for e events."""
        while True:
            event = self.step()
            if event is None:
                return None
            if event.type is EventType.TICK:
                return self.snapshot

    def run(self, until: int = MINUTES_PER_DAY - 1) -> None:
        """Process every event up to and including minute ``until``. O(e log q) plus handlers."""
        while not self.paused:
            self._take_commands()
            when = self.peek_time()
            if when is None or when > until:
                return
            self.step()

    def pause(self) -> None:
        """Stop processing events; the clock holds. O(1)."""
        self.paused = True

    def resume(self) -> None:
        """Carry on from where the clock stopped. O(1)."""
        self.paused = False

    def set_speed(self, speed: int) -> None:
        """Choose 1x, 10x or 60x playback. O(1)."""
        if speed not in SPEEDS:
            raise ValueError(f"speed must be one of {SPEEDS}")
        self.speed = speed

    def seconds_per_tick(self) -> float:
        """Real seconds the dashboard waits between ticks at this speed. O(1)."""
        return 1 / self.speed

    # ----------------------------------------------------------------- internals

    def _apply(self, event: Event) -> bool:
        """Write the event's facts into the state; False if it no longer applies."""
        kind = event.type
        if kind in (EventType.DEPARTURE, EventType.ARRIVAL):
            flight = self.state.flight(event.subject)
            if flight.status in _FINISHED:
                return False
            self._drop_movement(flight.flight_id)
            if kind is EventType.DEPARTURE:
                flight.status = FlightStatus.DEPARTED
                self.metrics["departed"] += 1
            else:
                flight.status = FlightStatus.ARRIVED
                self.metrics["arrived"] += 1
        elif kind is EventType.FLIGHT_CANCELLED:
            flight = self.state.flight(event.subject)
            if flight.status in _FINISHED:
                return False
            self._drop_movement(flight.flight_id)
            flight.status = FlightStatus.CANCELLED
            self.metrics["cancelled"] += 1
        elif kind is EventType.FLIGHT_DELAYED:
            return self._apply_delay(event)
        return True

    def _apply_delay(self, event: Event) -> bool:
        flight = self.state.flight(event.subject)
        if flight.status in _FINISHED:
            return False
        minutes = event.payload.get("minutes")
        if not isinstance(minutes, int) or minutes <= 0:
            raise ValueError(f"delay of {flight.flight_id} needs a positive number of minutes")
        flight.est_dep += minutes
        flight.est_arr += minutes
        flight.status = FlightStatus.DELAYED
        event.payload["est_dep"] = flight.est_dep
        event.payload["est_arr"] = flight.est_arr
        self.metrics["delayed"] += 1
        self.metrics["delay_minutes"] += minutes
        self._drop_movement(flight.flight_id)
        self._schedule_movement(flight)
        return True

    def _finish_tick(self, minute: int) -> None:
        for flight in self.state.departures():
            waiting = flight.status in (FlightStatus.SCHEDULED, FlightStatus.DELAYED)
            if waiting and flight.est_dep - minute <= BOARDING_WINDOW:
                flight.status = FlightStatus.BOARDING
        self.metrics["queue"] = len(self._queue)
        parts = {module.name: module.snapshot(self.state) for module in self.bus.modules()}
        self.snapshot = build_snapshot(self.state, parts, self.metrics, self._links)
        if self.log is not None:
            self.log.snapshot(self.snapshot)
        if self.publish is not None:
            self.publish(self.snapshot)
        if minute + 1 < MINUTES_PER_DAY:
            self.schedule(Event(minute + 1, EventType.TICK))


def _rotation_links(state: AirportState) -> dict[str, tuple[str | None, bool]]:
    """For each flight: its aircraft's next departure, and whether an arrival precedes it."""
    links: dict[str, tuple[str | None, bool]] = {}
    for aircraft in state.aircraft:
        legs = state.rotation(aircraft.tail)
        for i in range(len(legs)):
            leg = legs[i]
            following = legs[i + 1] if i + 1 < len(legs) else None
            next_id = None
            if leg.is_arrival and following is not None and not following.is_arrival:
                next_id = following.flight_id
            has_inbound = i > 0 and legs[i - 1].is_arrival and not leg.is_arrival
            links[leg.flight_id] = (next_id, has_inbound)
    return links
