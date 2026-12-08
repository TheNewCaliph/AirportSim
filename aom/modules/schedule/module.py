"""M1 as an engine module: announces the day and keeps the time indexes current."""

from __future__ import annotations

from aom.core.bst import BinarySearchTree
from aom.engine.bus import EventBus
from aom.engine.events import schedule_loaded
from aom.model.entities import MINUTES_PER_DAY, Event, EventType, FlightStatus, clock
from aom.model.state import AirportState
from aom.modules.schedule.indexes import ScheduleIndexes

BOARD_ROWS = 10


class ScheduleModule:
    """Owns the AVL indexes and the departures board."""

    name = "schedule"
    subscribes: tuple[EventType, ...] = (EventType.FLIGHT_DELAYED, EventType.FLIGHT_CANCELLED)

    def __init__(self) -> None:
        self.indexes: ScheduleIndexes | None = None
        self._bst_height: int | None = None

    def initial_events(self, state: AirportState) -> list[Event]:
        """Build the indexes and announce the schedule. O(f log f)."""
        self.indexes = ScheduleIndexes(state)
        return [schedule_loaded(state.now, len(state.flights))]

    def on_event(self, event: Event, state: AirportState, bus: EventBus) -> None:
        """Keep the live order right. O(log f)."""
        if self.indexes is None:
            self.indexes = ScheduleIndexes(state)
        flight = state.flight(event.subject)
        if event.type is EventType.FLIGHT_CANCELLED:
            self.indexes.remove_estimate(flight)
        elif event.type is EventType.FLIGHT_DELAYED:
            self.indexes.update(flight)

    def snapshot(self, state: AirportState) -> dict[str, object]:
        """The next departures still to go, counts by status, flights that cross midnight. O(f)."""
        if self.indexes is None:
            self.indexes = ScheduleIndexes(state)
        board: list[str] = []
        for _, flight in self.indexes.estimated_departures.range((state.now, "")):
            if len(board) == BOARD_ROWS:
                break
            if flight.status is not FlightStatus.DEPARTED:
                board.append(flight.flight_id)
        counts = {status.value: 0 for status in FlightStatus}
        overnight: list[str] = []
        for flight in state.flights:
            counts[flight.status.value] += 1
            if flight.sched_dep < 0 or flight.sched_arr >= MINUTES_PER_DAY:
                overnight.append(flight.flight_id)
        return {
            "next_departures": board,
            "status_counts": counts,
            "overnight": overnight,
            "inspector": self._inspector(state),
        }

    def _inspector(self, state: AirportState) -> dict[str, object]:
        """Our structures as they are now, for the Inspector tab. O(2^levels + b)."""
        assert self.indexes is not None
        tree = self.indexes.estimated_departures
        if self._bst_height is None:
            bst: BinarySearchTree[tuple[int, str], str] = BinarySearchTree()
            for key, flight in self.indexes.scheduled_departures.items():
                bst.insert(key, flight.flight_id)  # inserted in time order: the worst case
            self._bst_height = bst.height()
        levels = [
            [None if key is None else f"{clock(key[0])} {key[1]}" for key in row]
            for row in tree.level_order(5)
        ]
        chains = state.flight_index_chains()
        histogram = [0] * (1 + max(chains, default=0))
        for length in chains:
            histogram[length] += 1
        r = tree.rotations
        return {
            "avl_levels": levels,
            "avl_height": tree.height(),
            "avl_size": len(tree),
            "bst_height": self._bst_height,
            "rotations": {"LL": r.ll, "RR": r.rr, "LR": r.lr, "RL": r.rl},
            "hash_load": round(state.flight_index_load(), 3),
            "hash_buckets": len(chains),
            "hash_chains": histogram,
        }
