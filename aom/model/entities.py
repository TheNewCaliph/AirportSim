"""The records every module shares: flights, aircraft, gates, passengers, events.

Times are whole minutes on the home airport's clock, counted from midnight at
the start of the simulated day: 0 is 00:00, 900 is 15:00. A value below 0 is
the previous day and a value of 1440 or more is the next day; this happens
only for the far end of long flights (a 06:00 arrival from London left the
day before). The home airport never sees those times.

Records use ``slots=True``, so a typo such as ``flight.est_dpe = 5`` raises
an error instead of silently creating a new attribute.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

from aom.core.linked_list import SinglyLinkedList

MINUTES_PER_DAY = 1440


def clock(minute: int) -> str:
    """Format a minute of the day as HH:MM, with a +1 or -1 day suffix if needed."""
    day, rest = divmod(minute, MINUTES_PER_DAY)
    text = f"{rest // 60:02d}:{rest % 60:02d}"
    if day > 0:
        return f"{text}+{day}"
    if day < 0:
        return f"{text}{day}"
    return text


class AircraftSize(Enum):
    """Size class, which decides which gates can take the aircraft."""

    NARROW = "narrow"
    MID = "mid"
    WIDE = "wide"

    @property
    def rank(self) -> int:
        """0 for narrow, 1 for mid-size, 2 for wide. O(1)."""
        return _SIZE_RANK[self]

    @property
    def min_turn(self) -> int:
        """Minimum minutes on the ground for this class (Project Scope 5.1). O(1)."""
        return _MIN_TURN[self]


_SIZE_RANK = {AircraftSize.NARROW: 0, AircraftSize.MID: 1, AircraftSize.WIDE: 2}
_MIN_TURN = {AircraftSize.NARROW: 35, AircraftSize.MID: 50, AircraftSize.WIDE: 75}


class Direction(Enum):
    """Whether a flight arrives at or departs from the home airport."""

    ARRIVAL = "arrival"
    DEPARTURE = "departure"


class FlightStatus(Enum):
    """Where a flight is in its life cycle."""

    SCHEDULED = "scheduled"
    BOARDING = "boarding"
    DELAYED = "delayed"
    CANCELLED = "cancelled"
    DEPARTED = "departed"
    ARRIVED = "arrived"


class FareClass(Enum):
    """Cabin a passenger booked."""

    ECONOMY = "economy"
    BUSINESS = "business"


class EventType(Enum):
    """Everything that can happen during the day (Project Scope 4.4).

    Members are listed in tie-break order: at the same minute, an earlier
    member runs first. See ``PRIORITY``.
    """

    SCHEDULE_LOADED = "schedule_loaded"
    FLIGHT_CANCELLED = "flight_cancelled"
    DEPARTURE = "departure"
    ARRIVAL = "arrival"
    WEATHER_CHANGED = "weather_changed"
    FLIGHT_DELAYED = "flight_delayed"
    DELAY_PREDICTED = "delay_predicted"
    GATE_CHANGE_REQUESTED = "gate_change_requested"
    GATE_CONFLICT = "gate_conflict"
    GATE_ASSIGNED = "gate_assigned"
    GATE_CHANGED = "gate_changed"
    PAX_REBOOKED = "pax_rebooked"
    SLOT_SHORTAGE = "slot_shortage"
    SLOT_ALLOCATED = "slot_allocated"
    TICK = "tick"


# Lower runs first. A departure frees its gate before an arrival claims one,
# and TICK comes last so its snapshot sees everything that happened that minute.
PRIORITY: dict[EventType, int] = {
    EventType.SCHEDULE_LOADED: 1,
    EventType.FLIGHT_CANCELLED: 2,
    EventType.DEPARTURE: 3,
    EventType.ARRIVAL: 4,
    EventType.WEATHER_CHANGED: 5,
    EventType.FLIGHT_DELAYED: 6,
    EventType.DELAY_PREDICTED: 7,
    EventType.GATE_CHANGE_REQUESTED: 8,
    EventType.GATE_CONFLICT: 9,
    EventType.GATE_ASSIGNED: 10,
    EventType.GATE_CHANGED: 10,
    EventType.PAX_REBOOKED: 11,
    EventType.SLOT_SHORTAGE: 12,
    EventType.SLOT_ALLOCATED: 13,
    EventType.TICK: 14,
}


@dataclass(slots=True)
class Aircraft:
    """One airframe, identified by its tail number."""

    tail: str
    airline: str
    type_code: str
    size: AircraftSize
    seats: int
    min_turn: int  # minimum minutes on the ground between arrival and next departure

    @property
    def is_wide_body(self) -> bool:
        return self.size is AircraftSize.WIDE


@dataclass(slots=True)
class Gate:
    """A stand at the home airport.

    ``max_size`` is the largest class the stand accepts. If it is not given it
    follows ``wide_body``: wide for a wide-body stand, narrow otherwise.
    """

    gate_id: str
    terminal: str
    wide_body: bool  # can take wide-body aircraft
    customs: bool  # has passport control, needed for international flights
    remote: bool = False  # parked away from the terminal and reached by bus
    max_size: AircraftSize | None = None

    def __post_init__(self) -> None:
        if self.max_size is None:
            self.max_size = AircraftSize.WIDE if self.wide_body else AircraftSize.NARROW
        if self.wide_body != (self.max_size is AircraftSize.WIDE):
            raise ValueError(f"{self.gate_id}: wide_body does not match max_size")

    def fits(self, size: AircraftSize) -> bool:
        """Whether an aircraft of this class can use the stand. O(1)."""
        assert self.max_size is not None  # set in __post_init__
        return size.rank <= self.max_size.rank


@dataclass(slots=True)
class Flight:
    """One flight leg that arrives at or departs from the home airport.

    ``est_dep`` and ``est_arr`` start equal to the scheduled times and are the
    only times that change when delays happen.
    """

    flight_id: str
    airline: str
    tail: str
    origin: str
    destination: str
    direction: Direction
    sched_dep: int
    sched_arr: int
    international: bool
    capacity: int
    est_dep: int = -1
    est_arr: int = -1
    status: FlightStatus = FlightStatus.SCHEDULED
    gate_id: str | None = None
    manifest: SinglyLinkedList[str] = field(default_factory=SinglyLinkedList)  # passenger PNRs

    def __post_init__(self) -> None:
        if self.sched_arr <= self.sched_dep:
            raise ValueError(f"{self.flight_id}: arrival must be after departure")
        if self.est_dep == -1:
            self.est_dep = self.sched_dep
        if self.est_arr == -1:
            self.est_arr = self.sched_arr

    @property
    def local_time(self) -> int:
        """Scheduled time at the home airport: arrival time or departure time."""
        return self.sched_arr if self.direction is Direction.ARRIVAL else self.sched_dep

    @property
    def est_local_time(self) -> int:
        """Estimated time at the home airport, after any delay."""
        return self.est_arr if self.direction is Direction.ARRIVAL else self.est_dep

    @property
    def delay(self) -> int:
        """Minutes late at the home airport (0 if on time)."""
        return max(0, self.est_local_time - self.local_time)

    @property
    def booked(self) -> int:
        return len(self.manifest)

    @property
    def seats_free(self) -> int:
        return self.capacity - len(self.manifest)

    @property
    def is_arrival(self) -> bool:
        return self.direction is Direction.ARRIVAL

    def __str__(self) -> str:
        return (
            f"{self.flight_id} {self.origin}->{self.destination} "
            f"{clock(self.sched_dep)}-{clock(self.sched_arr)} [{self.tail}]"
        )


# Rebooking priority (Project Scope 5.3). M3 adds the tight-connection points,
# which depend on the day's live times.
BUSINESS_PRIORITY = 100
ASSISTANCE_PRIORITY = 80
TIGHT_CONNECTION_PRIORITY = 50


@dataclass(slots=True)
class Passenger:
    """One traveller and the flights they are booked on, in order.

    ``itinerary`` holds only flights at the home airport: one flight for a
    local passenger, an arrival then a departure for a connecting one.
    """

    pnr: str
    fare_class: FareClass
    origin: str
    destination: str
    itinerary: tuple[str, ...]
    special_assistance: bool = False
    min_connection: int = 60  # minutes needed between an arrival and the next departure

    @property
    def priority_score(self) -> int:
        """Points from class and assistance; higher is rebooked first. O(1)."""
        business = BUSINESS_PRIORITY if self.is_business else 0
        assistance = ASSISTANCE_PRIORITY if self.special_assistance else 0
        return business + assistance

    @property
    def is_connecting(self) -> bool:
        return len(self.itinerary) > 1

    @property
    def is_business(self) -> bool:
        return self.fare_class is FareClass.BUSINESS


@dataclass(slots=True)
class Event:
    """Something that happens at a given minute.

    ``seq`` is stamped by the engine when the event is queued, so events with
    the same time and priority leave in the order they arrived.
    """

    time: int
    type: EventType
    subject: str = ""  # usually a flight id, or a booking reference
    detail: str = ""  # free text for the log and dashboard
    payload: dict[str, object] = field(default_factory=dict)  # JSON-friendly values only
    seq: int = 0

    @property
    def priority(self) -> int:
        """Tie-break rank of this event's type. O(1)."""
        return PRIORITY[self.type]

    @property
    def sort_key(self) -> tuple[int, int, int]:
        """The event queue's ordering: (time, type priority, sequence). O(1)."""
        return (self.time, self.priority, self.seq)
