"""The module contract and the subscription table (Project Scope 4.5).

Modules never call each other. A module subscribes to event types, and what it
returns from ``on_event`` goes back into the engine's queue.
"""

from __future__ import annotations

import random
from collections.abc import Iterable, Iterator
from typing import Protocol

from aom.core.dynamic_array import DynamicArray
from aom.core.hash_table import HashTable
from aom.core.linked_list import SinglyLinkedList
from aom.model.entities import Event, EventType
from aom.model.state import AirportState


class Module(Protocol):
    """What the engine needs from a decision module.

    A module may also define ``initial_events(state)`` to put events in the
    queue before the day starts.
    """

    name: str
    subscribes: tuple[EventType, ...]

    def on_event(self, event: Event, state: AirportState, bus: EventBus) -> Iterable[Event] | None:
        """React to one event; return new events to schedule. Cost: the module's own."""

    def snapshot(self, state: AirportState) -> dict[str, object]:
        """Return this module's part of the dashboard state. At most O(n) in what it reports."""


class EventBus:
    """Hash table from event type to a linked list of the modules that want it."""

    def __init__(self, seed: int = 0) -> None:
        """Create a bus with the run's single random generator. O(t) for t types."""
        self.rng = random.Random(seed)
        self._modules: DynamicArray[Module] = DynamicArray()
        self._table: HashTable[EventType, SinglyLinkedList[Module]] = HashTable()
        for event_type in EventType:
            self._table.put(event_type, SinglyLinkedList())

    def register(self, module: Module) -> None:
        """Subscribe a module to its event types; names must be unique. O(m + s)."""
        for other in self._modules:
            if other.name == module.name:
                raise ValueError(f"duplicate module {module.name}")
        self._modules.append(module)
        for event_type in module.subscribes:
            self._table.get(event_type).append(module)

    def subscribers(self, event_type: EventType) -> SinglyLinkedList[Module]:
        """Modules subscribed to a type, in registration order. O(1)."""
        return self._table.get(event_type)

    def modules(self) -> Iterator[Module]:
        """Every registered module, in registration order. O(m)."""
        return iter(self._modules)

    def initial_events(self, state: AirportState) -> DynamicArray[Event]:
        """Events the modules want queued before the day starts. O(m + e)."""
        events: DynamicArray[Event] = DynamicArray()
        for module in self._modules:
            first = getattr(module, "initial_events", None)
            if first is not None:
                events.extend(first(state))
        return events


class FakeBus(EventBus):
    """A bus for testing one module alone, without the engine."""

    def deliver(self, module: Module, event: Event, state: AirportState) -> list[Event]:
        """Hand one event to one module and return what it emitted. O(k) plus the handler."""
        return list(module.on_event(event, state, self) or ())
