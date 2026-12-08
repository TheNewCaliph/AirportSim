"""Time indexes over the day's flights (Project Scope 5.1).

Four AVL trees keyed by (time, flight id): departures and arrivals, each by
scheduled and by estimated time. The scheduled trees never change. A delay
deletes one key from an estimated tree and inserts the new one, so the live
boards stay in order in O(log n). Each aircraft's rotation is a linked list of
flight ids in scheduled order.
"""

from __future__ import annotations

from aom.core.avl import AVLTree
from aom.core.dynamic_array import DynamicArray
from aom.core.hash_table import HashTable
from aom.core.linked_list import SinglyLinkedList
from aom.model.entities import Flight
from aom.model.state import AirportState

TimeKey = tuple[int, str]
_LAST_ID = "￿"  # sorts after every flight id, so a range includes its end minute


class ScheduleIndexes:
    """AVL and rotation indexes built from the state."""

    def __init__(self, state: AirportState) -> None:
        """Index every flight. O(f log f)."""
        self.scheduled_departures: AVLTree[TimeKey, Flight] = AVLTree()
        self.scheduled_arrivals: AVLTree[TimeKey, Flight] = AVLTree()
        self.estimated_departures: AVLTree[TimeKey, Flight] = AVLTree()
        self.estimated_arrivals: AVLTree[TimeKey, Flight] = AVLTree()
        self._estimated_key: HashTable[str, TimeKey] = HashTable()
        self._rotations: HashTable[str, SinglyLinkedList[str]] = HashTable()
        for flight in state.flights:
            key = (flight.local_time, flight.flight_id)
            (self.scheduled_arrivals if flight.is_arrival else self.scheduled_departures).insert(
                key, flight
            )
            self.update(flight)
        for aircraft in state.aircraft:
            legs: SinglyLinkedList[str] = SinglyLinkedList()
            for leg in state.rotation(aircraft.tail):
                legs.append(leg.flight_id)
            self._rotations.put(aircraft.tail, legs)

    def _estimated(self, flight: Flight) -> AVLTree[TimeKey, Flight]:
        return self.estimated_arrivals if flight.is_arrival else self.estimated_departures

    def update(self, flight: Flight) -> None:
        """Move a flight to its current estimated time. O(log f)."""
        self.remove_estimate(flight)
        key = (flight.est_local_time, flight.flight_id)
        self._estimated(flight).insert(key, flight)
        self._estimated_key.put(flight.flight_id, key)

    def remove_estimate(self, flight: Flight) -> None:
        """Take a flight out of the live order, e.g. when cancelled. O(log f)."""
        if flight.flight_id in self._estimated_key:
            self._estimated(flight).delete(self._estimated_key.remove(flight.flight_id))

    def departing_between(self, lo: int, hi: int, estimated: bool = True) -> DynamicArray[Flight]:
        """Departures with lo <= time <= hi, in time order. O(log f + k)."""
        tree = self.estimated_departures if estimated else self.scheduled_departures
        return _in_window(tree, lo, hi)

    def arriving_between(self, lo: int, hi: int, estimated: bool = True) -> DynamicArray[Flight]:
        """Arrivals with lo <= time <= hi, in time order. O(log f + k)."""
        tree = self.estimated_arrivals if estimated else self.scheduled_arrivals
        return _in_window(tree, lo, hi)

    def rotation(self, tail: str) -> SinglyLinkedList[str]:
        """The aircraft's flight ids in scheduled order. O(1) average."""
        return self._rotations.get(tail)


def _in_window(tree: AVLTree[TimeKey, Flight], lo: int, hi: int) -> DynamicArray[Flight]:
    found: DynamicArray[Flight] = DynamicArray()
    for _, flight in tree.range((lo, ""), (hi, _LAST_ID)):
        found.append(flight)
    return found
