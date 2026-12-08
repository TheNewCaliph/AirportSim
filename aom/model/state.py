"""AirportState: the single source of truth for one simulated day.

Every module reads the day from here and changes it only through here: the
gates, the aircraft, the flights and the passengers, plus the current minute.
Nothing else keeps its own copy of a flight, so a delay written by M4 is
immediately what M2, M3 and the dashboard see.

All collections are our own: DynamicArrays hold the records in insertion
order and hash tables index them by id, so every lookup is O(1) on average.
The AVL indexes by departure and arrival time live in ``aom/modules/schedule``.
"""

from __future__ import annotations

from aom.core.dynamic_array import DynamicArray
from aom.core.hash_table import HashTable
from aom.core.sorting import merge_sort
from aom.model.entities import Aircraft, Direction, Flight, Gate, Passenger


class AirportState:
    """Everything known about the day at one airport."""

    def __init__(self, code: str, seed: int | None = None) -> None:
        self.code = code
        self.seed = seed
        self.now = 0  # current simulated minute, advanced by the engine
        self.gates: DynamicArray[Gate] = DynamicArray()
        self.aircraft: DynamicArray[Aircraft] = DynamicArray()
        self.flights: DynamicArray[Flight] = DynamicArray()
        self.passengers: DynamicArray[Passenger] = DynamicArray()
        self._gate_index: HashTable[str, Gate] = HashTable()
        self._aircraft_index: HashTable[str, Aircraft] = HashTable()
        self._flight_index: HashTable[str, Flight] = HashTable()
        self._passenger_index: HashTable[str, Passenger] = HashTable()

    # ------------------------------------------------------------------ adding

    def add_gate(self, gate: Gate) -> None:
        """Register a gate; ids must be unique. O(1) average."""
        if gate.gate_id in self._gate_index:
            raise ValueError(f"duplicate gate {gate.gate_id}")
        self._gate_index.put(gate.gate_id, gate)
        self.gates.append(gate)

    def add_aircraft(self, aircraft: Aircraft) -> None:
        """Register an aircraft; tail numbers must be unique. O(1) average."""
        if aircraft.tail in self._aircraft_index:
            raise ValueError(f"duplicate aircraft {aircraft.tail}")
        self._aircraft_index.put(aircraft.tail, aircraft)
        self.aircraft.append(aircraft)

    def add_flight(self, flight: Flight) -> None:
        """Register a flight; it must touch this airport and use a known aircraft. O(1) average."""
        if self.code not in (flight.origin, flight.destination):
            raise ValueError(f"{flight.flight_id} does not touch {self.code}")
        expected = flight.destination if flight.is_arrival else flight.origin
        if expected != self.code:
            raise ValueError(f"{flight.flight_id}: direction does not match its airports")
        if flight.flight_id in self._flight_index:
            raise ValueError(f"duplicate flight {flight.flight_id}")
        if flight.tail not in self._aircraft_index:
            raise ValueError(f"{flight.flight_id} uses unknown aircraft {flight.tail}")
        self._flight_index.put(flight.flight_id, flight)
        self.flights.append(flight)

    def add_passenger(self, passenger: Passenger) -> None:
        """Register a passenger already on their flights' manifests. O(1) average."""
        if passenger.pnr in self._passenger_index:
            raise ValueError(f"duplicate passenger {passenger.pnr}")
        self._passenger_index.put(passenger.pnr, passenger)
        self.passengers.append(passenger)

    def flight_index_chains(self) -> DynamicArray[int]:
        """Chain length of every bucket in the flight-id hash table (Inspector). O(n + b)."""
        return self._flight_index.chain_lengths()

    def flight_index_load(self) -> float:
        """Load factor of the flight-id hash table. O(1)."""
        return self._flight_index.load_factor()

    # ----------------------------------------------------------------- lookups

    def flight(self, flight_id: str) -> Flight:
        """The flight with this id. O(1) average."""
        return self._flight_index.get(flight_id)

    def gate(self, gate_id: str) -> Gate:
        """The gate with this id. O(1) average."""
        return self._gate_index.get(gate_id)

    def aircraft_by_tail(self, tail: str) -> Aircraft:
        """The aircraft with this tail number. O(1) average."""
        return self._aircraft_index.get(tail)

    def passenger(self, pnr: str) -> Passenger:
        """The passenger with this PNR. O(1) average."""
        return self._passenger_index.get(pnr)

    # ------------------------------------------------------------------- views

    def rotation(self, tail: str) -> DynamicArray[Flight]:
        """The aircraft's flights at this airport, in time order. O(f + r log r)."""
        legs = self.flights.filter(lambda f: f.tail == tail)
        merge_sort(legs, key=lambda f: f.local_time)
        return legs

    def contact_gates(self) -> DynamicArray[Gate]:
        """Gates at the terminal, in insertion order. O(g)."""
        return self.gates.filter(lambda g: not g.remote)

    def remote_stands(self) -> DynamicArray[Gate]:
        """Stands reached by bus, in insertion order. O(g)."""
        return self.gates.filter(lambda g: g.remote)

    def arrivals(self) -> DynamicArray[Flight]:
        """Flights arriving here, in insertion order. O(f)."""
        return self.flights.filter(lambda f: f.direction is Direction.ARRIVAL)

    def departures(self) -> DynamicArray[Flight]:
        """Flights departing from here, in insertion order. O(f)."""
        return self.flights.filter(lambda f: f.direction is Direction.DEPARTURE)

    def summary(self) -> str:
        """One-line description for logs and the CLI."""
        return (
            f"{self.code} seed={self.seed}: {len(self.flights)} flights "
            f"({len(self.arrivals())} arr, {len(self.departures())} dep), "
            f"{len(self.aircraft)} aircraft, {len(self.contact_gates())} gates, "
            f"{len(self.remote_stands())} remote stands, "
            f"{len(self.passengers)} passengers"
        )
