"""Thread-safe queue of user commands from the dashboard to the engine."""

from __future__ import annotations

import threading
from collections.abc import Callable

from aom.core.queues import Queue
from aom.model.entities import Event
from aom.model.state import AirportState

Call = Callable[[AirportState], None]


class CommandQueue:
    """Our linked-list queue guarded by a lock.

    The dashboard thread puts commands in; the engine thread drains them before
    each event, so a command enters the simulation as an ordinary event.
    """

    def __init__(self) -> None:
        """Create an empty queue. O(1)."""
        self._items: Queue[Event] = Queue()
        self._lock = threading.Lock()

    def put(self, event: Event) -> None:
        """Add a command. Its time is set when the engine takes it. O(1)."""
        with self._lock:
            self._items.enqueue(event)

    def drain(self) -> list[Event]:
        """Remove and return every waiting command, oldest first. O(k)."""
        with self._lock:
            out: list[Event] = []
            while not self._items.is_empty():
                out.append(self._items.dequeue())
            return out


class CallQueue:
    """Requests that are not events (switch an algorithm, re-run an optimiser...).

    The dashboard must never touch a module from its own thread, so it queues a
    function here and the engine thread runs it between events. Our queue
    guarded by a lock, like :class:`CommandQueue`.
    """

    def __init__(self) -> None:
        """Create an empty queue. O(1)."""
        self._items: Queue[Call] = Queue()
        self._lock = threading.Lock()

    def put(self, call: Call) -> None:
        """Ask the engine to run ``call(state)`` before its next event. O(1)."""
        with self._lock:
            self._items.enqueue(call)

    def drain(self) -> list[Call]:
        """Remove and return every waiting call, oldest first. O(k)."""
        with self._lock:
            out: list[Call] = []
            while not self._items.is_empty():
                out.append(self._items.dequeue())
            return out
