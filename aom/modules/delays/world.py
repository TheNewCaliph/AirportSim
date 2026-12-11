"""The hidden "world": what really happens, which M4 is never allowed to see.

Prediction and reality are kept apart (Project Scope 5.4). The simulator draws
each flight's actual delay from the *true* tables below. The forecaster only
ever sees evidence (weather observations, time of day, how late the inbound
aircraft is), and starts from *reasoned estimates* that differ from the truth,
so its forecasts can be wrong and the report can measure by how much.

Nothing in :mod:`aom.modules.delays.forecast` imports this module; only the
module wrapper and the tests do.
"""

from __future__ import annotations

import random
from collections.abc import Iterable

from aom.modules.delays.bayes import (
    NONE,
    VALUES,
    BayesNet,
    CPTSpec,
    Sample,
    Table,
    parent_combinations,
    time_of_day,
)
from aom.modules.delays.weather import (
    CLEAR,
    STATES,
    TRANSITIONS,
    sample_day,
    sample_next,
    stationary,
)

P_INBOUND_LATE = 0.25
HOURS = 24

# P(D | W, C, I): rows are (weather, congestion, inbound), columns none/moderate/severe.
_TRUE_DELAY: dict[tuple[int, int, int], tuple[float, float, float]] = {
    (0, 0, 0): (0.88, 0.10, 0.02),
    (0, 0, 1): (0.60, 0.32, 0.08),
    (0, 1, 0): (0.78, 0.18, 0.04),
    (0, 1, 1): (0.45, 0.40, 0.15),
    (1, 0, 0): (0.70, 0.24, 0.06),
    (1, 0, 1): (0.40, 0.42, 0.18),
    (1, 1, 0): (0.55, 0.33, 0.12),
    (1, 1, 1): (0.28, 0.44, 0.28),
    (2, 0, 0): (0.40, 0.35, 0.25),
    (2, 0, 1): (0.18, 0.37, 0.45),
    (2, 1, 0): (0.25, 0.38, 0.37),
    (2, 1, 1): (0.08, 0.27, 0.65),
}

# P(C = high | T, W): rows are (time, weather).
_TRUE_HIGH: dict[tuple[int, int], float] = {
    (0, 0): 0.25,
    (0, 1): 0.45,
    (0, 2): 0.70,
    (1, 0): 0.15,
    (1, 1): 0.35,
    (1, 2): 0.60,
    (2, 0): 0.40,
    (2, 1): 0.60,
    (2, 2): 0.80,
}

# Share of the day's hours in each time-of-day band (12 morning, 5 midday, 7 evening).
_TIME_SHARE = (12 / 24, 5 / 24, 7 / 24)


def _normalised(values: tuple[float, ...]) -> tuple[float, ...]:
    total = 0.0
    for v in values:
        total += v
    return tuple(v / total for v in values)


def true_spec() -> CPTSpec:
    """The real conditional probability tables the simulated world obeys. O(rows)."""
    pi = stationary()
    spec: CPTSpec = {
        "W": (((), pi),),
        "T": (((), _TIME_SHARE),),
        "C": tuple(
            ((t, w), (1 - _TRUE_HIGH[(t, w)], _TRUE_HIGH[(t, w)]))
            for t, w in parent_combinations("C")
        ),
        "I": (((), (1 - P_INBOUND_LATE, P_INBOUND_LATE)),),
        "D": tuple(
            (combo, _TRUE_DELAY[(combo[0], combo[1], combo[2])])
            for combo in parent_combinations("D")
        ),
    }
    return spec


def prior_spec() -> CPTSpec:
    """M4's starting estimates: sensible, but not the truth. O(rows).

    Congestion depends only on the weather, the inbound aircraft is assumed
    late a little more often, and delays follow a simple additive rule instead
    of the real tables.
    """
    base = {0: (0.80, 0.15, 0.05), 1: (0.60, 0.28, 0.12), 2: (0.35, 0.35, 0.30)}
    high_c = {0: 0.30, 1: 0.40, 2: 0.55}
    delay_rows = []
    for w, c, i in parent_combinations("D"):
        none, mid, severe = base[w]
        shift = 0.08 * c + 0.12 * i
        move = min(shift, none - 0.05)
        row = _normalised((none - move, mid + move * 0.7, severe + move * 0.3))
        delay_rows.append(((w, c, i), row))
    spec: CPTSpec = {
        "W": (((), stationary()),),
        "T": (((), (0.4, 0.3, 0.3)),),
        "C": tuple(((t, w), (1 - high_c[w], high_c[w])) for t, w in parent_combinations("C")),
        "I": (((), (0.70, 0.30)),),
        "D": tuple(delay_rows),
    }
    return spec


def sample_flight_conditions(net: BayesNet, weather: int, hour: int, rng: random.Random) -> Sample:
    """Draw (W, T, C, I, D) for one flight given the weather that hour. O(1)."""
    t = time_of_day(hour * 60)
    c = _draw(net.row("C", (t, weather)), rng)
    i = _draw(net.row("I", ()), rng)
    d = _draw(net.row("D", (weather, c, i)), rng)
    return (weather, t, c, i, d)


def history(seed: int, days: int, flights_per_hour: int = 6) -> list[list[Sample]]:
    """``days`` simulated days of past records, one list of samples per day.

    Each day's weather is a Markov chain; every hour contributes
    ``flights_per_hour`` flights drawn from the true tables. O(days * 24 * f).
    """
    net = BayesNet(true_spec())
    rng = random.Random(seed)
    out: list[list[Sample]] = []
    for _ in range(days):
        weather = sample_day(rng, CLEAR, HOURS)
        day: list[Sample] = []
        for hour in range(HOURS):
            for _ in range(flights_per_hour):
                day.append(sample_flight_conditions(net, weather[hour], hour, rng))
        out.append(day)
    return out


def minutes_for(delay: int, rng: random.Random) -> int:
    """A concrete delay length for an outcome class. O(1)."""
    if delay == NONE:
        return rng.randint(0, 10)
    if delay == 1:
        return rng.randint(15, 60)
    return rng.randint(61, 150)


class World:
    """The day's real weather and the delays that really happen."""

    def __init__(self, seed: int) -> None:
        self.seed = seed
        self.net = BayesNet(true_spec())
        self.weather: list[int] = sample_day(random.Random(f"{seed}:weather"), CLEAR, HOURS)

    def state(self, hour: int) -> int:
        """True weather in an hour (0-23). O(1)."""
        return self.weather[min(max(hour, 0), HOURS - 1)]

    def inject(self, hour: int, state: int) -> None:
        """Force ``state`` in ``hour`` and re-draw the hours after it from the chain. O(24)."""
        if not 0 <= hour < HOURS:
            raise ValueError("hour must be 0-23")
        self.weather[hour] = state
        rng = random.Random(f"{self.seed}:inject:{hour}:{state}")
        for later in range(hour + 1, HOURS):
            self.weather[later] = sample_next(self.weather[later - 1], rng, TRANSITIONS)

    def intrinsic_delay(self, flight_id: str, hour: int, inbound_late: bool) -> tuple[int, int]:
        """(minutes, class) this flight suffers on its own, before knock-on effects.

        Each flight has its own random stream, so the answer does not depend on
        the order flights are asked about. O(1).
        """
        rng = random.Random(f"{self.seed}:{flight_id}")
        t = time_of_day(hour * 60)
        w = self.state(hour)
        c = _draw(self.net.row("C", (t, w)), rng)
        i = 1 if inbound_late else 0
        d = _draw(self.net.row("D", (w, c, i)), rng)
        return minutes_for(d, rng), d


def _draw(probs: Iterable[float], rng: random.Random) -> int:
    roll = rng.random()
    total = 0.0
    last = 0
    for k, p in enumerate(probs):
        total += p
        last = k
        if roll < total:
            return k
    return last


def weather_name(state: int) -> str:
    """Name of a weather state. O(1)."""
    return STATES[state]


def value_name(variable: str, index: int) -> str:
    """Name of a variable value. O(1)."""
    return VALUES[variable][index]


__all__ = [
    "World",
    "history",
    "prior_spec",
    "true_spec",
    "weather_name",
    "Table",
]
