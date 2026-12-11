"""The Bayesian network for departure delay (Project Scope 5.4).

Five variables, each with a few discrete values::

    W weather      clear, rain, storm           no parents
    T time of day  morning, midday, evening     no parents
    C congestion   low, high                    parents T, W
    I inbound      on time, late                no parents
    D delay        none, moderate, severe       parents W, C, I

    P(W, T, C, I, D) = P(W) P(T) P(C | T, W) P(I) P(D | W, C, I)

Inference is *enumeration* (AIMA's Enumeration-Ask): to find P(D | evidence),
sum the joint probability over every hidden variable, then normalise. With at
most 108 combinations the exact answer costs microseconds.

The conditional probability tables live in our hash table, keyed by
``(variable, parent values)``, each entry a DynamicArray of probabilities.
They can be learned by counting outcomes in history, with Laplace smoothing so
that no outcome ever gets probability zero.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence

from aom.core.dynamic_array import DynamicArray
from aom.core.hash_table import HashTable

VARIABLES: tuple[str, ...] = ("W", "T", "C", "I", "D")
VALUES: dict[str, tuple[str, ...]] = {
    "W": ("clear", "rain", "storm"),
    "T": ("morning", "midday", "evening"),
    "C": ("low", "high"),
    "I": ("on time", "late"),
    "D": ("none", "moderate", "severe"),
}
PARENTS: dict[str, tuple[str, ...]] = {
    "W": (),
    "T": (),
    "C": ("T", "W"),
    "I": (),
    "D": ("W", "C", "I"),
}
# Typical minutes of each delay class, used for the expected delay (Scope 5.4).
TYPICAL_MINUTES: tuple[float, ...] = (0.0, 35.0, 90.0)
NONE, MODERATE, SEVERE = 0, 1, 2

Sample = tuple[int, int, int, int, int]  # (W, T, C, I, D) value indices
Table = tuple[
    tuple[tuple[int, ...], tuple[float, ...]], ...
]  # rows: (parent values, probabilities)
CPTSpec = dict[str, Table]


def size_of(variable: str) -> int:
    """Number of values of a variable. O(1)."""
    return len(VALUES[variable])


def parent_combinations(variable: str) -> list[tuple[int, ...]]:
    """Every combination of the variable's parent values, in a fixed order. O(rows)."""
    combos: list[tuple[int, ...]] = [()]
    for parent in PARENTS[variable]:
        combos = [c + (v,) for c in combos for v in range(size_of(parent))]
    return combos


def time_of_day(minute: int) -> int:
    """0 morning (before noon), 1 midday (until 17:00), 2 evening. O(1)."""
    if minute < 12 * 60:
        return 0
    if minute < 17 * 60:
        return 1
    return 2


def delay_class(minutes: float) -> int:
    """0 under 15 minutes, 1 for 15-60, 2 over 60. O(1)."""
    if minutes < 15:
        return NONE
    if minutes <= 60:
        return MODERATE
    return SEVERE


class BayesNet:
    """The five-variable network with its tables in a hash table."""

    def __init__(self, spec: CPTSpec | None = None) -> None:
        """Build from ``{variable: rows}``; every row must sum to 1. O(rows)."""
        self.cpt: HashTable[tuple[str, tuple[int, ...]], DynamicArray[float]] = HashTable()
        if spec is not None:
            self.load(spec)

    # ------------------------------------------------------------------- tables

    def load(self, spec: CPTSpec) -> None:
        """Replace the tables, rejecting any row that does not sum to 1. O(rows)."""
        for variable in VARIABLES:
            if variable not in spec:
                raise ValueError(f"missing table for {variable}")
        fresh: HashTable[tuple[str, tuple[int, ...]], DynamicArray[float]] = HashTable()
        for variable in VARIABLES:
            expected = parent_combinations(variable)
            rows = spec[variable]
            if len(rows) != len(expected):
                raise ValueError(f"table {variable} needs {len(expected)} rows, got {len(rows)}")
            for parents, probs in rows:
                if parents not in expected:
                    raise ValueError(f"table {variable}: unexpected parents {parents}")
                if len(probs) != size_of(variable):
                    raise ValueError(f"table {variable}: row {parents} has the wrong length")
                total = 0.0
                for p in probs:
                    if p < 0:
                        raise ValueError(f"table {variable}: negative probability")
                    total += p
                if abs(total - 1.0) > 1e-9:
                    raise ValueError(f"table {variable}: row {parents} sums to {total}, not 1")
                fresh.put((variable, parents), DynamicArray(probs))
        self.cpt = fresh

    def row(self, variable: str, parents: tuple[int, ...]) -> DynamicArray[float]:
        """The probabilities of ``variable`` given its parents' values. O(1) average."""
        return self.cpt.get((variable, parents))

    def check(self) -> None:
        """Raise ValueError unless every stored row sums to 1. O(rows)."""
        for variable in VARIABLES:
            for parents in parent_combinations(variable):
                total = 0.0
                for p in self.row(variable, parents):
                    total += p
                if abs(total - 1.0) > 1e-9:
                    raise ValueError(f"table {variable} row {parents} sums to {total}")

    def to_spec(self) -> CPTSpec:
        """The tables as plain tuples, for saving or comparing. O(rows)."""
        spec: CPTSpec = {}
        for variable in VARIABLES:
            rows = []
            for parents in parent_combinations(variable):
                rows.append((parents, tuple(self.row(variable, parents))))
            spec[variable] = tuple(rows)
        return spec

    # ---------------------------------------------------------------- inference

    def joint(self, w: int, t: int, c: int, i: int, d: int) -> float:
        """P(W=w, T=t, C=c, I=i, D=d) from the factorisation. O(1)."""
        return (
            self.row("W", ())[w]
            * self.row("T", ())[t]
            * self.row("C", (t, w))[c]
            * self.row("I", ())[i]
            * self.row("D", (w, c, i))[d]
        )

    def delay_distribution(
        self,
        weather: int | None = None,
        time: int | None = None,
        congestion: int | None = None,
        inbound: int | None = None,
        weather_prior: Sequence[float] | None = None,
    ) -> tuple[float, float, float]:
        """P(D | evidence) by enumeration; unknown variables are summed out.

        ``weather_prior`` replaces P(W) with a forecast (the Markov chain's
        distribution at the flight's hour) when the weather itself is not
        observed. O(d^h) for h hidden variables of d values: at most 108 terms.
        """
        totals = [0.0] * size_of("D")
        for w in _range(weather, "W"):
            p_w = weather_prior[w] if weather_prior is not None else self.row("W", ())[w]
            for t in _range(time, "T"):
                for c in _range(congestion, "C"):
                    for i in _range(inbound, "I"):
                        base = (
                            p_w
                            * self.row("T", ())[t]
                            * self.row("C", (t, w))[c]
                            * self.row("I", ())[i]
                        )
                        row = self.row("D", (w, c, i))
                        for d in range(size_of("D")):
                            totals[d] += base * row[d]
        norm = 0.0
        for value in totals:
            norm += value
        if norm <= 0.0:
            raise ValueError("evidence has probability zero")
        return (totals[0] / norm, totals[1] / norm, totals[2] / norm)

    def expected_delay(self, distribution: Sequence[float]) -> float:
        """Minutes: each outcome's probability times its typical minutes. O(1)."""
        total = 0.0
        for k in range(len(distribution)):
            total += distribution[k] * TYPICAL_MINUTES[k]
        return total

    # ----------------------------------------------------------------- learning

    @classmethod
    def learn(cls, samples: Iterable[Sample], alpha: float = 1.0) -> BayesNet:
        """Estimate every table by counting, with Laplace smoothing ``alpha``.

        P(x | parents) = (count(x, parents) + alpha) / (count(parents) + alpha * values).
        No row can contain a zero, however rare the outcome. O(n + rows).
        """
        counts: HashTable[tuple[str, tuple[int, ...]], DynamicArray[float]] = HashTable()
        for variable in VARIABLES:
            for parents in parent_combinations(variable):
                counts.put((variable, parents), DynamicArray.filled(size_of(variable), 0.0))
        index = {name: pos for pos, name in enumerate(VARIABLES)}
        for sample in samples:
            for variable in VARIABLES:
                key = (variable, tuple(sample[index[p]] for p in PARENTS[variable]))
                row = counts.get(key)
                row[sample[index[variable]]] += 1.0
        spec: CPTSpec = {}
        for variable in VARIABLES:
            rows = []
            for parents in parent_combinations(variable):
                row = counts.get((variable, parents))
                total = 0.0
                for value in row:
                    total += value
                denom = total + alpha * size_of(variable)
                rows.append((parents, tuple((row[k] + alpha) / denom for k in range(len(row)))))
            spec[variable] = tuple(rows)
        return cls(spec)


def _range(value: int | None, variable: str) -> range:
    """The values to sum over: just the observed one, or all of them. O(1)."""
    if value is None:
        return range(size_of(variable))
    return range(value, value + 1)


def brier_score(predictions: Sequence[Sequence[float]], outcomes: Sequence[int]) -> float:
    """Mean over cases of the sum over classes of (p - observed)^2. Lower is better; 0 is perfect.

    A forecast that is certain and right scores 0; one that is certain and
    wrong scores 2. O(n * classes).
    """
    if len(predictions) != len(outcomes):
        raise ValueError("one outcome per prediction")
    if not predictions:
        raise ValueError("no predictions to score")
    total = 0.0
    for case in range(len(predictions)):
        for k in range(len(predictions[case])):
            observed = 1.0 if outcomes[case] == k else 0.0
            gap = predictions[case][k] - observed
            total += gap * gap
    return total / len(predictions)


def class_frequencies(outcomes: Iterable[int], classes: int = 3) -> tuple[float, ...]:
    """Share of each class among the outcomes: the "historical average" baseline. O(n)."""
    counts = [0.0] * classes
    n = 0
    for outcome in outcomes:
        counts[outcome] += 1.0
        n += 1
    if n == 0:
        raise ValueError("no outcomes")
    return tuple(c / n for c in counts)
