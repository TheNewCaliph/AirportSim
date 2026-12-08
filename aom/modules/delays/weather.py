"""Markov weather: clear, rain and storm, hour by hour (Project Scope 5.4).

The weather moves between three states according to a transition matrix ``P``
whose row ``i`` is the distribution of tomorrow's state given today's is ``i``.
A forecast ``k`` hours ahead is the current distribution times ``P`` raised to
the power ``k``::

    pi(t + k) = pi(t) * P^k

Everything is a plain list of floats: the matrices are 3 x 3, so no library is
needed, and the code can be checked by hand.
"""

from __future__ import annotations

import random

STATES: tuple[str, ...] = ("clear", "rain", "storm")
CLEAR, RAIN, STORM = 0, 1, 2

# Rows: from; columns: to (clear, rain, storm). Scope 5.4.
TRANSITIONS: tuple[tuple[float, ...], ...] = (
    (0.85, 0.12, 0.03),
    (0.30, 0.60, 0.10),
    (0.10, 0.40, 0.50),
)

Matrix = tuple[tuple[float, ...], ...]
Distribution = tuple[float, ...]


def state_index(name: str) -> int:
    """Position of a weather name in ``STATES``; raises ValueError if unknown. O(1)."""
    for i in range(len(STATES)):
        if STATES[i] == name:
            return i
    raise ValueError(f"unknown weather state {name!r}")


def check_matrix(matrix: Matrix) -> None:
    """Reject a matrix that is not square or whose rows do not sum to 1. O(n^2)."""
    size = len(matrix)
    for row in matrix:
        if len(row) != size:
            raise ValueError("transition matrix must be square")
        total = 0.0
        for value in row:
            if value < 0:
                raise ValueError("transition probabilities cannot be negative")
            total += value
        if abs(total - 1.0) > 1e-9:
            raise ValueError(f"transition row sums to {total}, not 1")


def step(dist: Distribution, matrix: Matrix = TRANSITIONS) -> Distribution:
    """One hour on: ``dist * P``. O(n^2) for n states."""
    size = len(matrix)
    out = [0.0] * size
    for i in range(size):
        for j in range(size):
            out[j] += dist[i] * matrix[i][j]
    return tuple(out)


def matrix_multiply(a: Matrix, b: Matrix) -> Matrix:
    """The matrix product ``a * b``. O(n^3)."""
    size = len(a)
    rows = []
    for i in range(size):
        row = []
        for j in range(size):
            total = 0.0
            for k in range(size):
                total += a[i][k] * b[k][j]
            row.append(total)
        rows.append(tuple(row))
    return tuple(rows)


def matrix_power(matrix: Matrix, k: int) -> Matrix:
    """``P^k`` by repeated squaring: O(n^3 log k)."""
    if k < 0:
        raise ValueError("power must be non-negative")
    size = len(matrix)
    result: Matrix = tuple(tuple(1.0 if i == j else 0.0 for j in range(size)) for i in range(size))
    base = matrix
    while k > 0:
        if k & 1:
            result = matrix_multiply(result, base)
        base = matrix_multiply(base, base)
        k >>= 1
    return result


def forecast(dist: Distribution, hours: int, matrix: Matrix = TRANSITIONS) -> Distribution:
    """The weather distribution ``hours`` ahead of ``dist``. O(n^3 log k)."""
    power = matrix_power(matrix, hours)
    size = len(matrix)
    out = [0.0] * size
    for i in range(size):
        for j in range(size):
            out[j] += dist[i] * power[i][j]
    return tuple(out)


def point_mass(state: int, size: int = len(STATES)) -> Distribution:
    """All probability on one state. O(n)."""
    return tuple(1.0 if i == state else 0.0 for i in range(size))


def stationary(matrix: Matrix = TRANSITIONS, tolerance: float = 1e-12) -> Distribution:
    """The long-run distribution, by iterating until it stops changing. O(n^2 * iterations)."""
    size = len(matrix)
    dist: Distribution = tuple(1.0 / size for _ in range(size))
    for _ in range(10_000):
        nxt = step(dist, matrix)
        gap = 0.0
        for i in range(size):
            gap = max(gap, abs(nxt[i] - dist[i]))
        dist = nxt
        if gap < tolerance:
            break
    return dist


def sample_next(state: int, rng: random.Random, matrix: Matrix = TRANSITIONS) -> int:
    """Draw tomorrow's state given today's. O(n)."""
    roll = rng.random()
    total = 0.0
    row = matrix[state]
    for j in range(len(row)):
        total += row[j]
        if roll < total:
            return j
    return len(row) - 1


def sample_day(rng: random.Random, start: int = CLEAR, hours: int = 24) -> list[int]:
    """One day of hourly weather beginning in ``start``. O(hours)."""
    states = [start]
    for _ in range(hours - 1):
        states.append(sample_next(states[-1], rng))
    return states
