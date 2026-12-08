"""Learning the network's tables from simulated history, and scoring them.

The tables are learned by counting outcomes over 30 simulated days (with
Laplace smoothing) and tested on 10 further days nobody trained on. The score is
the Brier score; the yardstick is a forecaster that always predicts the
historical average of the three classes.
"""

from __future__ import annotations

from dataclasses import dataclass

from aom.modules.delays.bayes import (
    BayesNet,
    Sample,
    brier_score,
    class_frequencies,
)
from aom.modules.delays.world import history, prior_spec

TRAIN_DAYS = 30
TEST_DAYS = 10


@dataclass(frozen=True, slots=True)
class TrainingReport:
    """How well each forecaster did on the held-out days. Lower Brier is better."""

    train_samples: int
    test_samples: int
    brier_prior: float
    brier_learned: float
    brier_baseline: float
    accuracy_learned: float
    baseline: tuple[float, float, float]


def score(net: BayesNet, samples: list[Sample]) -> tuple[float, float]:
    """(Brier score, accuracy) of ``net`` on samples, with congestion hidden. O(n * 108)."""
    predictions = []
    outcomes = []
    right = 0
    for w, t, _c, i, d in samples:
        p = net.delay_distribution(weather=w, time=t, inbound=i)
        predictions.append(p)
        outcomes.append(d)
        best = 0
        for k in range(1, 3):
            if p[k] > p[best]:
                best = k
        right += 1 if best == d else 0
    return brier_score(predictions, outcomes), right / len(samples)


def train(
    seed: int, train_days: int = TRAIN_DAYS, test_days: int = TEST_DAYS
) -> tuple[BayesNet, TrainingReport]:
    """Learn the tables from history and report held-out scores. O(days * 24 * f)."""
    days = history(seed * 31 + 7, train_days + test_days)
    train_samples: list[Sample] = []
    for day in days[:train_days]:
        train_samples.extend(day)
    test_samples: list[Sample] = []
    for day in days[train_days:]:
        test_samples.extend(day)
    learned = BayesNet.learn(train_samples)
    prior = BayesNet(prior_spec())
    base = class_frequencies(s[4] for s in train_samples)
    brier_prior, _ = score(prior, test_samples)
    brier_learned, accuracy = score(learned, test_samples)
    brier_base = brier_score([base] * len(test_samples), [s[4] for s in test_samples])
    report = TrainingReport(
        len(train_samples),
        len(test_samples),
        brier_prior,
        brier_learned,
        brier_base,
        accuracy,
        (base[0], base[1], base[2]),
    )
    return learned, report
