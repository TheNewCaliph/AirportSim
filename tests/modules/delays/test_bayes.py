"""The Bayesian network: tables, enumeration, learning and the Brier score."""

import random

import pytest

from aom.modules.delays.bayes import (
    BayesNet,
    brier_score,
    class_frequencies,
    delay_class,
    parent_combinations,
    time_of_day,
)
from aom.modules.delays.training import train
from aom.modules.delays.weather import point_mass
from aom.modules.delays.world import history, prior_spec, true_spec


def test_every_row_sums_to_one() -> None:
    for spec in (true_spec(), prior_spec()):
        net = BayesNet(spec)
        net.check()
        for variable in "WTCID":
            for parents in parent_combinations(variable):
                assert sum(net.row(variable, parents)) == pytest.approx(1.0)


def test_row_that_does_not_sum_to_one_is_rejected_at_load() -> None:
    spec = dict(prior_spec())
    spec["I"] = (((), (0.7, 0.4)),)
    with pytest.raises(ValueError, match="sums to"):
        BayesNet(spec)


def test_missing_or_misshapen_tables_rejected() -> None:
    spec = dict(true_spec())
    del spec["D"]
    with pytest.raises(ValueError, match="missing"):
        BayesNet(spec)
    spec = dict(true_spec())
    spec["I"] = (((), (1.0,)),)
    with pytest.raises(ValueError, match="wrong length"):
        BayesNet(spec)


def test_enumeration_matches_a_hand_worked_example() -> None:
    """Storm, inbound late, everything else summed out.

    P(D | W=storm, I=late) = sum over T, C of P(T) P(C|T,W) P(D|W,C,I), normalised.
    The tables are small enough to write out the sum by hand.
    """
    net = BayesNet(true_spec())
    p_t = (12 / 24, 5 / 24, 7 / 24)
    high = (0.70, 0.60, 0.80)  # P(C=high | T, storm) for morning, midday, evening
    p_high = sum(p_t[t] * high[t] for t in range(3))
    p_low = 1.0 - p_high
    low_row = (0.18, 0.37, 0.45)  # P(D | storm, low, late)
    high_row = (0.08, 0.27, 0.65)  # P(D | storm, high, late)
    expected = tuple(p_low * low_row[d] + p_high * high_row[d] for d in range(3))
    got = net.delay_distribution(weather=2, inbound=1)
    assert got == pytest.approx(expected)
    assert sum(got) == pytest.approx(1.0)


def test_observing_more_changes_the_answer_in_the_right_direction() -> None:
    net = BayesNet(true_spec())
    calm = net.delay_distribution(weather=0, inbound=0)
    storm = net.delay_distribution(weather=2, inbound=1)
    assert storm[2] > calm[2]
    assert storm[0] < calm[0]


def test_weather_prior_replaces_p_w() -> None:
    net = BayesNet(true_spec())
    sure_storm = net.delay_distribution(weather_prior=point_mass(2))
    assert sure_storm == pytest.approx(net.delay_distribution(weather=2))
    mix = net.delay_distribution(weather_prior=(0.5, 0.5, 0.0))
    clear = net.delay_distribution(weather=0)
    rain = net.delay_distribution(weather=1)
    for d in range(3):
        assert mix[d] == pytest.approx(0.5 * clear[d] + 0.5 * rain[d])


def test_unknown_inbound_uses_the_prior() -> None:
    net = BayesNet(true_spec())
    unknown = net.delay_distribution(weather=1, time=1)
    on_time = net.delay_distribution(weather=1, time=1, inbound=0)
    late = net.delay_distribution(weather=1, time=1, inbound=1)
    for d in range(3):
        assert unknown[d] == pytest.approx(0.75 * on_time[d] + 0.25 * late[d])


def test_expected_delay_uses_typical_minutes() -> None:
    net = BayesNet(true_spec())
    assert net.expected_delay((1.0, 0.0, 0.0)) == 0.0
    assert net.expected_delay((0.0, 1.0, 0.0)) == 35.0
    assert net.expected_delay((0.5, 0.0, 0.5)) == 45.0


def test_classes_and_time_of_day() -> None:
    assert [delay_class(m) for m in (0, 14, 15, 60, 61, 300)] == [0, 0, 1, 1, 2, 2]
    assert [time_of_day(m) for m in (0, 719, 720, 1019, 1020, 1439)] == [0, 0, 1, 1, 2, 2]


def test_learning_never_produces_a_zero_and_rows_sum_to_one() -> None:
    samples = [(0, 0, 0, 0, 0)] * 50  # only one outcome ever seen
    net = BayesNet.learn(samples)
    net.check()
    for variable in "WTCID":
        for parents in parent_combinations(variable):
            assert min(net.row(variable, parents)) > 0.0


def test_learning_recovers_the_true_tables() -> None:
    days = history(11, 400)
    samples = [s for day in days for s in day]
    learned = BayesNet.learn(samples)
    truth = BayesNet(true_spec())
    for combo in parent_combinations("D"):
        for d in range(3):
            assert learned.row("D", combo)[d] == pytest.approx(truth.row("D", combo)[d], abs=0.05)


def test_brier_score_basics() -> None:
    assert brier_score([(1.0, 0.0, 0.0)], [0]) == 0.0
    assert brier_score([(1.0, 0.0, 0.0)], [1]) == 2.0
    assert brier_score([(0.5, 0.5, 0.0), (0.0, 0.0, 1.0)], [0, 2]) == pytest.approx(0.25)
    with pytest.raises(ValueError):
        brier_score([], [])
    with pytest.raises(ValueError):
        brier_score([(1, 0, 0)], [0, 1])


def test_class_frequencies() -> None:
    assert class_frequencies([0, 0, 1, 2]) == (0.5, 0.25, 0.25)
    with pytest.raises(ValueError):
        class_frequencies([])


@pytest.mark.parametrize("seed", [1, 7, 42])
def test_learned_net_beats_the_historical_average_on_held_out_days(seed: int) -> None:
    _, report = train(seed)
    assert report.test_samples > 0
    assert report.brier_learned < report.brier_baseline
    assert report.brier_learned <= report.brier_prior + 0.02  # learning does not make it worse
    assert sum(report.baseline) == pytest.approx(1.0)


def test_training_is_deterministic() -> None:
    a, ra = train(3)
    b, rb = train(3)
    assert a.to_spec() == b.to_spec()
    assert ra == rb


def test_history_is_reproducible() -> None:
    assert history(5, 2) == history(5, 2)
    assert history(5, 2) != history(6, 2)
    assert random.Random(0) is not None
