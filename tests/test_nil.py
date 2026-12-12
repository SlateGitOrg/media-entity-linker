import inspect
import math

import pytest

from media_entity_linker.nil import (
    calibrate,
    choose_tau,
    false_attribution_rate,
    is_nil,
)


def test_nil_when_no_candidate_or_below_threshold():
    assert is_nil(None, 0.5)
    assert is_nil(0.49, 0.5)
    assert not is_nil(0.5, 0.5)


def test_false_attribution_rate_counts_only_non_clients():
    probs = [0.9, 0.8, 0.7, 0.6, 0.5, None]
    clients = [True, False, True, False, False, False]
    assert false_attribution_rate(probs, clients, 0.6) == pytest.approx(2 / 4)
    assert false_attribution_rate(probs, clients, 0.85) == 0.0
    assert false_attribution_rate([0.9], [True], 0.1) == 0.0


def test_choose_tau_is_the_smallest_value_within_budget():
    probs = [0.9, 0.8, 0.7, 0.6, 0.5]
    clients = [True, False, True, False, False]
    assert choose_tau(probs, clients, 1 / 3) == 0.7
    assert choose_tau(probs, clients, 0.0) == 0.9
    assert choose_tau(probs, clients, 1.0) == 0.5


def test_choose_tau_falls_back_above_every_probability():
    tau = choose_tau([0.9], [False], 0.0)
    assert tau > 0.9 and is_nil(0.9, tau)
    assert choose_tau([], [], 0.02) == 1.0


def test_calibrate_takes_only_train_and_dev():
    names = list(inspect.signature(calibrate).parameters)
    assert names == ["linker", "train", "dev", "far"]


def test_calibration_never_reads_the_test_split(dataset):
    from media_entity_linker.cli import run_calibrate
    from media_entity_linker.dataset import Dataset

    class Guarded(Dataset):
        @property
        def test(self):
            raise AssertionError("the test split was read during calibration")

    guarded = Guarded(
        dataset.kb, dataset.link_log, [*dataset.train.articles, *dataset.dev.articles]
    )
    linker, cal = run_calibrate(guarded, 0.02)
    assert math.isclose(linker.tau, cal.tau)


def test_calibrated_tau_meets_the_budget_on_dev(calibrated):
    _, cal = calibrated
    assert cal.dev_false_attribution_rate <= cal.budget
    assert cal.dev_non_client_mentions > 50
    assert 0.0 < cal.tau < 1.0
