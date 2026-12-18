import numpy as np
import pytest

from experiments.s01_selection.analysis import Cohort, body_shift, exact_sign_test, paired_effect
from experiments.s01_selection.reproduce import run, templates
from genesis.evolution.genome import GENE_COUNT


def test_seed_sign_test_ignores_ties_and_uses_both_tails():
    assert exact_sign_test([1, 2, 3, 4, 0]) == {
        "positive": 4,
        "negative": 0,
        "ties": 1,
        "p_value": 0.125,
    }
    assert exact_sign_test([0, 0])["p_value"] == 1
    result = paired_effect(list(range(1, 17)))
    assert result["median"] == 8.5
    assert result["median_interval"] == [4, 13]
    assert 0.95 <= result["interval_coverage"] < 1


def test_cohort_decomposition_counts_transmission_separately():
    founders, children = Cohort(), Cohort()
    low, high = np.full(GENE_COUNT, 0.2), np.full(GENE_COUNT, 0.8)
    founders.record(low)
    founders.record(high)
    children.record(np.full(GENE_COUNT, 0.7), high)
    assert body_shift({0: founders, 1: children}, 1) == pytest.approx(
        {"change": 0.2, "differential_parent_contribution": 0.3, "transmission": -0.1}
    )
    assert sum(children.body_histogram) == children.count == 1


def test_control_records_birth_cohorts_and_zero_transmission():
    result = run(templates()["low", "control"])
    assert result["endpoint_complete"]
    assert result["births"] == sum(row["count"] for row in result["cohorts"][1:])
    assert result["body_size"]["transmission"] == 0
    assert result["mutated_loci"] == 0
    assert result["ticks_at_capacity"] == 0
