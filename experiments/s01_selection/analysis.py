"""Inference on independent seed blocks and observation of birth cohorts."""

from __future__ import annotations

from dataclasses import dataclass, field
from math import comb

import numpy as np

from genesis.evolution.genome import GENE_COUNT, Gene, GenomeArray


@dataclass
class Cohort:
    count: int = 0
    genes: GenomeArray = field(default_factory=lambda: np.zeros(GENE_COUNT))
    parent_genes: GenomeArray = field(default_factory=lambda: np.zeros(GENE_COUNT))
    body_histogram: list[int] = field(default_factory=lambda: [0] * 10)
    first_tick: int = 0
    last_tick: int = 0

    def record(
        self, genome: GenomeArray, parent: GenomeArray | None = None, *, tick: int = 0
    ) -> None:
        if not self.count:
            self.first_tick = tick
        self.count += 1
        self.last_tick = tick
        self.genes += genome
        if parent is not None:
            self.parent_genes += parent
        body = float(genome[Gene.BODY_SIZE])
        self.body_histogram[min(int(body * 10), 9)] += 1


def exact_sign_test(differences: list[float]) -> dict[str, int | float]:
    """Two-sided exact test of sign balance, discarding zero differences."""
    positive = sum(value > 0 for value in differences)
    negative = sum(value < 0 for value in differences)
    n = positive + negative
    tail = sum(comb(n, k) for k in range(min(positive, negative) + 1))
    return {
        "positive": positive,
        "negative": negative,
        "ties": len(differences) - n,
        "p_value": min(1.0, 2 * tail / 2**n),
    }


def paired_effect(differences: list[float]) -> dict:
    """Report the median and an exact order-statistic interval for it."""
    if not differences:
        raise ValueError("paired effect needs at least one seed")
    ordered = sorted(differences)
    n = len(ordered)
    trimmed, coverage = 0, 0.0
    tail = 0
    for k in range(n // 2):
        tail += comb(n, k)
        candidate = 1 - 2 * tail / 2**n
        if candidate < 0.95:
            break
        trimmed, coverage = k + 1, candidate
    interval = [ordered[trimmed - 1], ordered[-trimmed]] if trimmed else None
    return {
        "seed_count": n,
        "median": float(np.median(ordered)),
        "median_interval": interval,
        "interval_coverage": coverage if interval is not None else None,
        **exact_sign_test(ordered),
    }


def body_shift(cohorts: dict[int, Cohort], endpoint: int) -> dict[str, float]:
    """Decompose cohort change by differential parent contribution and transmission."""
    selection = transmission = 0.0
    for generation in range(1, endpoint + 1):
        previous, current = cohorts[generation - 1], cohorts[generation]
        previous_mean = previous.genes[Gene.BODY_SIZE] / previous.count
        parent_mean = current.parent_genes[Gene.BODY_SIZE] / current.count
        child_mean = current.genes[Gene.BODY_SIZE] / current.count
        selection += float(parent_mean - previous_mean)
        transmission += float(child_mean - parent_mean)
    return {
        "change": selection + transmission,
        "differential_parent_contribution": selection,
        "transmission": transmission,
    }
