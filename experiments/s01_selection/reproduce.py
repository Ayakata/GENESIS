"""Run the registered S01-8 paired-seed experiment and save the cohort data."""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from genesis.agents.metrics import measure_sandbox
from genesis.agents.simulation import SandboxSimulation
from genesis.config import (
    AgentConfig,
    Config,
    EvolutionConfig,
    ResourceConfig,
    RunConfig,
    TerrainConfig,
    WorldConfig,
    dump_config,
)
from genesis.evolution.genome import GENE_NAMES
from genesis.history.artifacts import provenance, write_json

from .analysis import Cohort, body_shift, paired_effect

SEEDS = tuple(range(81001, 81017))
REPLICATION_SEEDS = tuple(range(82001, 82017))
ENDPOINT = 6
MIN_COHORT = 30


def templates() -> dict[tuple[str, str], Config]:
    base = Config(
        world=WorldConfig(24, 16, "periodic"),
        terrain=TerrainConfig(kind="uniform"),
        agents=AgentConfig(
            initial_count=96,
            max_population=3072,
            initial_energy=5,
            basal_cost=0.045,
            intake_rate=0.55,
            assimilation_efficiency=0.8,
            reproduction_threshold=8,
            offspring_energy=3,
            max_age=120,
        ),
        evolution=EvolutionConfig(initial_std=0.14, mutation_sigma=0.05),
        run=RunConfig(steps=450),
    )
    return {
        (environment, mode): replace(
            base,
            resource=ResourceConfig(source_rate=supply),
            evolution=replace(base.evolution, mutation_rate=rate),
        )
        for environment, supply in (("low", 0.14), ("high", 0.42))
        for mode, rate in (("control", 0.0), ("mutation", 0.12))
    }


def run(config: Config) -> dict:
    sim = SandboxSimulation(config)
    population = sim.agents
    living = dict.fromkeys(range(population.count), 0)
    cohorts = {0: Cohort()}
    for genome in population.genome[: population.count]:
        cohorts[0].record(genome)
    founders_digest = population.digest()
    peak = population.count
    ticks_at_capacity = 0
    max_balance_error = 0.0
    for _ in range(config.run.steps):
        previous_ids = population.ids[: population.count].copy()
        previous_genomes = population.genome[: population.count].copy()
        flux = sim.step().agents
        peak = max(peak, population.count + flux.deaths)
        ticks_at_capacity += population.count + flux.deaths == population.capacity
        ids = population.ids[: population.count]
        child_indices = np.searchsorted(ids, flux.born_ids)
        parent_indices = np.searchsorted(previous_ids, flux.parent_ids)
        births = zip(flux.born_ids, flux.parent_ids, child_indices, parent_indices, strict=True)
        for child, parent, child_index, parent_index in births:
            generation = living[child] = living[parent] + 1
            # Parents can die on the birth tick. Their genomes come from its start.
            if child_index >= len(ids) or ids[child_index] != child:
                raise RuntimeError("registered configuration unexpectedly lost a newborn")
            if generation not in cohorts:
                cohorts[generation] = Cohort()
            cohorts[generation].record(
                population.genome[child_index], previous_genomes[parent_index], tick=sim.world.tick
            )
        for identity in flux.dead_ids:
            del living[identity]
        if sim.world.tick % 10 == 0:
            metrics = measure_sandbox(sim.world, population, sim.agent_ledger, sim.evolution_ledger)
            max_balance_error = max(max_balance_error, abs(metrics["combined_balance_error"]))
    complete = all(
        generation in cohorts and cohorts[generation].count >= MIN_COHORT
        for generation in range(ENDPOINT + 1)
    )
    return {
        "seed": config.seed,
        "founders_digest": founders_digest,
        "state_digest": sim.digest(),
        "peak_population_before_deaths": peak,
        "ticks_at_capacity": ticks_at_capacity,
        "final_population": population.count,
        "births": sim.agent_ledger.births,
        "deaths": sim.agent_ledger.deaths,
        "mutated_loci": sim.evolution_ledger.mutated_loci,
        "max_sampled_combined_balance_error": max_balance_error,
        "endpoint_complete": complete,
        "body_size": body_shift(cohorts, ENDPOINT) if complete else None,
        "cohorts": [
            {
                "generation": generation,
                "count": cohort.count,
                "first_tick": cohort.first_tick,
                "last_tick": cohort.last_tick,
                "gene_means": dict(
                    zip(GENE_NAMES, (cohort.genes / cohort.count).tolist(), strict=True)
                ),
                "parent_gene_means": (
                    dict(
                        zip(GENE_NAMES, (cohort.parent_genes / cohort.count).tolist(), strict=True)
                    )
                    if generation
                    else None
                ),
                "body_size_histogram": cohort.body_histogram,
            }
            for generation, cohort in sorted(cohorts.items())
        ],
    }


def summarize(results: dict, seeds: tuple[int, ...]) -> tuple[dict, list[str]]:
    problems = []
    for seed in seeds:
        rows = [row for (env, mode, key), row in results.items() if key == seed]
        if len({row["founders_digest"] for row in rows}) != 1:
            problems.append(f"seed {seed}: treatments started from different founders")
    for (environment, mode, seed), row in results.items():
        if (
            not row["endpoint_complete"]
            or not row["final_population"]
            or row["ticks_at_capacity"]
            or row["max_sampled_combined_balance_error"] >= 1e-8
        ):
            problems.append(f"{environment}/{mode}/{seed}: endpoint or integrity criterion failed")
        if bool(row["mutated_loci"]) != (mode == "mutation"):
            problems.append(f"{environment}/{mode}/{seed}: unexpected mutation count")
    if problems:
        return {}, problems
    statistics = {}
    for mode in ("mutation", "control"):
        statistics[mode] = {}
        for metric in ("change", "differential_parent_contribution", "transmission"):
            differences = [
                results["low", mode, seed]["body_size"][metric]
                - results["high", mode, seed]["body_size"][metric]
                for seed in seeds
            ]
            statistics[mode][metric] = {
                **paired_effect(differences),
                "low_minus_high_by_seed": differences,
            }
        statistics[mode]["within_environment_change"] = {
            env: paired_effect([results[env, mode, seed]["body_size"]["change"] for seed in seeds])
            for env in ("low", "high")
        }
    statistics["mutation_minus_control_change_contrast"] = paired_effect(
        [
            mutation - control
            for mutation, control in zip(
                statistics["mutation"]["change"]["low_minus_high_by_seed"],
                statistics["control"]["change"]["low_minus_high_by_seed"],
                strict=True,
            )
        ]
    )
    return statistics, problems


def supports_replication(statistics: dict, results: dict, seeds: tuple[int, ...]) -> bool:
    for mode in ("mutation", "control"):
        for env in ("low", "high"):
            effect = statistics[mode]["within_environment_change"][env]
            parents = [
                results[env, mode, seed]["body_size"]["differential_parent_contribution"]
                for seed in seeds
            ]
            if effect["p_value"] >= 0.05 or effect["median"] >= 0 or np.median(parents) >= 0:
                return False
    return True


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--jobs", type=int, choices=range(1, 9), default=1)
    parser.add_argument("--replicate", action="store_true", help="run the independent replication")
    args = parser.parse_args()
    output = args.output
    output.mkdir(parents=True, exist_ok=False)
    (output / "configs").mkdir()
    scenarios = templates()
    for (env, mode), config in scenarios.items():
        (output / "configs" / f"{env}-{mode}.yaml").write_text(
            dump_config(config), encoding="utf-8"
        )
    seeds = REPLICATION_SEEDS if args.replicate else SEEDS
    keys = [(env, mode, seed) for env, mode in scenarios for seed in seeds]
    configs = [replace(scenarios[env, mode], seed=seed) for env, mode, seed in keys]
    if args.jobs == 1:
        results = dict(zip(keys, map(run, configs), strict=True))
    else:
        with ProcessPoolExecutor(max_workers=args.jobs, mp_context=get_context("spawn")) as workers:
            results = dict(zip(keys, workers.map(run, configs), strict=True))
    statistics, problems = summarize(results, seeds)
    replay_case = ("low", "mutation", seeds[0])
    repeat = run(configs[keys.index(replay_case)]) == results[replay_case]
    if not repeat:
        problems.append("exact repeat differs")
    supported = False
    if not problems and args.replicate:
        supported = supports_replication(statistics, results, seeds)
    elif not problems:
        primary = statistics["mutation"]["change"]
        control = statistics["control"]["change"]
        parents = statistics["mutation"]["differential_parent_contribution"]
        supported = (
            primary["p_value"] < 0.05
            and control["p_value"] < 0.05
            and primary["median"] * control["median"] > 0
            and primary["median"] * parents["median"] > 0
        )
    report = {
        "status": "invalid" if problems else "supported" if supported else "inconclusive",
        "provenance": provenance(),
        "design": {
            "seeds": seeds,
            "steps": configs[0].run.steps,
            "endpoint_generation": ENDPOINT,
            "minimum_birth_cohort": MIN_COHORT,
            "primary": (
                "body_size decline from founders to G6 in each environment and mutation mode"
                if args.replicate
                else "body_size, change from founders to G6, low minus high, mutation enabled"
            ),
        },
        "exact_repeat": repeat,
        "problems": problems,
        "statistics": statistics,
        "runs": [
            {"environment": env, "mode": mode, **row} for (env, mode, _), row in results.items()
        ],
    }
    write_json(output / "report.json", report)
    print(json.dumps({key: value for key, value in report.items() if key != "runs"}, indent=2))
    return 2 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
