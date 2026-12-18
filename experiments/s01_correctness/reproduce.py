"""Verify energy, genealogy and exact continuation at every tick."""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import replace
from pathlib import Path
from typing import Any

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
from genesis.evolution.genome import GENE_COUNT
from genesis.history.artifacts import provenance, write_json
from genesis.history.checkpoints import load_checkpoint, write_checkpoint

SEEDS = (2, 42, 2**64 - 1)
STEPS = 120
SPLIT = 37
TOLERANCE = 1e-8


def scenarios() -> dict[str, Config]:
    base = Config(
        run=RunConfig(steps=STEPS),
        world=WorldConfig(19, 13),
        terrain=TerrainConfig(kind="uniform"),
        agents=AgentConfig(initial_count=20, max_population=256, initial_energy=14.0, max_age=38),
    )
    return {
        "conservative": replace(
            base,
            resource=ResourceConfig(source_rate=0, decay=0, diffusion=0.25),
            evolution=EvolutionConfig(mutation_rate=0),
        ),
        "archipelago": replace(
            base,
            terrain=TerrainConfig(),
            evolution=EvolutionConfig(mutation_rate=0.4),
        ),
        "competition": replace(
            base,
            world=WorldConfig(1, 1),
            agents=AgentConfig(initial_count=13, max_population=13, assimilation_efficiency=1),
            evolution=EvolutionConfig(initial_mean=1, initial_std=0.05, mutation_rate=0),
            resource=ResourceConfig(initial_min=0.1, initial_max=0.1, source_rate=0, decay=0),
        ),
    }


def verify(config: Config, checkpoint: Path) -> dict[str, Any]:
    sim = SandboxSimulation(config)
    resumed = None
    fields = {name: array.copy() for name, array in vars(sim.world.conditions).items()}
    balances = {"resource": 0.0, "agent": 0.0, "combined": 0.0}
    cumulative = {"resource": 0.0, "agent": 0.0, "combined": 0.0}
    maximum_population = sim.agents.count

    def require(condition: bool, detail: str) -> None:
        if not condition:
            raise RuntimeError(f"{checkpoint.stem}, tick {sim.world.tick}: {detail}")

    for tick in range(1, STEPS + 1):
        population = sim.agents
        before_ids = population.ids[: population.count].tolist()
        before_genomes = dict(
            zip(before_ids, population.genome[: population.count].copy(), strict=True)
        )
        before_resource = float(sim.world.resource.sum())
        before_energy = float(population.energy[: population.count].sum())
        flux = sim.step()
        agent = flux.agents
        world = sim.world
        require(world.tick == tick, "clock advanced by exactly one tick")
        if resumed is not None:
            require(resumed.step() == flux, "resumed flux differs")
            require(resumed.digest() == sim.digest(), "resumed state differs")
            require(resumed.agent_ledger == sim.agent_ledger, "resumed energy ledger differs")
        if tick == SPLIT:
            write_checkpoint(checkpoint, sim)
            resumed = load_checkpoint(checkpoint).simulation()
            require(resumed.digest() == sim.digest(), "checkpoint state differs")
            require(resumed.agent_ledger == sim.agent_ledger, "checkpoint energy ledger differs")
            for name in ("environment", "agents"):
                original = getattr(sim.environment.rng, name).bit_generator.state
                restored = getattr(resumed.environment.rng, name).bit_generator.state
                require(original == restored, f"{name} RNG state differs")

        measured_resource = float(world.resource.sum())
        measured_energy = float(population.energy[: population.count].sum())
        resource_delta = math.fsum(
            [flux.environment.source, -flux.environment.sink, -agent.consumed, agent.death_recycled]
        )
        agent_delta = math.fsum(
            [
                agent.assimilated,
                -agent.basal_loss,
                -agent.movement_loss,
                -agent.reproduction_loss,
                -agent.death_recycled,
                -agent.death_loss,
            ]
        )
        for name, observed, predicted in (
            ("resource", measured_resource - before_resource, resource_delta),
            ("agent", measured_energy - before_energy, agent_delta),
            (
                "combined",
                math.fsum([measured_resource, measured_energy, -before_resource, -before_energy]),
                resource_delta + agent_delta,
            ),
        ):
            error = math.fsum([observed, -predicted])
            cumulative[name] += error
            balances[name] = max(balances[name], abs(error), abs(cumulative[name]))
            require(balances[name] < TOLERANCE, f"{name} energy balance")
        metrics = measure_sandbox(world, population, sim.agent_ledger, sim.evolution_ledger)
        for name, metric in (
            ("resource", "balance_error"),
            ("agent", "agent_balance_error"),
            ("combined", "combined_balance_error"),
        ):
            balances[name] = max(balances[name], abs(metrics[metric]))
            require(balances[name] < TOLERANCE, f"{name} ledger balance")
        if config.resource.source_rate == 0:
            require(flux.environment.source == 0, "source is disabled")
        if config.resource.decay == 0:
            require(flux.environment.sink == 0, "decay is disabled")
        require(0 <= agent.assimilated <= agent.consumed, "feeding created energy")
        require(bool(np.all(world.resource[~world.conditions.land] == 0)), "resource on water")
        require(
            bool(np.isfinite(world.resource).all() and (world.resource >= 0).all()),
            "invalid resource",
        )
        for name, original in fields.items():
            field = getattr(world.conditions, name)
            require(
                not field.flags.writeable and np.array_equal(field, original),
                f"static field {name} changed",
            )

        active = slice(0, population.count)
        x, y = population.x[active], population.y[active]
        width, height = config.world.width, config.world.height
        require(
            bool(((0 <= x) & (x < width) & (0 <= y) & (y < height)).all()), "agent outside world"
        )
        require(bool(world.conditions.land[y, x].all()), "agent on water")
        require(
            bool(
                np.isfinite(population.energy[active]).all()
                and (population.energy[active] > 0).all()
            ),
            "invalid active energy",
        )
        require(population.count <= population.capacity, "population exceeds capacity")
        maximum_population = max(maximum_population, population.count)
        ids = population.ids[active].tolist()
        require(
            len(agent.born_ids) == len(agent.parent_ids) == agent.births,
            "birth event counts differ",
        )
        require(
            len(agent.dead_ids) == len(set(agent.dead_ids)) == agent.deaths,
            "death event counts differ",
        )
        require(all(parent in before_genomes for parent in agent.parent_ids), "unknown parent")
        dead = set(agent.dead_ids)
        require(dead <= set(before_ids).union(agent.born_ids), "unknown death ID")
        require(
            ids
            == [identity for identity in before_ids + list(agent.born_ids) if identity not in dead],
            "active IDs differ from events",
        )
        require(
            population.next_id == config.agents.initial_count + sim.agent_ledger.births,
            "ID sequence differs from birth ledger",
        )
        newborns = dict(zip(agent.born_ids, agent.parent_ids, strict=True))
        genomes = population.genome[active]
        require(bool(((0 <= genomes) & (genomes <= 1)).all()), "gene outside [0,1]")
        require(
            0 <= agent.clipped_loci <= agent.mutated_loci <= GENE_COUNT * agent.births,
            "invalid mutation counts",
        )
        for index, identity in enumerate(ids):
            if identity in newborns:
                parent = newborns[identity]
                require(population.parent_ids[index] == parent, "incorrect parent ID")
                if config.evolution.mutation_rate == 0:
                    require(
                        np.array_equal(genomes[index], before_genomes[parent]),
                        "mutation-free offspring differs from parent",
                    )
            else:
                require(
                    np.array_equal(genomes[index], before_genomes[identity]),
                    "existing genome changed",
                )

    return {
        "max_abs_energy_residual": balances,
        "max_population": maximum_population,
        "final_population": sim.agents.count,
        "births": sim.agent_ledger.births,
        "deaths": sim.agent_ledger.deaths,
        "mutated_loci": sim.evolution_ledger.mutated_loci,
        "state_digest": sim.digest(),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    output = parser.parse_args().output
    output.mkdir(parents=True, exist_ok=False)
    (output / "configs").mkdir()
    results = {}
    for name, template in scenarios().items():
        for boundary in ("closed", "periodic"):
            for seed in SEEDS:
                case = f"{name}-{boundary}-{seed}"
                config = replace(
                    template, seed=seed, world=replace(template.world, boundary=boundary)
                )
                (output / "configs" / f"{case}.yaml").write_text(
                    dump_config(config), encoding="utf-8"
                )
                results[case] = verify(config, output / "checkpoints" / f"{case}.npz")
    for name in ("conservative", "archipelago"):
        cases = [result for case, result in results.items() if case.startswith(name)]
        if not all(result["births"] and result["deaths"] for result in cases):
            raise RuntimeError(f"{name} failed to exercise births and deaths")
        if not all(bool(result["mutated_loci"]) == (name == "archipelago") for result in cases):
            raise RuntimeError(f"{name} failed to exercise its mutation mode")
    report = {
        "status": "passed",
        "provenance": provenance(),
        "cases": len(results),
        "steps_per_case": STEPS,
        "resume_tick": SPLIT,
        "tolerance": TOLERANCE,
        "results": results,
    }
    write_json(output / "report.json", report)
    print(json.dumps({key: value for key, value in report.items() if key != "results"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
