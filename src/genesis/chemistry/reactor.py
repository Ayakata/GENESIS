"""Local, synchronous transport and composition-conserving transformations."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass

import numpy as np

from genesis.core.topology import FloatField, diffuse, diffuse_permeable

from . import STATE_VERSION
from .config import ReactorConfig


@dataclass(frozen=True)
class Rule:
    reactants: tuple[tuple[int, int], ...]
    products: tuple[tuple[int, int], ...]
    rate: float
    energy_delta: float
    mass_action: bool


@dataclass(frozen=True)
class Flux:
    source: float
    sink: float
    extents: tuple[float, ...]


@dataclass(frozen=True)
class InitialFields:
    component_names: tuple[str, ...]
    quantities: FloatField
    energy: FloatField


def _limit(available: FloatField, requested: FloatField) -> FloatField:
    ratio = np.ones_like(available)
    np.divide(available, requested, out=ratio, where=requested > available)
    return ratio


class Reactor:
    def __init__(self, config: ReactorConfig, *, initial_fields: InitialFields | None = None):
        self.config = config
        shape = (config.height, config.width)
        sequence = np.random.SeedSequence(config.seed)
        streams = sequence.spawn(len(config.components) + 1)
        self.energy = np.random.Generator(np.random.PCG64(streams[0])).uniform(
            *config.energy_initial, size=shape
        )
        self.quantities = np.stack(
            [
                np.random.Generator(np.random.PCG64(stream)).uniform(*component.initial, size=shape)
                for component, stream in zip(config.components, streams[1:], strict=True)
            ]
        )
        for field, component in zip(self.quantities, config.components, strict=True):
            if component.initial_region is not None:
                region = component.initial_region
                initial = field[region.slices].copy()
                field.fill(component.outside)
                if region.shape == "ellipse":
                    np.copyto(field[region.slices], initial, where=region.ellipse_mask())
                else:
                    field[region.slices] = initial
        self.source_slice = (
            config.energy_source_region.slices
            if config.energy_source_region is not None
            else (slice(None), slice(None))
        )
        self.active = np.ones(shape, dtype=np.bool_)
        self.tick = 0
        self.source = self.sink = 0.0
        self.component_names = tuple(component.name for component in config.components)
        if initial_fields is not None:
            if initial_fields.component_names != self.component_names:
                raise ValueError("Initial state component names or order do not match the reactor")
            for field, expected in (
                (initial_fields.quantities, self.quantities.shape),
                (initial_fields.energy, shape),
            ):
                if (
                    field.shape != expected
                    or field.dtype != np.float64
                    or not np.isfinite(field).all()
                    or np.any(field < 0)
                ):
                    raise ValueError(
                        "Initial state fields must match the grid and be finite float64"
                    )
            self.quantities = initial_fields.quantities.copy()
            self.energy = initial_fields.energy.copy()
        self.basis = tuple(
            sorted({name for component in config.components for name, _ in component.composition})
        )
        self.composition = np.array(
            [
                [dict(component.composition).get(name, 0) for component in config.components]
                for name in self.basis
            ],
            dtype=np.int64,
        )
        self.internal_energy = np.array([component.energy for component in config.components])
        indices = {name: index for index, name in enumerate(self.component_names)}
        self.diffusion_barriers = {
            index: (indices[barrier.component], barrier.strength)
            for index, component in enumerate(config.components)
            if component.diffusion
            and (barrier := component.diffusion_barrier) is not None
            and barrier.strength
        }
        rules = []
        for reaction in config.reactions:
            reactants = tuple((indices[name], count) for name, count in reaction.reactants)
            products = tuple((indices[name], count) for name, count in reaction.products)
            required = sum(self.internal_energy[idx] * count for idx, count in reactants)
            released = sum(self.internal_energy[idx] * count for idx, count in products)
            rules.append(
                Rule(
                    reactants,
                    products,
                    reaction.rate,
                    float(released - required),
                    reaction.mass_action,
                )
            )
        self.rules = tuple(rules)
        self.initial_matter = self.matter()
        self.initial_energy = self.total_energy()
        self.added = np.zeros(len(config.components), dtype=np.float64)
        self.removed = np.zeros_like(self.added)
        self.reservoir_targets: list[float | FloatField] = []
        for component in config.components:
            reservoir_region = component.reservoir_region
            if reservoir_region is None:
                self.reservoir_targets.append(component.reservoir_target)
            else:
                target = np.full(shape, component.reservoir_outside_target, dtype=np.float64)
                if reservoir_region.shape == "ellipse":
                    np.copyto(
                        target[reservoir_region.slices],
                        component.reservoir_target,
                        where=reservoir_region.ellipse_mask(),
                    )
                else:
                    target[reservoir_region.slices] = component.reservoir_target
                self.reservoir_targets.append(target)

    def matter(self) -> FloatField:
        return np.asarray(self.composition @ self.quantities.sum(axis=(1, 2)), dtype=np.float64)

    def total_energy(self) -> float:
        return float(self.energy.sum() + self.internal_energy @ self.quantities.sum(axis=(1, 2)))

    def _react(self) -> tuple[float, ...]:
        proposals = []
        requested = np.zeros_like(self.quantities)
        energy_requested = np.zeros_like(self.energy)
        for rule in self.rules:
            capacity = np.minimum.reduce(
                [self.quantities[index] / count for index, count in rule.reactants]
            )
            if rule.mass_action:
                extent = np.full_like(capacity, rule.rate)
                for index, count in rule.reactants:
                    extent *= self.quantities[index] ** count
                extent = np.minimum(extent, capacity)
            else:
                extent = capacity * rule.rate
            proposals.append(extent)
            for index, count in rule.reactants:
                requested[index] += extent * count
            if rule.energy_delta > 0:
                energy_requested += extent * rule.energy_delta

        material_limits = _limit(self.quantities, requested)
        energy_limits = _limit(self.energy, energy_requested)
        used = np.zeros_like(self.quantities)
        generated = np.zeros_like(self.quantities)
        energy_used = np.zeros_like(self.energy)
        energy_generated = np.zeros_like(self.energy)
        totals = []
        for rule, extent in zip(self.rules, proposals, strict=True):
            limits = [material_limits[index] for index, _ in rule.reactants]
            if rule.energy_delta > 0:
                limits.append(energy_limits)
            extent *= np.minimum.reduce(limits)
            totals.append(float(extent.sum()))
            for index, count in rule.reactants:
                used[index] += extent * count
            for index, count in rule.products:
                generated[index] += extent * count
            if rule.energy_delta > 0:
                energy_used += extent * rule.energy_delta
            elif rule.energy_delta < 0:
                energy_generated += extent * -rule.energy_delta

        # A saturated shared budget may overshoot by a few ulps after summation.
        self.quantities = _remainder(self.quantities, used) + generated
        self.energy = _remainder(self.energy, energy_used) + energy_generated
        return tuple(totals)

    def step(self) -> Flux:
        cfg = self.config
        permeabilities = {
            index: np.exp(-strength * self.quantities[blocker])
            for index, (blocker, strength) in self.diffusion_barriers.items()
        }
        for idx, component in enumerate(cfg.components):
            if idx in permeabilities:
                self.quantities[idx] = diffuse_permeable(
                    self.quantities[idx], permeabilities[idx], component.diffusion, cfg.boundary
                )
            elif component.diffusion:
                self.quantities[idx] = diffuse(
                    self.quantities[idx], self.active, component.diffusion, cfg.boundary
                )
            if component.reservoir_rate:
                field = self.quantities[idx]
                delta = component.reservoir_rate * (self.reservoir_targets[idx] - field)
                self.added[idx] += float(np.maximum(delta, 0).sum())
                self.removed[idx] += float(np.maximum(-delta, 0).sum())
                field += delta
        if cfg.energy_diffusion:
            self.energy = diffuse(self.energy, self.active, cfg.energy_diffusion, cfg.boundary)
        source = 0.0
        if cfg.energy_source and (
            cfg.energy_source_until is None or self.tick < cfg.energy_source_until
        ):
            field = self.energy[self.source_slice]
            field += cfg.energy_source
            source = cfg.energy_source * field.size
        loss = self.energy * cfg.energy_decay
        self.energy -= loss
        sink = float(loss.sum())
        extents = self._react() if self.rules else ()
        if not np.isfinite(self.quantities).all() or not np.isfinite(self.energy).all():
            raise RuntimeError("nonfinite reactor state")
        self.tick += 1
        self.source += source
        self.sink += sink
        return Flux(source, sink, extents)

    def digest(self) -> str:
        digest = hashlib.sha256(f"{self.config.ruleset}:{STATE_VERSION}:{self.tick}".encode())
        digest.update(json.dumps(self.component_names).encode())
        for values in (
            self.quantities,
            self.energy,
            np.array([self.initial_energy, self.source, self.sink]),
        ):
            digest.update(str(values.shape).encode())
            digest.update(values.astype("<f8", copy=False).tobytes())
        if self.config.chemistry_config_version >= 3:
            digest.update(self.added.astype("<f8", copy=False).tobytes())
            digest.update(self.removed.astype("<f8", copy=False).tobytes())
        return digest.hexdigest()


def _remainder(available: FloatField, used: FloatField) -> FloatField:
    remaining = available - used
    if np.any(remaining < -64 * np.finfo(np.float64).eps * available):
        raise RuntimeError("reaction exceeded local budget")
    return np.maximum(remaining, 0)
