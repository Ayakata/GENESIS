"""Persist and verify independent chemistry runs."""

from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import asdict
from io import BytesIO
from pathlib import Path
from typing import Any
from zipfile import BadZipFile

import numpy as np

from genesis.chemistry import ARTIFACT_VERSION, STATE_VERSION
from genesis.chemistry.config import parse_reactor_config
from genesis.chemistry.display import ENERGY_LAYER, Scale, component_layer, update_layer_ranges
from genesis.chemistry.reactor import Flux, InitialFields, Reactor
from genesis.history.artifacts import provenance, write_json

LOG = logging.getLogger("genesis")
RELATIVE_TOLERANCE = 1e-10


def measure(reactor: Reactor, flux: Flux) -> dict[str, Any]:
    matter = reactor.matter()
    added = reactor.composition @ reactor.added
    removed = reactor.composition @ reactor.removed
    matter_error = matter - (reactor.initial_matter + added - removed)
    imported_energy = float(reactor.internal_energy @ reactor.added)
    exported_energy = float(reactor.internal_energy @ reactor.removed)
    expected_energy = (
        reactor.initial_energy + reactor.source + imported_energy - reactor.sink - exported_energy
    )
    energy = reactor.total_energy()
    error = energy - expected_energy
    if np.any(
        np.abs(matter_error) > RELATIVE_TOLERANCE * np.maximum(1, reactor.initial_matter + added)
    ):
        raise RuntimeError(f"matter balance failed at tick {reactor.tick}")
    budget = max(1.0, reactor.initial_energy + reactor.source + imported_energy)
    if abs(error) > RELATIVE_TOLERANCE * budget:
        raise RuntimeError(f"energy balance failed at tick {reactor.tick}")
    result = {
        "tick": reactor.tick,
        "matter": dict(zip(reactor.basis, matter.tolist(), strict=True)),
        "matter_error": dict(zip(reactor.basis, matter_error.tolist(), strict=True)),
        "component_totals": dict(
            zip(reactor.component_names, reactor.quantities.sum(axis=(1, 2)).tolist(), strict=True)
        ),
        "field_energy": float(reactor.energy.sum()),
        "internal_energy": energy - float(reactor.energy.sum()),
        "total_energy": energy,
        "energy_error": error,
        "source_total": reactor.source,
        "sink_total": reactor.sink,
        "source": flux.source,
        "sink": flux.sink,
        "reaction_extents": dict(
            zip((rule.name for rule in reactor.config.reactions), flux.extents, strict=True)
        ),
    }
    if reactor.config.chemistry_config_version >= 3:
        result.update(
            matter_import=dict(zip(reactor.basis, added.tolist(), strict=True)),
            matter_export=dict(zip(reactor.basis, removed.tolist(), strict=True)),
            imported_internal_energy=imported_energy,
            exported_internal_energy=exported_energy,
        )
    return result


def _snapshot(output: Path, reactor: Reactor) -> dict[str, str | int]:
    relative = Path("snapshots") / f"tick-{reactor.tick:012d}.npz"
    path = output / relative
    # Publish only fully written snapshots to the manifest.
    temporary = path.with_suffix(".tmp")
    with temporary.open("xb") as stream:
        np.savez_compressed(
            stream,
            chemistry_state_version=np.array(STATE_VERSION),
            ruleset_version=np.array(reactor.config.ruleset),
            tick=np.array(reactor.tick, dtype=np.int64),
            component_names=np.array(reactor.component_names),
            quantities=reactor.quantities,
            energy=reactor.energy,
        )
    temporary.replace(path)
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    return {"tick": reactor.tick, "path": relative.as_posix(), "file_sha256": digest}


def _read_initial_fields(payload: bytes) -> InitialFields:
    try:
        archive = np.load(BytesIO(payload), allow_pickle=False)
        if isinstance(archive, np.ndarray):
            raise ValueError("Initial state must be an NPZ archive")
        with archive:
            version = (
                archive["initial_fields_version"] if "initial_fields_version" in archive else None
            )
            if (
                set(archive.files)
                != {"initial_fields_version", "component_names", "quantities", "energy"}
                or version is None
                or version.ndim != 0
                or version.dtype.kind not in "iu"
                or version.item() != 1
            ):
                raise ValueError("Unsupported initial state format")
            names = archive["component_names"]
            if names.ndim != 1 or names.dtype.kind != "U":
                raise ValueError("Initial state component names must be a string vector")
            return InitialFields(tuple(names.tolist()), archive["quantities"], archive["energy"])
    except (BadZipFile, EOFError) as exc:
        raise ValueError("Invalid initial state archive") from exc


def run_reactor(
    config_path: Path, output: Path, *, initial_state: Path | None = None
) -> dict[str, Any]:
    config_text = config_path.read_text(encoding="utf-8")
    config = parse_reactor_config(config_text)
    payload = initial_state.read_bytes() if initial_state is not None else None
    reactor = Reactor(
        config, initial_fields=_read_initial_fields(payload) if payload is not None else None
    )
    output.mkdir(parents=True, exist_ok=False)
    (output / "snapshots").mkdir()
    (output / "config.yaml").write_text(config_text, encoding="utf-8")
    resolved = asdict(config)
    display = resolved.pop("display")
    layer_ranges: dict[str, Scale] = {}
    manifest: dict[str, Any] = {
        "chemistry_artifact_version": ARTIFACT_VERSION,
        "chemistry_state_version": STATE_VERSION,
        "ruleset_version": config.ruleset,
        "config": resolved,
        "layer_display": display,
        "layer_ranges": layer_ranges,
        "snapshots": [],
        "provenance": provenance(),
        "status": "running",
    }
    manifest_path = output / "manifest.json"
    if payload is not None:
        (output / "initial_state.npz").write_bytes(payload)
        manifest["initial_state"] = {
            "path": "initial_state.npz",
            "sha256": hashlib.sha256(payload).hexdigest(),
        }
    write_json(manifest_path, manifest)
    try:
        LOG.info("Reactor seed=%d, %d ticks", config.seed, config.steps)
        flux = Flux(0.0, 0.0, (0.0,) * len(config.reactions))
        max_matter = max_energy = 0.0
        with (output / "metrics.jsonl").open("x", encoding="utf-8") as metrics:
            for tick in range(config.steps + 1):
                if tick:
                    flux = reactor.step()
                row = measure(reactor, flux)
                max_matter = max(
                    max_matter, *(abs(value) for value in row["matter_error"].values())
                )
                max_energy = max(max_energy, abs(row["energy_error"]))
                metrics.write(json.dumps(row, allow_nan=False) + "\n")
                if tick in (0, config.steps) or (
                    config.snapshot_interval and tick % config.snapshot_interval == 0
                ):
                    manifest["snapshots"].append(_snapshot(output, reactor))
                    fields = {ENERGY_LAYER: reactor.energy}
                    fields.update(
                        (component_layer(name), field)
                        for name, field in zip(
                            reactor.component_names, reactor.quantities, strict=True
                        )
                    )
                    update_layer_ranges(layer_ranges, fields)
                    write_json(manifest_path, manifest)
        summary = {
            "state_digest": reactor.digest(),
            "snapshot_count": len(manifest["snapshots"]),
            "max_abs_matter_error": max_matter,
            "max_abs_energy_error": max_energy,
            "metrics": row,
        }
        write_json(output / "summary.json", summary)
        manifest.update(status="completed", state_digest=summary["state_digest"])
        write_json(manifest_path, manifest)
        LOG.info("Reactor completed at tick %d", reactor.tick)
        return summary
    except BaseException as exc:
        manifest.update(status="failed", error=str(exc))
        write_json(manifest_path, manifest)
        raise
