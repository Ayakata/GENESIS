"""Read-only projection of saved Genesis artifacts for interactive inspection."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from zipfile import BadZipFile

import numpy as np
from numpy.lib.npyio import NpzFile
from numpy.typing import NDArray

from genesis.chemistry import ARTIFACT_VERSION as CHEMISTRY_ARTIFACT_VERSION
from genesis.chemistry import STATE_VERSION as CHEMISTRY_STATE_VERSION
from genesis.chemistry.display import (
    ENERGY_LAYER,
    LayerDisplay,
    Scale,
    component_layer,
    parse_layer_display,
    parse_layer_ranges,
    update_layer_ranges,
)
from genesis.evolution.genome import GENE_NAMES

LAYERS = ("resource", "elevation", "temperature", "humidity", "light")


@dataclass(frozen=True)
class SnapshotRef:
    tick: int
    path: Path
    sha256: str | None = None


@dataclass(frozen=True)
class Frame:
    tick: int
    layers: dict[str, NDArray[np.float64]]
    land: NDArray[np.bool_]
    ids: NDArray[np.int64]
    parents: NDArray[np.int64]
    x: NDArray[np.int32]
    y: NDArray[np.int32]
    energy: NDArray[np.float64]
    age: NDArray[np.uint32]
    genome: NDArray[np.float64] | None
    gene_names: tuple[str, ...]

    def agent_index(self, identity: int) -> int | None:
        if not 0 <= identity <= np.iinfo(np.int64).max:
            return None
        index = int(np.searchsorted(self.ids, identity))
        return index if index < self.ids.size and self.ids[index] == identity else None


@dataclass
class Life:
    parent: int | None = None
    born: int | None = None
    died: int | None = None


def _member(root: Path, name: str) -> Path:
    relative = Path(name)
    if relative.is_absolute() or relative.anchor or ".." in relative.parts:
        raise ValueError(f"Недопустимый путь в записи: {name}")
    path = (root / relative).resolve()
    if not path.is_relative_to(root):
        raise ValueError(f"Файл записи находится вне каталога: {name}")
    return path


def _open_npz(path: Path) -> NpzFile:
    archive = np.load(path, allow_pickle=False)
    if not isinstance(archive, NpzFile):
        raise ValueError(f"Ожидался NPZ-снимок: {path.name}")
    return archive


def _tick(path: Path) -> int:
    with _open_npz(path) as archive:
        return int(archive["tick"].item())


def _read_events(path: Path) -> Iterator[dict[str, Any]]:
    if not path.is_file():
        return
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            event = json.loads(line)
            if not isinstance(event, dict) or event.get("event_schema_version") != 1:
                raise ValueError("Неподдерживаемый формат журнала событий")
            yield event


class Recording:
    def __init__(self, directory: Path):
        self.directory = directory.resolve(strict=True)
        try:
            manifest = json.loads(_member(self.directory, "manifest.json").read_text("utf-8"))
            if not isinstance(manifest, dict):
                raise ValueError("Неподдерживаемая версия артефактов эксперимента")
            self.chemistry = "chemistry_artifact_version" in manifest
            if self.chemistry:
                supported = manifest["chemistry_artifact_version"] == CHEMISTRY_ARTIFACT_VERSION
            else:
                supported = manifest.get("artifact_schema_version") in (1, 2, 3, 4)
            if not supported:
                raise ValueError("Неподдерживаемая версия артефактов эксперимента")
            self.layer_display: dict[str, LayerDisplay] = {}
            self.layer_ranges: dict[str, Scale] = {}
            if self.chemistry:
                display = manifest.get("layer_display", {})
                if not isinstance(display, dict):
                    raise ValueError("Некорректные подписи полей реактора")
                self.layer_display = {
                    name: parse_layer_display(row) for name, row in display.items()
                }
                self.layer_ranges = parse_layer_ranges(manifest.get("layer_ranges", {}))
            self.status = str(manifest["status"])
            self.seed = int(manifest["config"]["seed"])
            self.boundary = str(manifest["config"].get("boundary", "closed"))
            self.resumed = "resumed_from" in manifest
            refs: dict[int, SnapshotRef] = {}
            for entry in manifest.get("snapshots" if self.chemistry else "checkpoints", []):
                path = _member(self.directory, entry["path"])
                tick = int(entry["tick"])
                refs[tick] = SnapshotRef(tick, path, entry["file_sha256"])
            terminal = _member(self.directory, "final_state.npz")
            if not self.chemistry and self.status == "completed" and terminal.is_file():
                tick = _tick(terminal)
                refs.setdefault(tick, SnapshotRef(tick, terminal))
            if not refs:
                raise ValueError("В эксперименте нет сохранённых снимков")
            self.snapshots = tuple(refs[tick] for tick in sorted(refs))
            self.lives: dict[int, Life] = {}
            self.children: dict[int, list[tuple[int, int]]] = {}
            self.has_events = False
            # Absence of the journal is supported, including older artifact schemas.
            if not self.chemistry:
                self._load_lineage(_member(self.directory, "events.jsonl"))
        except (BadZipFile, KeyError, TypeError, AttributeError, EOFError) as exc:
            raise ValueError(f"Некорректная запись эксперимента: {exc}") from exc

    def _load_lineage(self, path: Path) -> None:
        for event in _read_events(path):
            self.has_events = True
            if event["type"] != "tick":
                continue
            tick = int(event["tick"])
            agents = event["agents"]
            for identity, parent in zip(agents["born_ids"], agents["parent_ids"], strict=True):
                life = self.lives.setdefault(identity, Life())
                life.born, life.parent = tick, parent
                self.children.setdefault(parent, []).append((tick, identity))
            for identity in agents["dead_ids"]:
                self.lives.setdefault(identity, Life()).died = tick

    def load_frame(self, index: int) -> Frame:
        ref = self.snapshots[index]
        try:
            with ref.path.open("rb") as stream:
                if ref.sha256 is not None:
                    digest = hashlib.file_digest(stream, "sha256").hexdigest()
                    if digest != ref.sha256:
                        raise ValueError(f"Контрольная сумма снимка не совпадает: {ref.path.name}")
                    stream.seek(0)
                archive = np.load(stream, allow_pickle=False)
                if not isinstance(archive, NpzFile):
                    raise ValueError(f"Ожидался NPZ-снимок: {ref.path.name}")
                with archive:
                    frame = _chemistry_frame(archive) if self.chemistry else _frame(archive)
        except (BadZipFile, KeyError, TypeError, AttributeError, EOFError) as exc:
            raise ValueError(f"Некорректный снимок {ref.path.name}: {exc}") from exc
        if frame.tick != ref.tick:
            raise ValueError(f"Тик снимка отличается от описания: {ref.path.name}")
        return frame

    def scan_layer_ranges(self) -> Iterator[int]:
        """Cache extrema only after a complete scan of the opened snapshot set."""
        ranges: dict[str, Scale] = {}
        for index in range(len(self.snapshots)):
            update_layer_ranges(ranges, self.load_frame(index).layers)
            yield index + 1
        self.layer_ranges = ranges

    def parent_of(self, frame: Frame, identity: int) -> int | None:
        index = frame.agent_index(identity)
        if index is not None:
            # Early terminal artifacts may omit genealogy.
            parent = int(frame.parents[index])
            if parent != -2:
                return parent if parent >= 0 else None
        life = self.lives.get(identity)
        return life.parent if life and life.born is not None and life.born <= frame.tick else None

    def children_at(self, frame: Frame, identity: int) -> list[int]:
        seen = {child for tick, child in self.children.get(identity, ()) if tick <= frame.tick}
        seen.update(frame.ids[frame.parents == identity].tolist())
        return sorted(seen)


def _chemistry_frame(archive: NpzFile) -> Frame:
    if archive["chemistry_state_version"].item() != CHEMISTRY_STATE_VERSION:
        raise ValueError("Неподдерживаемая версия состояния реактора")
    energy, quantities = archive["energy"], archive["quantities"]
    names = archive["component_names"].tolist()
    if (
        energy.ndim != 2
        or not all(energy.shape)
        or not isinstance(names, list)
        or not 1 <= len(names) <= 16
        or not all(
            isinstance(name, str) and name.isascii() and name.isidentifier() for name in names
        )
        or len(set(names)) != len(names)
        or quantities.shape != (len(names), *energy.shape)
        or any(
            values.dtype != np.float64 or not np.isfinite(values).all() or (values < 0).any()
            for values in (energy, quantities)
        )
    ):
        raise ValueError("Некорректные поля реактора")
    layers = {ENERGY_LAYER: energy}
    layers.update(
        {component_layer(name): field for name, field in zip(names, quantities, strict=True)}
    )
    return Frame(
        int(archive["tick"].item()),
        layers,
        np.ones(energy.shape, dtype=np.bool_),
        np.empty(0, dtype=np.int64),
        np.empty(0, dtype=np.int64),
        np.empty(0, dtype=np.int32),
        np.empty(0, dtype=np.int32),
        np.empty(0, dtype=np.float64),
        np.empty(0, dtype=np.uint32),
        None,
        (),
    )


def _frame(archive: NpzFile) -> Frame:
    schema = archive["state_schema_version"].item()
    if schema not in (1, 2, 3):
        raise ValueError(f"Неподдерживаемая версия состояния: {schema}")
    layers = {name: archive[name] for name in LAYERS}
    land = archive["land"]
    if (
        land.ndim != 2
        or not all(land.shape)
        or land.dtype.kind != "b"
        or any(
            field.shape != land.shape or field.dtype.kind != "f" or not np.isfinite(field).all()
            for field in layers.values()
        )
    ):
        raise ValueError("Некорректные поля карты")
    vectors: dict[str, NDArray[Any]] = {
        "ids": np.empty(0, dtype=np.int64),
        "x": np.empty(0, dtype=np.int32),
        "y": np.empty(0, dtype=np.int32),
        "energy": np.empty(0, dtype=np.float64),
        "age": np.empty(0, dtype=np.uint32),
    }
    if "agent_ids" in archive:
        vectors = {name: archive[f"agent_{name}"] for name in vectors}
    ids = vectors["ids"]
    if any(vector.shape != ids.shape for vector in vectors.values()) or ids.ndim != 1:
        raise ValueError("Несогласованные массивы агентов")
    if (
        ids.dtype.kind != "i"
        or np.any(ids < 0)
        or np.any(ids[1:] <= ids[:-1])
        or any(vectors[name].dtype.kind not in "iu" for name in ("x", "y", "age"))
        or not np.isfinite(vectors["energy"]).all()
        or np.any(vectors["x"] < 0)
        or np.any(vectors["x"] >= land.shape[1])
        or np.any(vectors["y"] < 0)
        or np.any(vectors["y"] >= land.shape[0])
    ):
        raise ValueError("Некорректные ID, координаты или данные агентов")
    parents = (
        archive["agent_parent_ids"]
        if "agent_parent_ids" in archive
        else np.full(ids.shape, -2, dtype=np.int64)
    )
    if parents.shape != ids.shape or parents.dtype.kind != "i":
        raise ValueError("Некорректные ID родителей")
    genome = archive["agent_genome"] if "agent_genome" in archive else None
    names = (
        tuple(archive["gene_names"].tolist())
        if "gene_names" in archive
        else GENE_NAMES
        if genome is not None
        else ()
    )
    if genome is not None and (
        genome.shape != (ids.size, len(names)) or not np.isfinite(genome).all()
    ):
        raise ValueError("Некорректная матрица генов")
    return Frame(
        int(archive["tick"].item()),
        layers,
        land,
        ids,
        parents,
        vectors["x"],
        vectors["y"],
        vectors["energy"],
        vectors["age"],
        genome,
        names,
    )
