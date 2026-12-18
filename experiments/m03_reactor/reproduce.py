"""Verify repeatable reactor trajectories and closed/open energy budgets."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import yaml

from genesis.history.artifacts import provenance, write_json
from genesis.viewer.recording import Recording

REPOSITORY = Path(__file__).resolve().parents[2]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    output = parser.parse_args().output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    template = yaml.safe_load(
        (REPOSITORY / "configs" / "digital_reactor.yaml").read_text(encoding="utf-8")
    )
    results = []
    for boundary in ("closed", "periodic"):
        for seed in (2, 42, 2**64 - 1):
            name = f"{boundary}-{seed}"
            config = output / f"{name}.yaml"
            template["seed"] = seed
            template["world"]["boundary"] = boundary
            template["energy"].update(
                source=0.0 if boundary == "closed" else 0.015,
                decay=0.0 if boundary == "closed" else 0.01,
            )
            config.write_text(yaml.safe_dump(template, sort_keys=False), encoding="utf-8")
            directories = [output / f"{name}-{suffix}" for suffix in ("a", "b")]
            for directory, hash_seed in zip(directories, ("2", "7"), strict=True):
                subprocess.run(
                    [
                        sys.executable,
                        "-m",
                        "genesis",
                        "reactor",
                        "--config",
                        str(config),
                        "--output",
                        str(directory),
                    ],
                    cwd=REPOSITORY,
                    env={**os.environ, "PYTHONHASHSEED": hash_seed},
                    stdout=subprocess.DEVNULL,
                    check=True,
                    timeout=90,
                )
            left, right = directories
            if (left / "metrics.jsonl").read_bytes() != (right / "metrics.jsonl").read_bytes():
                raise RuntimeError(f"metrics differ: {name}")
            a, b = Recording(left), Recording(right)
            if [ref.tick for ref in a.snapshots] != [ref.tick for ref in b.snapshots]:
                raise RuntimeError(f"snapshot timing differs: {name}")
            for index in range(len(a.snapshots)):
                frames = a.load_frame(index), b.load_frame(index)
                for layer, field in frames[0].layers.items():
                    if not np.array_equal(field, frames[1].layers[layer]):
                        raise RuntimeError(f"snapshot layer differs: {name}/{index}/{layer}")
            summary = json.loads((left / "summary.json").read_text(encoding="utf-8"))
            if summary != json.loads((right / "summary.json").read_text(encoding="utf-8")):
                raise RuntimeError(f"summary differs: {name}")
            latest = summary["metrics"]
            if max(summary["max_abs_matter_error"], summary["max_abs_energy_error"]) >= 1e-8:
                raise RuntimeError(f"balance outside experiment tolerance: {name}")
            if not all(value > 0 for value in latest["reaction_extents"].values()):
                raise RuntimeError(f"binding or dissociation absent from final tick: {name}")
            expected_transfer = boundary == "periodic"
            if any(
                bool(latest[key]) != expected_transfer for key in ("source_total", "sink_total")
            ):
                raise RuntimeError(f"external energy flows differ from design: {name}")
            results.append(
                {
                    "scenario": name,
                    "seed": seed,
                    "boundary": boundary,
                    "exact_repeat": True,
                    **summary,
                }
            )
    report = {"status": "passed", "provenance": provenance(), "pairs": results}
    write_json(output / "report.json", report)
    print(json.dumps({"pairs": len(results), "status": report["status"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
