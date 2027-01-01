"""Loader for characterized E. coli gate and sensor parameters from Cello UCF JSON files."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent.parent
LITERATURE_DIR = ROOT_DIR / "literatura"


def load_ucf_gates(ucf_path: Path | None = None) -> dict[str, dict[str, Any]]:
    """Return all characterized Cello repressor gates with Hill parameters and toxicity data."""
    path = ucf_path or (LITERATURE_DIR / "Eco1C1G1T1.UCF.json")
    data = json.loads(path.read_text(encoding="utf-8"))

    gates: dict[str, dict[str, Any]] = {}
    for entry in data:
        if entry.get("collection") == "response_functions":
            name = entry["gate_name"]
            params = {p["name"]: float(p["value"]) for p in entry.get("parameters", [])}
            gates[name] = {
                "ymax": params["ymax"],
                "ymin": params["ymin"],
                "K": params["K"],
                "n": params["n"],
                "equation": entry.get("equation", ""),
            }

    for entry in data:
        if entry.get("collection") == "gate_toxicity":
            name = entry["gate_name"]
            if name in gates:
                gates[name]["toxicity_input"] = [float(v) for v in entry.get("input", [])]
                gates[name]["toxicity_growth"] = [float(v) for v in entry.get("growth", [])]

    return gates


def load_input_sensors(input_path: Path | None = None) -> dict[str, dict[str, float]]:
    """Return LOW/HIGH promoter activity levels (in RPU) for Cello input sensors."""
    path = input_path or (LITERATURE_DIR / "Eco1C1G1T1.input.json")
    data = json.loads(path.read_text(encoding="utf-8"))

    sensors: dict[str, dict[str, float]] = {}
    for entry in data:
        if entry.get("collection") == "models":
            params = {p["name"]: float(p["value"]) for p in entry.get("parameters", [])}
            sensors[entry["name"]] = {"low": params["ymin"], "high": params["ymax"]}
    return sensors
