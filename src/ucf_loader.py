"""Nalaganje realnih E. coli parametrov iz Cello UCF datotek (Nielsen et al. 2016)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent.parent
LIT_DIR = ROOT_DIR / "literatura"


def load_ucf_gates(ucf_path: Path | None = None) -> dict[str, dict[str, Any]]:
    """Vrne slovar vseh Cello vrat z izmerjenimi Hillovimi parametri in toksičnostjo."""
    path = ucf_path or (LIT_DIR / "Eco1C1G1T1.UCF.json")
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
    """Vrne LOW/HIGH (ymin/ymax v RPU) vrednosti uradnih Cello vhodnih senzorjev."""
    path = input_path or (LIT_DIR / "Eco1C1G1T1.input.json")
    data = json.loads(path.read_text(encoding="utf-8"))

    sensors: dict[str, dict[str, float]] = {}
    for entry in data:
        if entry.get("collection") == "models":
            params = {p["name"]: float(p["value"]) for p in entry.get("parameters", [])}
            sensors[entry["name"]] = {"low": params["ymin"], "high": params["ymax"]}
    return sensors
