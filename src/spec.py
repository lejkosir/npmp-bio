"""YAML specification loader and safe rule evaluator for combinational and oscillator models."""

from __future__ import annotations

import ast
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Literal

import yaml

SpecType = Literal["combinational", "oscillator"]


@dataclass
class ModelSpec:
    id: str
    name: str
    model_path: Path
    type: SpecType
    output: str
    description: str = ""
    # Combinational model parameters
    inputs: dict[str, tuple[float, float]] = field(default_factory=dict)
    threshold: float = 0.5
    rule: str = ""
    t_end: float = 20.0
    step_hours: float = 15.0
    n_points: int = 300
    internal_thresholds: dict[str, float] = field(default_factory=dict)
    dynamic_sequence: list[tuple[int, ...]] = field(default_factory=list)
    # Oscillator model parameters
    burn_in: float = 100.0
    min_peaks: int = 3
    min_amplitude: float = 50.0
    period_tolerance: float | None = 0.5

    @property
    def input_names(self) -> list[str]:
        return list(self.inputs.keys())

    def expected_output(self, bits: tuple[int, ...]) -> int:
        """Evaluate the Boolean/arithmetic specification rule for a given input bit tuple."""
        if self.type != "combinational":
            raise ValueError("expected_output is only defined for combinational specifications.")
        env = dict(zip(self.input_names, bits))
        return int(bool(_safe_eval(self.rule, env)))


_ALLOWED_BINOPS = {
    ast.Add: lambda a, b: a + b,
    ast.Sub: lambda a, b: a - b,
    ast.BitAnd: lambda a, b: int(a) & int(b),
    ast.BitOr: lambda a, b: int(a) | int(b),
    ast.BitXor: lambda a, b: int(a) ^ int(b),
}
_ALLOWED_CMP = {
    ast.Eq: lambda a, b: a == b,
    ast.NotEq: lambda a, b: a != b,
    ast.Lt: lambda a, b: a < b,
    ast.LtE: lambda a, b: a <= b,
    ast.Gt: lambda a, b: a > b,
    ast.GtE: lambda a, b: a >= b,
}


def _safe_eval(expr: str, env: dict[str, int]) -> int | bool:
    tree = ast.parse(expr, mode="eval")

    def _eval(node: ast.AST):
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, bool)):
            return node.value
        if isinstance(node, ast.Name) and node.id in env:
            return env[node.id]
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
            return not _eval(node.operand)
        if isinstance(node, ast.BoolOp):
            vals = [_eval(v) for v in node.values]
            return all(vals) if isinstance(node.op, ast.And) else any(vals)
        if isinstance(node, ast.BinOp) and type(node.op) in _ALLOWED_BINOPS:
            return _ALLOWED_BINOPS[type(node.op)](_eval(node.left), _eval(node.right))
        if isinstance(node, ast.Compare) and len(node.ops) == 1 and type(node.ops[0]) in _ALLOWED_CMP:
            return _ALLOWED_CMP[type(node.ops[0])](_eval(node.left), _eval(node.comparators[0]))
        raise ValueError(f"Unsupported expression in rule '{expr}': {ast.dump(node)}")

    return _eval(tree)


def load_spec(yaml_path: Path | str) -> ModelSpec:
    """Load a ModelSpec from a YAML specification file."""
    path = Path(yaml_path).resolve()
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))

    model_path = (path.parent / raw["model_file"]).resolve()
    inputs_raw = raw.get("inputs") or {}
    inputs = {k: (float(v[0]), float(v[1])) for k, v in inputs_raw.items()}
    dyn_seq = [tuple(int(b) for b in row) for row in (raw.get("dynamic_sequence") or [])]

    return ModelSpec(
        id=str(raw["id"]),
        name=str(raw["name"]),
        model_path=model_path,
        type=raw["type"],
        output=str(raw["output"]),
        description=str(raw.get("description", "")),
        inputs=inputs,
        threshold=float(raw.get("threshold", 0.5)),
        rule=str(raw.get("rule", "")),
        t_end=float(raw.get("t_end", 20.0)),
        step_hours=float(raw.get("step_hours", 15.0)),
        n_points=int(raw.get("n_points", 300)),
        internal_thresholds={k: float(v) for k, v in (raw.get("internal_thresholds") or {}).items()},
        dynamic_sequence=dyn_seq,
        burn_in=float(raw.get("burn_in", 100.0)),
        min_peaks=int(raw.get("min_peaks", 3)),
        min_amplitude=float(raw.get("min_amplitude", 50.0)),
        period_tolerance=raw.get("period_tolerance", 0.5),
    )


def discover_specs(paths: Iterable[Path | str], recursive: bool = False) -> list[ModelSpec]:
    """Resolve a list of YAML files and/or directories into an ordered list of ModelSpecs."""
    yaml_files: list[Path] = []
    seen: set[Path] = set()

    for raw in paths:
        p = Path(raw).resolve()
        if p.is_file() and p.suffix.lower() in (".yaml", ".yml"):
            candidates = [p]
        elif p.is_dir():
            pattern = "**/*.yaml" if recursive else "*.yaml"
            candidates = sorted(p.glob(pattern))
        else:
            raise FileNotFoundError(f"Specification path not found or not a YAML file/directory: {raw}")

        for c in candidates:
            if c not in seen:
                seen.add(c)
                yaml_files.append(c)

    if not yaml_files:
        raise FileNotFoundError("No YAML specification files found in the provided paths.")

    return [load_spec(f) for f in yaml_files]
