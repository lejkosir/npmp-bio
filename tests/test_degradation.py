"""Unit tests for the model-agnostic evolutionary degradation simulator."""

from pathlib import Path

import numpy as np

from src.degradation import build_state_landscape, get_generation_breakdown, simulate_degradation
from src.spec import load_spec

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"


def test_population_conservation_and_monotonic_decay() -> None:
    spec = load_spec(MODELS_DIR / "maj3_4gate.yaml")
    ls = build_state_landscape(spec, c_burden=0.045)
    assert len(ls.states) == 16
    assert sum(st.functional for st in ls.states) == 1

    r_low = simulate_degradation(ls, z_m=1e-6, max_generations=400, population_size=100_000)
    r_hi = simulate_degradation(ls, z_m=1e-4, max_generations=400, population_size=100_000)

    assert np.allclose(r_low.cell_counts.sum(axis=1), 100_000.0, atol=1e-3)
    assert np.allclose(r_hi.cell_counts.sum(axis=1), 100_000.0, atol=1e-3)
    assert r_hi.t_half is not None and r_low.t_half is not None
    assert r_hi.t_half < r_low.t_half

    bk = get_generation_breakdown(r_hi, int(round(r_hi.t_half)))
    assert not bk.empty
    assert "broken_reactions" in bk.columns
    assert bk["cells"].sum() > 95_000.0


def test_redundant_has_81_functional_states() -> None:
    spec = load_spec(MODELS_DIR / "maj3_redundant.yaml")
    ls = build_state_landscape(spec, c_burden=0.045)
    assert len(ls.states) == 256
    assert sum(st.functional for st in ls.states) == 81


def test_degrader_works_on_biomodels_repressilator() -> None:
    spec = load_spec(MODELS_DIR / "external" / "BIOMD0000000012.yaml")
    ls = build_state_landscape(spec)
    assert len(ls.states) == 64
    res = simulate_degradation(ls, z_m=1e-5, max_generations=300, population_size=100_000)
    assert np.allclose(res.cell_counts.sum(axis=1), 100_000.0, atol=1e-3)
    assert res.t_half is not None
