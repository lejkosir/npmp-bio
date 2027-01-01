"""Unit tests for baseline verification, coverage metrics, and oscillator evaluation."""

from pathlib import Path

import pytest

from src.spec import discover_specs, load_spec
from src.tester import evaluate_model

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
MAJ3_SPECS = discover_specs([MODELS_DIR])


@pytest.mark.parametrize("spec", MAJ3_SPECS, ids=[s.id for s in MAJ3_SPECS])
def test_combinational_static_truth_table(spec) -> None:
    rep = evaluate_model(spec, run_dynamic=False)
    assert rep.passed
    assert rep.static_pass_count == 8
    assert rep.on_off_ratio >= 15.0
    assert rep.noise_margin >= 1.5


@pytest.mark.parametrize("spec", MAJ3_SPECS, ids=[s.id for s in MAJ3_SPECS])
def test_combinational_dynamic_transitions_and_coverage(spec) -> None:
    rep = evaluate_model(spec, run_dynamic=True)
    assert rep.passed
    assert rep.dynamic_pass_count == len(rep.dynamic_steps)
    assert rep.glitch_count == 0
    assert rep.coverage is not None
    assert rep.coverage.input_coverage == 1.0
    assert rep.coverage.output_edge_coverage == 1.0
    assert rep.coverage.species_regime_coverage == 1.0


def test_burden_ordering_across_maj3_variants() -> None:
    by_id = {s.id: evaluate_model(s, run_dynamic=False) for s in MAJ3_SPECS}
    assert by_id["maj3_4gate"].mean_burden < by_id["maj3_cello_6gate"].mean_burden < by_id["maj3_redundant"].mean_burden


def test_external_biomodels_oscillator_baseline() -> None:
    spec = load_spec(MODELS_DIR / "external" / "BIOMD0000000012.yaml")
    rep = evaluate_model(spec)
    assert rep.passed
    assert rep.peak_count >= 3
    assert rep.amplitude > 1000.0
    assert rep.mean_period is not None and 80.0 < rep.mean_period < 160.0
