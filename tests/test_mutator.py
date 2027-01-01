"""Unit tests for the model-agnostic libSBML AST mutation testing engine."""

from pathlib import Path

from src.mutator import generate_mutants, run_mutation_testing
from src.sbml_model import inspect_sbml, load_as_sbml
from src.spec import discover_specs, load_spec

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
MAJ3_BY_ID = {s.id: s for s in discover_specs([MODELS_DIR])}


def test_knockout_resistance_redundant_vs_nonredundant() -> None:
    expected = {"maj3_4gate": 0, "maj3_cello_6gate": 0, "maj3_redundant": 8}
    for sid, expected_surviving in expected.items():
        spec = MAJ3_BY_ID[sid]
        muts, _, base = generate_mutants(spec, max_crosstalk_per_rxn=1)
        ko_muts = [m for m in muts if m.category == "reaction_knockout"]
        evals, _, _ = run_mutation_testing(spec, mutants=ko_muts, baseline_report=base, run_dynamic=False)
        surviving = sum(not e.killed for e in evals)
        assert surviving == expected_surviving


def test_libsbml_inspects_and_mutates_biomodels_repressilator() -> None:
    spec = load_spec(MODELS_DIR / "external" / "BIOMD0000000012.yaml")
    ana = inspect_sbml(load_as_sbml(spec.model_path))

    activations = {(e.source, e.target_species) for e in ana.edges if e.sign == "activation"}
    repressions = {(e.source, e.target_species) for e in ana.edges if e.sign == "repression"}
    assert activations == {("X", "PX"), ("Y", "PY"), ("Z", "PZ")}
    assert repressions == {("PZ", "X"), ("PX", "Y"), ("PY", "Z")}

    muts, _, base = generate_mutants(spec, analysis=ana, max_crosstalk_per_rxn=1)
    ko_muts = [m for m in muts if m.category == "reaction_knockout"]
    assert len(ko_muts) == 6
    evals, _, _ = run_mutation_testing(spec, mutants=ko_muts, baseline_report=base)
    assert all(e.killed for e in evals)
