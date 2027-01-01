"""Testi za mutacijski motor (Tema 2.7)."""

from src.circuits import CIRCUITS
from src.mutator import generate_mutants, run_mutation_testing


def test_knockout_resistance_redundant_vs_nonredundant() -> None:
    """Redundantno MAJ3 vezje mora preživeti popoln izpad kateregakoli posameznega promotorja,
    medtem ko pri 4-vratni in 6-vratni izvedbi vsak izpad promotorja pokvari vezje."""
    for cid, expected_surviving in [("4gate", 0), ("cello_6gate", 0), ("redundant", 8)]:
        spec = CIRCUITS[cid]
        ko_muts = [m for m in generate_mutants(spec) if m.category == "promoter_knockout"]
        evals = run_mutation_testing(spec, mutants=ko_muts, run_dynamic=False)
        surviving = sum(not e.killed for e in evals)
        assert surviving == expected_surviving, (
            f"{cid}: pričakovanih {expected_surviving} preživelih knockoutov, dobljenih {surviving}"
        )


def test_strong_tests_catch_all_regulation_flips() -> None:
    """Pri 100 % pokritosti morajo testi zaznati 100 % obratov regulacije na kompaktni MAJ3."""
    spec = CIRCUITS["4gate"]
    flips = [m for m in generate_mutants(spec) if m.category == "regulation_flip"]
    evals = run_mutation_testing(spec, mutants=flips, run_dynamic=False)
    assert len(evals) == 4
    assert all(e.killed for e in evals)
