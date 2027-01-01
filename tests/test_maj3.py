"""Celoviti testi za vse 3 primerjalne izvedbe MAJ3 pred mutacijskim testiranjem."""

import pytest

from src.circuits import CIRCUITS
from src.tester import evaluate_circuit


@pytest.mark.parametrize("circuit_id", list(CIRCUITS.keys()))
def test_maj3_static_truth_table(circuit_id: str) -> None:
    """Vsaka izvedba MAJ3 mora pravilno rešiti vseh 8 vrstic pravilnostne tabele."""
    spec = CIRCUITS[circuit_id]
    rep = evaluate_circuit(spec, run_dynamic=False)

    assert rep.static_pass_count == 8, (
        f"{circuit_id} neuspešni vhodi: {[r.bits for r in rep.static_rows if not r.passed]}"
    )
    assert rep.on_off_ratio >= 5.0, f"{circuit_id} prenizek ON/OFF: {rep.on_off_ratio:.2f}x"
    assert rep.noise_margin_rpu >= 1.5, f"{circuit_id} premajhen noise margin: {rep.noise_margin_rpu:.2f} RPU"


@pytest.mark.parametrize("circuit_id", list(CIRCUITS.keys()))
def test_maj3_dynamic_transitions_and_coverage(circuit_id: str) -> None:
    """Preveri zaporedno dinamično preklapljanje in polno pokritost vhodov, prehodov ter notranjih genov."""
    spec = CIRCUITS[circuit_id]
    rep = evaluate_circuit(spec, run_dynamic=True)

    assert rep.dynamic_pass_count == len(rep.dynamic_steps), (
        f"{circuit_id} neuspešni dinamični koraki: "
        f"{[(s.prev_bits, s.bits, round(s.end_out_rpu, 3)) for s in rep.dynamic_steps if not s.passed]}"
    )
    assert rep.coverage.input_coverage == 1.0
    assert rep.coverage.output_edge_coverage == 1.0
    assert rep.coverage.species_regime_coverage == 1.0, (
        f"{circuit_id} nepokriti notranji geni: "
        f"{ {k: v for k, v in rep.coverage.species_regimes.items() if not v['covered']} }"
    )


def test_burden_ordering_across_variants() -> None:
    """Preveri pričakovano rast metabolne obremenitve: kompaktna < Cello 6-gate < redundantna."""
    r_4 = evaluate_circuit(CIRCUITS["4gate"], run_dynamic=False)
    r_6 = evaluate_circuit(CIRCUITS["cello_6gate"], run_dynamic=False)
    r_red = evaluate_circuit(CIRCUITS["redundant"], run_dynamic=False)

    assert r_4.mean_burden_rpu < r_6.mean_burden_rpu < r_red.mean_burden_rpu, (
        f"Nepričakovan vrstni red obremenitve: 4gate={r_4.mean_burden_rpu:.2f}, "
        f"6gate={r_6.mean_burden_rpu:.2f}, redundant={r_red.mean_burden_rpu:.2f}"
    )
