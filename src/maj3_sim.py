"""Osnovna simulacija in verifikacija 3-vhodnih majoritetnih vrat (MAJ3) v Telluriumu."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import tellurium as te

from src.ucf_loader import load_input_sensors

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_PATH = ROOT_DIR / "models" / "maj3_4gate.ant"
RESULTS_DIR = ROOT_DIR / "results"


@dataclass
class StateResult:
    bits: tuple[int, int, int]
    expected: int
    out_rpu: float
    predicted: int
    passed: bool
    settling_time_h: float
    total_burden_rpu: float
    species_final: dict[str, float]


def maj3_expected(a: int, b: int, c: int) -> int:
    return 1 if (a + b + c) >= 2 else 0


def compute_settling_time(times: np.ndarray, values: np.ndarray, tol: float = 0.05) -> float:
    """Čas (h), po katerem signal ostane znotraj ±5 % razpona končne vrednosti."""
    final_val = values[-1]
    span = max(abs(values[-1] - values[0]), 0.1)
    outside = np.where(np.abs(values - final_val) > tol * span)[0]
    if len(outside) == 0:
        return 0.0
    idx = min(int(outside[-1]) + 1, len(times) - 1)
    return float(times[idx])


def evaluate_truth_table(
    model_source: str,
    t_end: float = 15.0,
    n_points: int = 300,
    threshold: float = 0.7,
) -> list[StateResult]:
    """Izvede deterministično simulacijo vseh 8 kombinacij vhodov (000..111)."""
    sensors = load_input_sensors()
    lvl_a = (sensors["LacI_sensor_model"]["low"], sensors["LacI_sensor_model"]["high"])
    lvl_b = (sensors["TetR_sensor_model"]["low"], sensors["TetR_sensor_model"]["high"])
    lvl_c = (sensors["AraC_sensor_model"]["low"], sensors["AraC_sensor_model"]["high"])

    r = te.loada(model_source)
    species_ids = list(r.getFloatingSpeciesIds())
    results: list[StateResult] = []

    for a in (0, 1):
        for b in (0, 1):
            for c in (0, 1):
                r.resetToOrigin()
                r.A = lvl_a[a]
                r.B = lvl_b[b]
                r.C = lvl_c[c]

                sim = r.simulate(0, t_end, n_points, ["time"] + species_ids)
                times = sim[:, 0]
                col_idx = {sid: i + 1 for i, sid in enumerate(species_ids)}

                out_trace = sim[:, col_idx["OUT"]]
                out_final = float(out_trace[-1])
                species_final = {sid: float(sim[-1, col_idx[sid]]) for sid in species_ids}

                exp = maj3_expected(a, b, c)
                pred = 1 if out_final >= threshold else 0
                settle = compute_settling_time(times, out_trace)
                burden = sum(species_final.values())

                results.append(
                    StateResult(
                        bits=(a, b, c),
                        expected=exp,
                        out_rpu=out_final,
                        predicted=pred,
                        passed=(pred == exp),
                        settling_time_h=settle,
                        total_burden_rpu=burden,
                        species_final=species_final,
                    )
                )

    return results


def simulate_dynamic_sequence(
    model_source: str,
    step_hours: float = 12.0,
) -> tuple[np.ndarray, np.ndarray, list[tuple[int, int, int]]]:
    """Simulira zaporedno preklapljanje vseh 8 vhodnih stanj v eni zvezni simulaciji."""
    sensors = load_input_sensors()
    lvl_a = (sensors["LacI_sensor_model"]["low"], sensors["LacI_sensor_model"]["high"])
    lvl_b = (sensors["TetR_sensor_model"]["low"], sensors["TetR_sensor_model"]["high"])
    lvl_c = (sensors["AraC_sensor_model"]["low"], sensors["AraC_sensor_model"]["high"])

    # Zaporedje, ki vključuje prehode 0->1, 1->0 in polno pokritost vseh 8 stanj
    sequence = [
        (0, 0, 0),
        (1, 1, 0),
        (0, 0, 1),
        (1, 0, 1),
        (0, 1, 0),
        (0, 1, 1),
        (1, 0, 0),
        (1, 1, 1),
        (0, 0, 0),
    ]

    r = te.loada(model_source)
    all_t: list[np.ndarray] = []
    all_out: list[np.ndarray] = []

    t_curr = 0.0
    for idx, (a, b, c) in enumerate(sequence):
        r.A = lvl_a[a]
        r.B = lvl_b[b]
        r.C = lvl_c[c]
        sim = r.simulate(t_curr, t_curr + step_hours, 120, ["time", "OUT"])
        if idx > 0:
            sim = sim[1:]
        all_t.append(sim[:, 0])
        all_out.append(sim[:, 1])
        t_curr += step_hours

    return np.concatenate(all_t), np.concatenate(all_out), sequence


def plot_baseline(
    results: list[StateResult],
    dyn_t: np.ndarray,
    dyn_out: np.ndarray,
    sequence: list[tuple[int, int, int]],
    step_hours: float,
    threshold: float,
    out_path: Path,
) -> None:
    """Nariše pregledno sliko: stacionarni odzivi vseh 8 stanj + časovni potek preklapljanja."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))

    # Levi graf: stacionarne vrednosti za vseh 8 vrstic pravilnostne tabele
    labels = ["".join(map(str, r.bits)) for r in results]
    vals = [r.out_rpu for r in results]
    colors = ["#2a9d8f" if r.expected == 1 else "#457b9d" for r in results]

    axes[0].bar(labels, vals, color=colors, edgecolor="#1d3557", linewidth=0.8)
    axes[0].axhline(threshold, color="#e63946", linestyle="--", linewidth=1.2, label=f"Prag ({threshold} RPU)")
    axes[0].set_title("MAJ3 (Cello Eco1C1G1T1): Stacionarni odziv")
    axes[0].set_xlabel("Vhod (A, B, C)")
    axes[0].set_ylabel("Izhod OUT [RPU]")
    axes[0].legend(frameon=False)
    axes[0].grid(axis="y", alpha=0.25)

    # Desni graf: dinamično zaporedno preklapljanje
    axes[1].plot(dyn_t, dyn_out, color="#1d3557", linewidth=2.0, label="OUT (RPU)")
    axes[1].axhline(threshold, color="#e63946", linestyle="--", linewidth=1.2, label="Prag")
    for i, bits in enumerate(sequence):
        t0 = i * step_hours
        if maj3_expected(*bits) == 1:
            axes[1].axvspan(t0, t0 + step_hours, color="#2a9d8f", alpha=0.12)
        axes[1].axvline(t0, color="gray", linestyle=":", linewidth=0.7, alpha=0.6)
        axes[1].text(
            t0 + step_hours * 0.5,
            max(dyn_out) * 1.03,
            "".join(map(str, bits)),
            ha="center",
            va="bottom",
            fontsize=8,
        )
    axes[1].set_title("Dinamično zaporedno preklapljanje vhodov")
    axes[1].set_xlabel("Čas [h]")
    axes[1].set_ylabel("Izhod OUT [RPU]")
    axes[1].set_ylim(0, max(dyn_out) * 1.15)
    axes[1].legend(loc="lower right", frameon=False)
    axes[1].grid(axis="y", alpha=0.25)

    plt.tight_layout()
    plt.savefig(out_path, dpi=160)
    plt.close(fig)


def main() -> None:
    model_source = DEFAULT_MODEL_PATH.read_text(encoding="utf-8")
    threshold = 0.7
    results = evaluate_truth_table(model_source, threshold=threshold)

    print("MAJ3 (Cello Eco1C1G1T1: P2_PhlF, S4_SrpR, B3_BM3R1, Q2_QacR)")
    print("-" * 74)
    print(f"{'ABC':<6} {'Exp':<5} {'OUT [RPU]':<11} {'Pred':<6} {'Status':<8} {'t_settle [h]':<14} {'Burden [RPU]'}")
    print("-" * 74)
    for r in results:
        bits_str = "".join(map(str, r.bits))
        status = "PASS" if r.passed else "FAIL"
        print(
            f"{bits_str:<6} {r.expected:<5} {r.out_rpu:<11.4f} {r.predicted:<6} "
            f"{status:<8} {r.settling_time_h:<14.2f} {r.total_burden_rpu:.3f}"
        )

    low_max = max(r.out_rpu for r in results if r.expected == 0)
    high_min = min(r.out_rpu for r in results if r.expected == 1)
    ratio = high_min / low_max if low_max > 0 else float("inf")
    mean_burden = float(np.mean([r.total_burden_rpu for r in results]))
    passed_count = sum(r.passed for r in results)

    print("-" * 74)
    print(f"Uspešnost: {passed_count}/8 | Najvišja '0': {low_max:.4f} RPU | Najnižja '1': {high_min:.4f} RPU")
    print(f"Razmerje ON/OFF (dynamic range): {ratio:.1f}x | Povprečna obremenitev: {mean_burden:.3f} RPU")

    step_h = 12.0
    dyn_t, dyn_out, seq = simulate_dynamic_sequence(model_source, step_hours=step_h)
    fig_path = RESULTS_DIR / "maj3_baseline.png"
    plot_baseline(results, dyn_t, dyn_out, seq, step_h, threshold, fig_path)
    print(f"Graf shranjen v: {fig_path}")


if __name__ == "__main__":
    main()
