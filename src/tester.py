"""Avtomatizirano testno ogrodje in mere pokritosti za biološka vezja MAJ3 (Tema 2.7)."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import tellurium as te

from src.circuits import CIRCUITS, CircuitSpec
from src.ucf_loader import load_input_sensors

ROOT_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT_DIR / "results"

# Dinamično zaporedje 17 korakov (16 prehodov): pokrije vseh 8 stanj, vse 4 tipe prehodov
# izhoda (0->0, 0->1, 1->0, 1->1) in kritične "glitch" prehode (npr. 011->101, 110->010).
DEFAULT_DYNAMIC_SEQUENCE: list[tuple[int, int, int]] = [
    (0, 0, 0),  # 0
    (0, 0, 1),  # 0 -> 0 (ohrani 0)
    (0, 1, 1),  # 0 -> 1 (dvig)
    (1, 0, 1),  # 1 -> 1 (ohrani 1 — preklop 2 vhodov hkrati!)
    (1, 1, 0),  # 1 -> 1 (ohrani 1 — preklop 2 vhodov hkrati!)
    (0, 1, 0),  # 1 -> 0 (padec na najšibkejšo 0)
    (1, 0, 0),  # 0 -> 0 (ohrani 0 — preklop 2 vhodov hkrati!)
    (1, 1, 1),  # 0 -> 1 (hiter dvig)
    (0, 0, 0),  # 1 -> 0 (padec vseh 3 vhodov)
    (1, 1, 0),  # 0 -> 1
    (0, 0, 1),  # 1 -> 0
    (1, 0, 1),  # 0 -> 1
    (0, 1, 0),  # 1 -> 0
    (0, 1, 1),  # 0 -> 1
    (1, 0, 0),  # 1 -> 0
    (1, 1, 1),  # 0 -> 1
    (0, 1, 1),  # 1 -> 1 (ohrani 1)
]


def maj3_expected(a: int, b: int, c: int) -> int:
    return 1 if (a + b + c) >= 2 else 0


@dataclass
class StaticRowResult:
    bits: tuple[int, int, int]
    expected: int
    out_rpu: float
    predicted: int
    passed: bool
    settling_time_h: float
    total_burden_rpu: float
    species_final: dict[str, float]


@dataclass
class DynamicStepResult:
    step_idx: int
    prev_bits: tuple[int, int, int] | None
    bits: tuple[int, int, int]
    expected: int
    end_out_rpu: float
    predicted: int
    passed: bool
    had_glitch: bool
    glitch_peak_rpu: float | None
    settling_time_h: float


@dataclass
class CoverageReport:
    input_coverage: float                  # delež testiranih od 8 kombinacij vhodov
    output_edge_coverage: float            # delež testiranih od 4 tipov prehodov (0->0, 0->1, 1->0, 1->1)
    unique_transitions_tested: int         # št. unikatnih prehodov (prev -> curr)
    species_regime_coverage: float         # delež notranjih genov, ki so šli tako < K kot > K
    species_regimes: dict[str, dict[str, float | bool]] = field(default_factory=dict)


@dataclass
class EvaluationReport:
    circuit_id: str
    circuit_name: str
    static_rows: list[StaticRowResult]
    dynamic_steps: list[DynamicStepResult]
    coverage: CoverageReport
    static_pass_count: int
    static_accuracy: float
    dynamic_pass_count: int
    dynamic_accuracy: float
    glitch_count: int
    low_max_rpu: float
    high_min_rpu: float
    on_off_ratio: float
    noise_margin_rpu: float
    max_settling_time_h: float
    mean_burden_rpu: float
    max_burden_rpu: float
    dyn_times: np.ndarray = field(repr=False)
    dyn_out: np.ndarray = field(repr=False)

    @property
    def all_passed(self) -> bool:
        return (
            self.static_pass_count == len(self.static_rows)
            and self.dynamic_pass_count == len(self.dynamic_steps)
            and self.glitch_count == 0
        )


def _compute_settling_time(times: np.ndarray, values: np.ndarray, tol: float = 0.05) -> float:
    final_val = values[-1]
    span = max(abs(values[-1] - values[0]), 0.1)
    outside = np.where(np.abs(values - final_val) > tol * span)[0]
    if len(outside) == 0:
        return 0.0
    idx = min(int(outside[-1]) + 1, len(times) - 1)
    return float(times[idx] - times[0])


def _get_sensor_levels() -> tuple[tuple[float, float], tuple[float, float], tuple[float, float]]:
    sensors = load_input_sensors()
    return (
        (sensors["LacI_sensor_model"]["low"], sensors["LacI_sensor_model"]["high"]),
        (sensors["TetR_sensor_model"]["low"], sensors["TetR_sensor_model"]["high"]),
        (sensors["AraC_sensor_model"]["low"], sensors["AraC_sensor_model"]["high"]),
    )


def evaluate_static(
    model_source: str,
    input_subset: list[tuple[int, int, int]] | None = None,
    t_end: float = 20.0,
    n_points: int = 300,
    threshold: float = 0.7,
) -> list[StaticRowResult]:
    """Izvede statično simulacijo izbranih kombinacij vhodov (privzeto vseh 8)."""
    lvl_a, lvl_b, lvl_c = _get_sensor_levels()
    inputs = input_subset or [(a, b, c) for a in (0, 1) for b in (0, 1) for c in (0, 1)]

    r = te.loada(model_source)
    species_ids = list(r.getFloatingSpeciesIds())
    rows: list[StaticRowResult] = []

    for a, b, c in inputs:
        r.resetToOrigin()
        r.A = lvl_a[a]
        r.B = lvl_b[b]
        r.C = lvl_c[c]

        sim = r.simulate(0, t_end, n_points, ["time"] + species_ids)
        times = sim[:, 0]
        col = {sid: i + 1 for i, sid in enumerate(species_ids)}

        out_trace = sim[:, col["OUT"]]
        out_final = float(out_trace[-1])
        species_final = {sid: float(sim[-1, col[sid]]) for sid in species_ids}

        exp = maj3_expected(a, b, c)
        pred = 1 if out_final >= threshold else 0
        settle = _compute_settling_time(times, out_trace)
        burden = sum(species_final.values())

        rows.append(
            StaticRowResult(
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

    return rows


def evaluate_dynamic(
    model_source: str,
    sequence: list[tuple[int, int, int]] | None = None,
    step_hours: float = 15.0,
    points_per_step: int = 150,
    threshold: float = 0.7,
) -> tuple[list[DynamicStepResult], np.ndarray, np.ndarray, dict[str, tuple[float, float]]]:
    """Simulira zaporedne prehode vhodov ter zazna napake in prehodne sunke (glitches)."""
    lvl_a, lvl_b, lvl_c = _get_sensor_levels()
    seq = sequence or DEFAULT_DYNAMIC_SEQUENCE

    r = te.loada(model_source)
    species_ids = list(r.getFloatingSpeciesIds())
    col = {sid: i + 1 for i, sid in enumerate(species_ids)}

    steps: list[DynamicStepResult] = []
    all_t: list[np.ndarray] = []
    all_out: list[np.ndarray] = []
    species_minmax: dict[str, tuple[float, float]] = {
        sid: (float("inf"), float("-inf")) for sid in species_ids
    }

    t_curr = 0.0
    prev_bits: tuple[int, int, int] | None = None

    for idx, (a, b, c) in enumerate(seq):
        r.A = lvl_a[a]
        r.B = lvl_b[b]
        r.C = lvl_c[c]

        sim = r.simulate(t_curr, t_curr + step_hours, points_per_step, ["time"] + species_ids)
        seg_t = sim[:, 0]
        seg_out = sim[:, col["OUT"]]

        for sid in species_ids:
            vals = sim[:, col[sid]]
            lo, hi = species_minmax[sid]
            species_minmax[sid] = (min(lo, float(np.min(vals))), max(hi, float(np.max(vals))))

        exp = maj3_expected(a, b, c)
        end_out = float(seg_out[-1])
        pred = 1 if end_out >= threshold else 0
        settle = _compute_settling_time(seg_t, seg_out)

        # Zaznava prehodnega sunka (glitch) pri prehodu 0->0 ali 1->1
        had_glitch = False
        glitch_peak: float | None = None
        if prev_bits is not None:
            prev_exp = maj3_expected(*prev_bits)
            if prev_exp == 0 and exp == 0:
                peak = float(np.max(seg_out))
                if peak >= threshold:
                    had_glitch = True
                    glitch_peak = peak
            elif prev_exp == 1 and exp == 1:
                trough = float(np.min(seg_out))
                if trough < threshold:
                    had_glitch = True
                    glitch_peak = trough

        steps.append(
            DynamicStepResult(
                step_idx=idx,
                prev_bits=prev_bits,
                bits=(a, b, c),
                expected=exp,
                end_out_rpu=end_out,
                predicted=pred,
                passed=(pred == exp),
                had_glitch=had_glitch,
                glitch_peak_rpu=glitch_peak,
                settling_time_h=settle,
            )
        )

        if idx > 0:
            all_t.append(seg_t[1:])
            all_out.append(seg_out[1:])
        else:
            all_t.append(seg_t)
            all_out.append(seg_out)

        t_curr += step_hours
        prev_bits = (a, b, c)

    return steps, np.concatenate(all_t), np.concatenate(all_out), species_minmax


def evaluate_circuit(
    spec: CircuitSpec,
    model_source: str | None = None,
    input_subset: list[tuple[int, int, int]] | None = None,
    dynamic_sequence: list[tuple[int, int, int]] | None = None,
    run_dynamic: bool = True,
) -> EvaluationReport:
    """Celovita evalvacija modela (statični testi + dinamični prehodi + mere pokritosti)."""
    src = model_source if model_source is not None else spec.load_source()
    thr = spec.output_threshold

    static_rows = evaluate_static(src, input_subset=input_subset, threshold=thr)

    if run_dynamic:
        dyn_steps, dyn_t, dyn_out, dyn_minmax = evaluate_dynamic(
            src, sequence=dynamic_sequence, threshold=thr
        )
    else:
        dyn_steps, dyn_t, dyn_out, dyn_minmax = [], np.array([]), np.array([]), {}

    # Mere pokritosti
    tested_inputs = {r.bits for r in static_rows} | {s.bits for s in dyn_steps}
    input_cov = len(tested_inputs) / 8.0

    edge_types: set[tuple[int, int]] = set()
    unique_trans: set[tuple[tuple[int, int, int], tuple[int, int, int]]] = set()
    for s in dyn_steps:
        if s.prev_bits is not None:
            unique_trans.add((s.prev_bits, s.bits))
            edge_types.add((maj3_expected(*s.prev_bits), s.expected))
    output_edge_cov = len(edge_types) / 4.0

    # Pokritost delovnega območja notranjih genov (biološki branch coverage)
    species_regimes: dict[str, dict[str, float | bool]] = {}
    covered_genes = 0
    for sid, k_thr in spec.internal_thresholds.items():
        vals_static = [r.species_final[sid] for r in static_rows if sid in r.species_final]
        lo = min(vals_static) if vals_static else float("inf")
        hi = max(vals_static) if vals_static else float("-inf")
        if sid in dyn_minmax:
            lo = min(lo, dyn_minmax[sid][0])
            hi = max(hi, dyn_minmax[sid][1])
        saw_low = lo < k_thr
        saw_high = hi > k_thr
        both = saw_low and saw_high
        if both:
            covered_genes += 1
        species_regimes[sid] = {
            "min": lo,
            "max": hi,
            "K_target": k_thr,
            "saw_low": saw_low,
            "saw_high": saw_high,
            "covered": both,
        }
    species_cov = covered_genes / len(spec.internal_thresholds) if spec.internal_thresholds else 1.0

    coverage = CoverageReport(
        input_coverage=input_cov,
        output_edge_coverage=output_edge_cov,
        unique_transitions_tested=len(unique_trans),
        species_regime_coverage=species_cov,
        species_regimes=species_regimes,
    )

    static_pass = sum(r.passed for r in static_rows)
    dyn_pass = sum(s.passed for s in dyn_steps)
    glitches = sum(s.had_glitch for s in dyn_steps)

    lows = [r.out_rpu for r in static_rows if r.expected == 0]
    highs = [r.out_rpu for r in static_rows if r.expected == 1]
    low_max = max(lows) if lows else 0.0
    high_min = min(highs) if highs else 0.0
    ratio = high_min / low_max if low_max > 0 else float("inf")
    margin = high_min - low_max

    all_settles = [r.settling_time_h for r in static_rows] + [s.settling_time_h for s in dyn_steps]
    max_settle = max(all_settles) if all_settles else 0.0

    burdens = [r.total_burden_rpu for r in static_rows]
    mean_burden = float(np.mean(burdens)) if burdens else 0.0
    max_burden = max(burdens) if burdens else 0.0

    return EvaluationReport(
        circuit_id=spec.id,
        circuit_name=spec.name,
        static_rows=static_rows,
        dynamic_steps=dyn_steps,
        coverage=coverage,
        static_pass_count=static_pass,
        static_accuracy=static_pass / len(static_rows) if static_rows else 0.0,
        dynamic_pass_count=dyn_pass,
        dynamic_accuracy=dyn_pass / len(dyn_steps) if dyn_steps else 1.0,
        glitch_count=glitches,
        low_max_rpu=low_max,
        high_min_rpu=high_min,
        on_off_ratio=ratio,
        noise_margin_rpu=margin,
        max_settling_time_h=max_settle,
        mean_burden_rpu=mean_burden,
        max_burden_rpu=max_burden,
        dyn_times=dyn_t,
        dyn_out=dyn_out,
    )


def plot_all_variants(reports: list[EvaluationReport], out_path: Path) -> None:
    """Nariše primerjavo vseh 3 MAJ3 vezij: stacionarni odzivi, dinamični prehodi in obremenitev."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    n = len(reports)
    fig, axes = plt.subplots(n, 2, figsize=(13.5, 3.8 * n))

    for idx, rep in enumerate(reports):
        spec = CIRCUITS[rep.circuit_id]
        ax_bar, ax_dyn = axes[idx]

        # Levi graf: stacionarna tabela
        labels = ["".join(map(str, r.bits)) for r in rep.static_rows]
        vals = [r.out_rpu for r in rep.static_rows]
        colors = ["#2a9d8f" if r.expected == 1 else "#457b9d" for r in rep.static_rows]
        ax_bar.bar(labels, vals, color=colors, edgecolor="#1d3557", linewidth=0.8)
        ax_bar.axhline(spec.output_threshold, color="#e63946", linestyle="--", linewidth=1.1)
        ax_bar.set_title(
            f"{rep.circuit_name} | ON/OFF={rep.on_off_ratio:.1f}x | Burden={rep.mean_burden_rpu:.2f} RPU"
        )
        ax_bar.set_ylabel("OUT [RPU]")
        ax_bar.set_ylim(0, max(vals) * 1.18)
        ax_bar.grid(axis="y", alpha=0.25)

        # Desni graf: dinamično zaporedje (z oznako morebitnih glitchev)
        ax_dyn.plot(rep.dyn_times, rep.dyn_out, color="#1d3557", linewidth=1.7)
        ax_dyn.axhline(spec.output_threshold, color="#e63946", linestyle="--", linewidth=1.1)
        step_h = 15.0
        for s in rep.dynamic_steps:
            t0 = s.step_idx * step_h
            if s.expected == 1:
                ax_dyn.axvspan(t0, t0 + step_h, color="#2a9d8f", alpha=0.10)
            if s.had_glitch:
                ax_dyn.axvspan(t0, t0 + step_h, color="#e63946", alpha=0.22)
        ax_dyn.set_title(
            f"Dinamični prehodi ({rep.dynamic_pass_count}/{len(rep.dynamic_steps)} PASS, "
            f"glitches={rep.glitch_count}, max t_settle={rep.max_settling_time_h:.1f} h)"
        )
        ax_dyn.set_ylabel("OUT [RPU]")
        ax_dyn.set_ylim(0, max(rep.dyn_out) * 1.15)
        ax_dyn.grid(axis="y", alpha=0.25)
        if idx == n - 1:
            ax_bar.set_xlabel("Vhod (A, B, C)")
            ax_dyn.set_xlabel("Čas [h]")

    plt.tight_layout()
    plt.savefig(out_path, dpi=160)
    plt.close(fig)


def main() -> None:
    reports: list[EvaluationReport] = []
    print("=" * 102)
    print(
        f"{'Vezje':<30} {'Statični':<10} {'Dinamični':<11} {'Glitch':<8} "
        f"{'ON/OFF':<9} {'t_settle':<10} {'Burden(avg/max)':<17} {'Pokritost(in/edge/gen)'}"
    )
    print("=" * 102)

    for cid, spec in CIRCUITS.items():
        rep = evaluate_circuit(spec)
        reports.append(rep)
        cov = rep.coverage
        print(
            f"{rep.circuit_name:<30} "
            f"{rep.static_pass_count}/8{'':<7} "
            f"{rep.dynamic_pass_count}/{len(rep.dynamic_steps):<8} "
            f"{rep.glitch_count:<8} "
            f"{rep.on_off_ratio:<8.1f}x "
            f"{rep.max_settling_time_h:<8.2f}h "
            f"{rep.mean_burden_rpu:.2f} / {rep.max_burden_rpu:.2f} RPU{'':<3} "
            f"{cov.input_coverage*100:.0f}% / {cov.output_edge_coverage*100:.0f}% / {cov.species_regime_coverage*100:.0f}%"
        )

    print("=" * 102)
    for rep in reports:
        if rep.glitch_count > 0:
            glitch_steps = [
                f"{s.prev_bits}->{s.bits} (peak={s.glitch_peak_rpu:.3f})"
                for s in rep.dynamic_steps
                if s.had_glitch
            ]
            print(f"[OPOZORILO] {rep.circuit_name} ima prehodne sunke (glitches): {', '.join(glitch_steps)}")

    out_fig = RESULTS_DIR / "maj3_all_variants.png"
    plot_all_variants(reports, out_fig)
    print(f"Primerjalni graf shranjen v: {out_fig}")


if __name__ == "__main__":
    main()
