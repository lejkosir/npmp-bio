"""Model-agnostic functional verification, dynamic glitch detection, and coverage metrics."""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import tellurium as te
from scipy.signal import find_peaks

from src.sbml_model import load_as_sbml
from src.spec import ModelSpec


@dataclass
class StaticRowResult:
    bits: tuple[int, ...]
    expected: int
    out_val: float
    predicted: int
    passed: bool
    settling_time: float
    total_burden: float
    species_final: dict[str, float]


@dataclass
class DynamicStepResult:
    step_idx: int
    prev_bits: tuple[int, ...] | None
    bits: tuple[int, ...]
    expected: int
    end_out_val: float
    predicted: int
    passed: bool
    had_glitch: bool
    glitch_peak: float | None
    settling_time: float


@dataclass
class CoverageReport:
    input_coverage: float
    output_edge_coverage: float
    unique_transitions_tested: int
    species_regime_coverage: float
    species_regimes: dict[str, dict[str, float | bool]] = field(default_factory=dict)


@dataclass
class EvaluationReport:
    spec_id: str
    spec_name: str
    spec_type: str
    passed: bool
    static_rows: list[StaticRowResult] = field(default_factory=list)
    dynamic_steps: list[DynamicStepResult] = field(default_factory=list)
    coverage: CoverageReport | None = None
    # Combinational metrics
    static_pass_count: int = 0
    static_accuracy: float = 0.0
    dynamic_pass_count: int = 0
    dynamic_accuracy: float = 1.0
    glitch_count: int = 0
    low_max: float = 0.0
    high_min: float = 0.0
    on_off_ratio: float = 0.0
    noise_margin: float = 0.0
    max_settling_time: float = 0.0
    # Oscillator metrics
    peak_count: int = 0
    amplitude: float = 0.0
    mean_period: float | None = None
    # Shared metrics
    mean_burden: float = 0.0
    max_burden: float = 0.0
    species_max: dict[str, float] = field(default_factory=dict)
    trace_times: np.ndarray = field(default_factory=lambda: np.array([]), repr=False)
    trace_out: np.ndarray = field(default_factory=lambda: np.array([]), repr=False)
    error_message: str | None = None


def _compute_settling_time(times: np.ndarray, values: np.ndarray, tol: float = 0.05) -> float:
    final_val = values[-1]
    span = max(abs(values[-1] - values[0]), 0.1)
    outside = np.where(np.abs(values - final_val) > tol * span)[0]
    if len(outside) == 0:
        return 0.0
    idx = min(int(outside[-1]) + 1, len(times) - 1)
    return float(times[idx] - times[0])


def _default_dynamic_sequence(n_inputs: int) -> list[tuple[int, ...]]:
    all_states = list(itertools.product((0, 1), repeat=n_inputs))
    return list(all_states) + list(reversed(all_states))


def _evaluate_combinational(
    spec: ModelSpec,
    sbml_str: str,
    input_subset: list[tuple[int, ...]] | None = None,
    run_dynamic: bool = True,
) -> EvaluationReport:
    n_in = len(spec.input_names)
    all_combos = list(itertools.product((0, 1), repeat=n_in))
    inputs = input_subset if input_subset is not None else all_combos

    try:
        r = te.loadSBMLModel(sbml_str)
    except Exception as exc:
        return EvaluationReport(
            spec_id=spec.id,
            spec_name=spec.name,
            spec_type=spec.type,
            passed=False,
            error_message=f"Failed to load SBML model: {exc}",
        )

    floating = list(r.getFloatingSpeciesIds())
    internal = [s for s in floating if s not in spec.inputs]
    col = {sid: i + 1 for i, sid in enumerate(floating)}

    static_rows: list[StaticRowResult] = []
    species_minmax: dict[str, tuple[float, float]] = {
        sid: (float("inf"), float("-inf")) for sid in floating
    }

    try:
        for bits in inputs:
            r.resetToOrigin()
            for name, bit in zip(spec.input_names, bits):
                r[name] = spec.inputs[name][bit]

            sim = r.simulate(0, spec.t_end, spec.n_points, ["time"] + floating)
            times = sim[:, 0]
            out_trace = sim[:, col[spec.output]]
            if not np.all(np.isfinite(out_trace)):
                raise RuntimeError("Simulation diverged (NaN/Inf).")

            for sid in floating:
                vals = sim[:, col[sid]]
                lo, hi = species_minmax[sid]
                species_minmax[sid] = (min(lo, float(np.min(vals))), max(hi, float(np.max(vals))))

            out_final = float(out_trace[-1])
            species_final = {sid: float(sim[-1, col[sid]]) for sid in floating}
            exp = spec.expected_output(bits)
            pred = 1 if out_final >= spec.threshold else 0
            settle = _compute_settling_time(times, out_trace)
            burden = sum(species_final[sid] for sid in internal)

            static_rows.append(
                StaticRowResult(
                    bits=bits,
                    expected=exp,
                    out_val=out_final,
                    predicted=pred,
                    passed=(pred == exp),
                    settling_time=settle,
                    total_burden=burden,
                    species_final=species_final,
                )
            )

        dyn_steps: list[DynamicStepResult] = []
        all_t: list[np.ndarray] = []
        all_out: list[np.ndarray] = []

        if run_dynamic:
            seq = spec.dynamic_sequence or _default_dynamic_sequence(n_in)
            r.resetToOrigin()
            t_curr = 0.0
            prev_bits: tuple[int, ...] | None = None
            pts = max(80, int(spec.step_hours * 10))

            for idx, bits in enumerate(seq):
                for name, bit in zip(spec.input_names, bits):
                    r[name] = spec.inputs[name][bit]

                sim = r.simulate(t_curr, t_curr + spec.step_hours, pts, ["time"] + floating)
                seg_t = sim[:, 0]
                seg_out = sim[:, col[spec.output]]
                if not np.all(np.isfinite(seg_out)):
                    raise RuntimeError("Dynamic simulation diverged (NaN/Inf).")

                for sid in floating:
                    vals = sim[:, col[sid]]
                    lo, hi = species_minmax[sid]
                    species_minmax[sid] = (min(lo, float(np.min(vals))), max(hi, float(np.max(vals))))

                exp = spec.expected_output(bits)
                end_out = float(seg_out[-1])
                pred = 1 if end_out >= spec.threshold else 0
                settle = _compute_settling_time(seg_t, seg_out)

                had_glitch = False
                glitch_peak: float | None = None
                if prev_bits is not None:
                    prev_exp = spec.expected_output(prev_bits)
                    if prev_exp == 0 and exp == 0:
                        peak = float(np.max(seg_out))
                        if peak >= spec.threshold:
                            had_glitch = True
                            glitch_peak = peak
                    elif prev_exp == 1 and exp == 1:
                        trough = float(np.min(seg_out))
                        if trough < spec.threshold:
                            had_glitch = True
                            glitch_peak = trough

                dyn_steps.append(
                    DynamicStepResult(
                        step_idx=idx,
                        prev_bits=prev_bits,
                        bits=bits,
                        expected=exp,
                        end_out_val=end_out,
                        predicted=pred,
                        passed=(pred == exp),
                        had_glitch=had_glitch,
                        glitch_peak=glitch_peak,
                        settling_time=settle,
                    )
                )
                all_t.append(seg_t[1:] if idx > 0 else seg_t)
                all_out.append(seg_out[1:] if idx > 0 else seg_out)
                t_curr += spec.step_hours
                prev_bits = bits

    except Exception as exc:
        return EvaluationReport(
            spec_id=spec.id,
            spec_name=spec.name,
            spec_type=spec.type,
            passed=False,
            error_message=str(exc),
        )

    # Coverage metrics
    tested_inputs = {row.bits for row in static_rows} | {s.bits for s in dyn_steps}
    input_cov = len(tested_inputs) / len(all_combos)

    edge_types: set[tuple[int, int]] = set()
    unique_trans: set[tuple[tuple[int, ...], tuple[int, ...]]] = set()
    for s in dyn_steps:
        if s.prev_bits is not None:
            unique_trans.add((s.prev_bits, s.bits))
            edge_types.add((spec.expected_output(s.prev_bits), s.expected))
    edge_cov = len(edge_types) / 4.0

    non_out_internal = [s for s in internal if s != spec.output]
    species_regimes: dict[str, dict[str, float | bool]] = {}
    covered = 0
    for sid in non_out_internal:
        lo, hi = species_minmax[sid]
        k_thr = spec.internal_thresholds.get(sid, 0.5 * (lo + hi) if hi > lo else 0.1)
        both = (lo < k_thr) and (hi > k_thr) and (hi - lo > 0.05)
        if both:
            covered += 1
        species_regimes[sid] = {"min": lo, "max": hi, "K_target": k_thr, "covered": both}
    species_cov = covered / len(non_out_internal) if non_out_internal else 1.0

    cov = CoverageReport(
        input_coverage=input_cov,
        output_edge_coverage=edge_cov,
        unique_transitions_tested=len(unique_trans),
        species_regime_coverage=species_cov,
        species_regimes=species_regimes,
    )

    static_pass = sum(row.passed for row in static_rows)
    dyn_pass = sum(s.passed for s in dyn_steps)
    glitches = sum(s.had_glitch for s in dyn_steps)

    lows = [row.out_val for row in static_rows if row.expected == 0]
    highs = [row.out_val for row in static_rows if row.expected == 1]
    low_max = max(lows) if lows else 0.0
    high_min = min(highs) if highs else 0.0
    ratio = high_min / low_max if low_max > 0 else float("inf")
    margin = high_min - low_max

    settles = [row.settling_time for row in static_rows] + [s.settling_time for s in dyn_steps]
    burdens = [row.total_burden for row in static_rows]
    passed = (static_pass == len(static_rows)) and (dyn_pass == len(dyn_steps)) and (glitches == 0)

    return EvaluationReport(
        spec_id=spec.id,
        spec_name=spec.name,
        spec_type=spec.type,
        passed=passed,
        static_rows=static_rows,
        dynamic_steps=dyn_steps,
        coverage=cov,
        static_pass_count=static_pass,
        static_accuracy=static_pass / len(static_rows) if static_rows else 0.0,
        dynamic_pass_count=dyn_pass,
        dynamic_accuracy=dyn_pass / len(dyn_steps) if dyn_steps else 1.0,
        glitch_count=glitches,
        low_max=low_max,
        high_min=high_min,
        on_off_ratio=ratio,
        noise_margin=margin,
        max_settling_time=max(settles) if settles else 0.0,
        mean_burden=float(np.mean(burdens)) if burdens else 0.0,
        max_burden=max(burdens) if burdens else 0.0,
        species_max={sid: hi for sid, (_, hi) in species_minmax.items()},
        trace_times=np.concatenate(all_t) if all_t else np.array([]),
        trace_out=np.concatenate(all_out) if all_out else np.array([]),
    )


def _evaluate_oscillator(
    spec: ModelSpec,
    sbml_str: str,
    baseline_period: float | None = None,
) -> EvaluationReport:
    try:
        r = te.loadSBMLModel(sbml_str)
        floating = list(r.getFloatingSpeciesIds())
        col = {sid: i + 1 for i, sid in enumerate(floating)}
        sim = r.simulate(0, spec.t_end, spec.n_points, ["time"] + floating)
        times = sim[:, 0]
        out = sim[:, col[spec.output]]
        if not np.all(np.isfinite(out)):
            raise RuntimeError("Oscillator simulation diverged (NaN/Inf).")
    except Exception as exc:
        return EvaluationReport(
            spec_id=spec.id,
            spec_name=spec.name,
            spec_type=spec.type,
            passed=False,
            error_message=str(exc),
        )

    mask = times >= spec.burn_in
    t_post = times[mask]
    out_post = out[mask]

    amp = float(np.max(out_post) - np.min(out_post))
    prom = max(spec.min_amplitude * 0.25, 1e-3)
    peaks, _ = find_peaks(out_post, prominence=prom)
    n_peaks = int(len(peaks))
    period: float | None = float(np.mean(np.diff(t_post[peaks]))) if n_peaks >= 2 else None

    period_ok = True
    if baseline_period is not None and spec.period_tolerance is not None:
        if period is None:
            period_ok = False
        else:
            period_ok = abs(period - baseline_period) / baseline_period <= spec.period_tolerance

    passed = (n_peaks >= spec.min_peaks) and (amp >= spec.min_amplitude) and period_ok

    total_trace = np.sum(sim[mask, 1:], axis=1)
    mean_burden = float(np.mean(total_trace))
    max_burden = float(np.max(total_trace))

    species_regimes: dict[str, dict[str, float | bool]] = {}
    osc_count = 0
    species_max: dict[str, float] = {}
    for sid in floating:
        vals = sim[mask, col[sid]]
        lo, hi = float(np.min(vals)), float(np.max(vals))
        species_max[sid] = hi
        is_osc = (hi - lo) > max(0.05 * hi, 1e-3)
        if is_osc:
            osc_count += 1
        species_regimes[sid] = {"min": lo, "max": hi, "covered": is_osc}

    cov = CoverageReport(
        input_coverage=1.0,
        output_edge_coverage=1.0,
        unique_transitions_tested=n_peaks,
        species_regime_coverage=osc_count / len(floating) if floating else 1.0,
        species_regimes=species_regimes,
    )

    return EvaluationReport(
        spec_id=spec.id,
        spec_name=spec.name,
        spec_type=spec.type,
        passed=passed,
        coverage=cov,
        peak_count=n_peaks,
        amplitude=amp,
        mean_period=period,
        mean_burden=mean_burden,
        max_burden=max_burden,
        species_max=species_max,
        trace_times=times,
        trace_out=out,
    )


def evaluate_model(
    spec: ModelSpec,
    sbml_str: str | None = None,
    input_subset: list[tuple[int, ...]] | None = None,
    run_dynamic: bool = True,
    baseline_period: float | None = None,
) -> EvaluationReport:
    """Evaluate any combinational or oscillator model defined by a ModelSpec."""
    xml = sbml_str if sbml_str is not None else load_as_sbml(spec.model_path)
    if spec.type == "combinational":
        return _evaluate_combinational(spec, xml, input_subset=input_subset, run_dynamic=run_dynamic)
    if spec.type == "oscillator":
        return _evaluate_oscillator(spec, xml, baseline_period=baseline_period)
    raise ValueError(f"Unsupported specification type: {spec.type}")


def plot_combinational_comparison(
    specs: list[ModelSpec], reports: list[EvaluationReport], out_path: Path
) -> None:
    """Plot steady-state truth-table bars and dynamic switching traces for combinational models."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    n = len(reports)
    fig, axes = plt.subplots(n, 2, figsize=(13.5, 3.8 * n))
    if n == 1:
        axes = np.array([axes])

    for idx, (spec, rep) in enumerate(zip(specs, reports)):
        ax_bar, ax_dyn = axes[idx]
        labels = ["".join(map(str, r.bits)) for r in rep.static_rows]
        vals = [r.out_val for r in rep.static_rows]
        colors = ["#2a9d8f" if r.expected == 1 else "#457b9d" for r in rep.static_rows]

        ax_bar.bar(labels, vals, color=colors, edgecolor="#1d3557", linewidth=0.8)
        ax_bar.axhline(spec.threshold, color="#e63946", linestyle="--", linewidth=1.1)
        ax_bar.set_title(
            f"{rep.spec_name} | ON/OFF={rep.on_off_ratio:.1f}x | Burden={rep.mean_burden:.2f}"
        )
        ax_bar.set_ylabel(spec.output)
        ax_bar.set_ylim(0, max(vals) * 1.18 if vals else 1.0)
        ax_bar.grid(axis="y", alpha=0.25)

        if len(rep.trace_times) > 0:
            ax_dyn.plot(rep.trace_times, rep.trace_out, color="#1d3557", linewidth=1.7)
            ax_dyn.axhline(spec.threshold, color="#e63946", linestyle="--", linewidth=1.1)
            for s in rep.dynamic_steps:
                t0 = s.step_idx * spec.step_hours
                if s.expected == 1:
                    ax_dyn.axvspan(t0, t0 + spec.step_hours, color="#2a9d8f", alpha=0.10)
                if s.had_glitch:
                    ax_dyn.axvspan(t0, t0 + spec.step_hours, color="#e63946", alpha=0.22)
            ax_dyn.set_title(
                f"Dynamic transitions ({rep.dynamic_pass_count}/{len(rep.dynamic_steps)} PASS, "
                f"glitches={rep.glitch_count}, max t_settle={rep.max_settling_time:.1f})"
            )
            ax_dyn.set_ylim(0, max(rep.trace_out) * 1.15)
        else:
            ax_dyn.text(0.5, 0.5, "Dynamic test skipped", ha="center", va="center")
            ax_dyn.set_title("Dynamic transitions")
        ax_dyn.set_ylabel(spec.output)
        ax_dyn.grid(axis="y", alpha=0.25)
        if idx == n - 1:
            ax_bar.set_xlabel(f"Inputs ({', '.join(spec.input_names)})")
            ax_dyn.set_xlabel("Time")

    plt.tight_layout()
    plt.savefig(out_path, dpi=160)
    plt.close(fig)


def plot_oscillator_trace(spec: ModelSpec, rep: EvaluationReport, out_path: Path) -> None:
    """Plot baseline output waveform for an oscillator model."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8.0, 4.2))
    ax.plot(rep.trace_times, rep.trace_out, color="#1d3557", linewidth=1.8)
    ax.axvline(spec.burn_in, color="#e63946", linestyle="--", linewidth=1.1, label=f"burn-in ({spec.burn_in:.0f})")
    period_str = f"{rep.mean_period:.1f}" if rep.mean_period is not None else "N/A"
    ax.set_title(f"{spec.name} | peaks={rep.peak_count}, period={period_str}, amp={rep.amplitude:.1f}")
    ax.set_xlabel("Time")
    ax.set_ylabel(spec.output)
    ax.legend(frameon=False)
    ax.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(out_path, dpi=160)
    plt.close(fig)
