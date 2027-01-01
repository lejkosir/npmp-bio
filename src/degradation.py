"""Model-agnostic evolutionary degradation simulator based on turbidostat population dynamics.

Implements state-space population ODEs (Ingram & Stan, Nature Communications 2023)
coupled with burden-dependent growth rates and empirical mutation regimes
(Sleight et al. 2010; Lee et al. 2012).
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp

from src.sbml_model import SBMLAnalysis, inspect_sbml, load_as_sbml, mutate_reaction_knockout
from src.spec import ModelSpec
from src.tester import evaluate_model


@dataclass
class FaultState:
    idx: int
    bitmask: str
    n_faults: int
    broken_reactions: list[str]
    broken_species: list[str]
    functional: bool
    accuracy: float
    mean_burden: float
    relative_growth: float


@dataclass
class StateLandscape:
    spec_id: str
    spec_name: str
    production_rxn_ids: list[str]
    states: list[FaultState]
    bitmask_to_idx: dict[str, int]
    c_burden: float
    exhaustive: bool


@dataclass
class DegradationResult:
    spec_id: str
    spec_name: str
    z_m: float
    population_size: int
    generations: np.ndarray
    cell_counts: np.ndarray
    functional_fraction: np.ndarray
    intact_fraction: np.ndarray
    mutated_functional_fraction: np.ndarray
    broken_fraction: np.ndarray
    mean_growth_rate: np.ndarray
    t_half: float | None
    t_90: float | None
    landscape: StateLandscape


def _apply_multi_knockout(sbml_str: str, rxn_ids: list[str]) -> str:
    mutated = sbml_str
    for rid in rxn_ids:
        mutated = mutate_reaction_knockout(mutated, rid)
    return mutated


def build_state_landscape(
    spec: ModelSpec,
    c_burden: float | None = None,
    max_exhaustive_dims: int = 8,
    analysis: SBMLAnalysis | None = None,
) -> StateLandscape:
    """Build the fault-state fitness and functionality landscape for any SBML/Antimony model."""
    sbml_str = load_as_sbml(spec.model_path)
    ana = analysis if analysis is not None else inspect_sbml(sbml_str, input_ranges=spec.inputs)

    prod_rxns = ana.production_reactions
    rxn_ids = [r.id for r in prod_rxns]
    rxn_to_sp = {r.id: r.net_produced[0] for r in prod_rxns}
    d = len(rxn_ids)

    if d <= max_exhaustive_dims:
        exhaustive = True
        masks = ["".join(bits) for bits in itertools.product(("1", "0"), repeat=d)]
    else:
        exhaustive = False
        masks = ["1" * d]
        for i in range(d):
            m = ["1"] * d
            m[i] = "0"
            masks.append("".join(m))
        for i in range(d):
            for j in range(i + 1, d):
                m = ["1"] * d
                m[i] = "0"
                m[j] = "0"
                masks.append("".join(m))
        masks.append("0" * d)

    base_rep = evaluate_model(spec, sbml_str=sbml_str, run_dynamic=False)
    # Default burden calibration: 15% growth penalty for the healthy baseline state
    c_b = float(c_burden) if c_burden is not None else (0.1765 / max(base_rep.mean_burden, 1e-6))

    states: list[FaultState] = []
    bitmask_to_idx: dict[str, int] = {}

    for idx, mask in enumerate(masks):
        broken_rxns = [rxn_ids[k] for k, ch in enumerate(mask) if ch == "0"]
        broken_sps = [rxn_to_sp[rid] for rid in broken_rxns]
        n_faults = len(broken_rxns)

        if n_faults == 0:
            rep = base_rep
        else:
            mut_sbml = _apply_multi_knockout(sbml_str, broken_rxns)
            rep = evaluate_model(
                spec,
                sbml_str=mut_sbml,
                run_dynamic=False,
                baseline_period=base_rep.mean_period,
            )

        if spec.type == "combinational":
            func = (rep.error_message is None) and (rep.static_pass_count == len(rep.static_rows))
            acc = rep.static_accuracy if rep.error_message is None else 0.0
        else:
            func = rep.passed
            acc = 1.0 if rep.passed else 0.0

        burden = rep.mean_burden if rep.error_message is None else 0.0
        rel_growth = 1.0 / (1.0 + c_b * max(burden, 0.0))

        states.append(
            FaultState(
                idx=idx,
                bitmask=mask,
                n_faults=n_faults,
                broken_reactions=broken_rxns,
                broken_species=broken_sps,
                functional=func,
                accuracy=acc,
                mean_burden=burden,
                relative_growth=rel_growth,
            )
        )
        bitmask_to_idx[mask] = idx

    return StateLandscape(
        spec_id=spec.id,
        spec_name=spec.name,
        production_rxn_ids=rxn_ids,
        states=states,
        bitmask_to_idx=bitmask_to_idx,
        c_burden=c_b,
        exhaustive=exhaustive,
    )


def _interpolate_crossing(gens: np.ndarray, frac: np.ndarray, level: float) -> float | None:
    below = np.where(frac <= level)[0]
    if len(below) == 0:
        return None
    i = int(below[0])
    if i == 0:
        return float(gens[0])
    g0, g1 = gens[i - 1], gens[i]
    f0, f1 = frac[i - 1], frac[i]
    if f0 == f1:
        return float(g1)
    return float(g0 + (level - f0) * (g1 - g0) / (f1 - f0))


def simulate_degradation(
    landscape: StateLandscape,
    z_m: float = 1e-5,
    max_generations: int = 500,
    population_size: int = 100_000,
) -> DegradationResult:
    """Integrate turbidostat population ODEs across fault states over generations."""
    n_states = len(landscape.states)
    d = len(landscape.production_rxn_ids)
    lambdas = np.array([st.relative_growth for st in landscape.states], dtype=float)
    functional_mask = np.array([st.functional for st in landscape.states], dtype=bool)
    n_faults_arr = np.array([st.n_faults for st in landscape.states], dtype=int)

    transitions: list[tuple[int, int]] = []
    out_degree = np.zeros(n_states, dtype=int)
    for st in landscape.states:
        p_idx = st.idx
        mask = st.bitmask
        for k, ch in enumerate(mask):
            if ch == "1":
                child_mask = mask[:k] + "0" + mask[k + 1 :]
                c_idx = landscape.bitmask_to_idx.get(child_mask)
                if c_idx is not None:
                    transitions.append((p_idx, c_idx))
                    out_degree[p_idx] += 1

    parents_idx = np.array([p for p, _ in transitions], dtype=int)
    children_idx = np.array([c for _, c in transitions], dtype=int)

    y0 = np.zeros(n_states + 1, dtype=float)
    healthy_idx = landscape.bitmask_to_idx["1" * d]
    y0[healthy_idx] = 1.0
    ln2 = np.log(2.0)

    def rhs(_t: float, y: np.ndarray) -> np.ndarray:
        p = np.clip(y[:n_states], 0.0, 1.0)
        dil = float(np.dot(lambdas, p))
        dp = lambdas * (1.0 - out_degree * z_m) * p - dil * p
        if len(parents_idx) > 0:
            flux = lambdas[parents_idx] * z_m * p[parents_idx]
            np.add.at(dp, children_idx, flux)
        dG = dil / ln2
        return np.append(dp, dG)

    min_lambda = max(float(np.min(lambdas)), 0.1)
    t_max = (max_generations * ln2) / min_lambda * 1.15

    def stop_at_max_gen(_t: float, y: np.ndarray) -> float:
        return y[-1] - float(max_generations)

    stop_at_max_gen.terminal = True
    stop_at_max_gen.direction = 1

    sol = solve_ivp(
        rhs,
        (0.0, t_max),
        y0,
        method="RK45",
        rtol=1e-7,
        atol=1e-11,
        events=stop_at_max_gen,
        dense_output=True,
    )

    gen_grid = np.arange(0, max_generations + 1, dtype=float)
    t_at_gen = np.interp(gen_grid, sol.y[-1], sol.t)
    y_at_gen = sol.sol(t_at_gen)
    probs = np.clip(y_at_gen[:n_states].T, 0.0, 1.0)
    probs = probs / np.sum(probs, axis=1, keepdims=True)
    counts = probs * float(population_size)

    func_frac = np.sum(probs[:, functional_mask], axis=1)
    intact_frac = probs[:, healthy_idx]
    mut_func_mask = functional_mask & (n_faults_arr > 0)
    mut_func_frac = np.sum(probs[:, mut_func_mask], axis=1) if np.any(mut_func_mask) else np.zeros_like(func_frac)
    broken_frac = 1.0 - func_frac
    mean_growth = probs @ lambdas

    return DegradationResult(
        spec_id=landscape.spec_id,
        spec_name=landscape.spec_name,
        z_m=z_m,
        population_size=population_size,
        generations=gen_grid,
        cell_counts=counts,
        functional_fraction=func_frac,
        intact_fraction=intact_frac,
        mutated_functional_fraction=mut_func_frac,
        broken_fraction=broken_frac,
        mean_growth_rate=mean_growth,
        t_half=_interpolate_crossing(gen_grid, func_frac, 0.5),
        t_90=_interpolate_crossing(gen_grid, func_frac, 0.9),
        landscape=landscape,
    )


def get_generation_breakdown(
    res: DegradationResult,
    generation: int,
    min_cells: float = 0.5,
) -> pd.DataFrame:
    """Return per-state cell counts and fault details at a given generation."""
    g_idx = int(np.clip(generation, 0, len(res.generations) - 1))
    counts = res.cell_counts[g_idx]
    rows = []
    for st in res.landscape.states:
        c = float(counts[st.idx])
        if c >= min_cells:
            rows.append(
                {
                    "bitmask": st.bitmask,
                    "cells": round(c, 1),
                    "pct": round(c / res.population_size * 100.0, 2),
                    "n_faults": st.n_faults,
                    "broken_reactions": ", ".join(st.broken_reactions) if st.broken_reactions else "(none)",
                    "functional": st.functional,
                    "accuracy": round(st.accuracy, 3),
                    "burden": round(st.mean_burden, 3),
                    "rel_growth": round(st.relative_growth, 4),
                }
            )
    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.sort_values(by="cells", ascending=False).reset_index(drop=True)
    return df


def plot_degradation_comparison(
    results: list[DegradationResult],
    sweep_df: pd.DataFrame,
    out_path: Path,
) -> None:
    """Plot multi-model degradation trajectories, redundant state pruning, and T_1/2 vs. z_M."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    palette = ["#457b9d", "#e9c46a", "#2a9d8f", "#e76f51", "#6d597a"]
    max_g = float(results[0].generations[-1])

    # Pick the model with the highest mutated-functional fraction for the stacked composition panel
    stacked_res = max(results, key=lambda r: float(np.max(r.mutated_functional_fraction)))

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.0))

    # Panel 1: Functional fraction vs. generations
    for i, r in enumerate(results):
        c = palette[i % len(palette)]
        t_lbl = f"T½={r.t_half:.1f} g" if r.t_half is not None else f"T½>{int(max_g)} g"
        axes[0].plot(
            r.generations, r.functional_fraction * 100.0,
            linewidth=2.3, color=c, label=f"{r.spec_name} ({t_lbl})",
        )
        if r.t_half is not None:
            axes[0].scatter([r.t_half], [50.0], color=c, edgecolor="#1d3557", zorder=5, s=45)

    axes[0].axhline(50.0, color="#e63946", linestyle="--", linewidth=1.1, label="50% threshold (T½)")
    axes[0].set_title(f"Population degradation ($z_M = {results[0].z_m:.0e}$)")
    axes[0].set_xlabel("Generations")
    axes[0].set_ylabel("Functional population [%]")
    axes[0].set_ylim(-2, 105)
    axes[0].legend(frameon=False, fontsize=8.2, loc="lower left")
    axes[0].grid(alpha=0.25)

    # Panel 2: Stacked population composition for the most fault-tolerant model
    g = stacked_res.generations
    axes[1].stackplot(
        g,
        stacked_res.intact_fraction * 100.0,
        stacked_res.mutated_functional_fraction * 100.0,
        stacked_res.broken_fraction * 100.0,
        labels=["Intact (0 faults)", "Mutated, still functional", "Broken (non-functional)"],
        colors=["#2a9d8f", "#f4a261", "#e63946"],
        alpha=0.85,
    )
    axes[1].set_title(f"Population composition: {stacked_res.spec_name}")
    axes[1].set_xlabel("Generations")
    axes[1].set_ylabel("Population share [%]")
    axes[1].set_ylim(0, 100)
    axes[1].legend(frameon=True, facecolor="white", framealpha=0.88, fontsize=8.2, loc="center right")
    axes[1].grid(alpha=0.2)

    # Panel 3: Evolutionary half-life vs. mutation rate
    for i, r in enumerate(results):
        sub = sweep_df[sweep_df["spec_id"] == r.spec_id]
        if not sub.empty:
            axes[2].plot(
                sub["z_m"], sub["t_half"].fillna(max_g),
                marker="o", linewidth=2.1, color=palette[i % len(palette)], label=r.spec_name,
            )
    axes[2].set_xscale("log")
    axes[2].set_title("Evolutionary half-life $T_{1/2}$ vs. mutation rate")
    axes[2].set_xlabel("Mutation probability per reaction per generation ($z_M$)")
    axes[2].set_ylabel("Half-life $T_{1/2}$ [generations]")
    axes[2].legend(frameon=False, fontsize=8.2, loc="upper right")
    axes[2].grid(True, which="both", alpha=0.25)

    plt.tight_layout()
    plt.savefig(out_path, dpi=160)
    plt.close(fig)


def plot_single_degradation(res: DegradationResult, out_path: Path) -> None:
    """Plot fault-count growth landscape and degradation curve for a single model."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.8))

    df_st = pd.DataFrame([s.__dict__ for s in res.landscape.states])
    by_k = df_st.groupby("n_faults")["relative_growth"].mean().reset_index()
    g0 = float(df_st[df_st["n_faults"] == 0]["relative_growth"].iloc[0])

    axes[0].bar(by_k["n_faults"], by_k["relative_growth"], color="#457b9d", edgecolor="#1d3557", linewidth=0.8)
    axes[0].axhline(g0, color="#e63946", linestyle="--", linewidth=1.2, label="Healthy baseline (0 faults)")
    axes[0].set_title(f"{res.spec_name}: mean growth rate by fault count")
    axes[0].set_xlabel("Number of knocked-out production reactions")
    axes[0].set_ylabel("Relative growth rate ($\\lambda / \\lambda_{max}$)")
    axes[0].set_ylim(max(0.0, float(by_k["relative_growth"].min()) - 0.1), 1.08)
    axes[0].legend(frameon=False, fontsize=8.5)
    axes[0].grid(axis="y", alpha=0.25)

    axes[1].plot(res.generations, res.functional_fraction * 100.0, color="#1d3557", linewidth=2.2, label="Functional cells")
    axes[1].plot(res.generations, res.broken_fraction * 100.0, color="#e63946", linestyle="--", linewidth=1.8, label="Broken mutants")
    axes[1].axhline(50.0, color="gray", linestyle=":", linewidth=1.0)
    t_lbl = f"T½ = {res.t_half:.1f} g" if res.t_half is not None else f"T½ > {int(res.generations[-1])} g"
    axes[1].set_title(f"Evolutionary degradation ($z_M = {res.z_m:.0e}$, {t_lbl})")
    axes[1].set_xlabel("Generations")
    axes[1].set_ylabel("Population share [%]")
    axes[1].set_ylim(-2, 105)
    axes[1].legend(frameon=False)
    axes[1].grid(alpha=0.25)

    plt.tight_layout()
    plt.savefig(out_path, dpi=160)
    plt.close(fig)
