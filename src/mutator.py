"""Model-agnostic mutation testing engine and automatic regulatory graph visualizer."""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd

from src.sbml_model import (
    SBMLAnalysis,
    inspect_sbml,
    load_as_sbml,
    mutate_add_crosstalk,
    mutate_delete_regulator,
    mutate_flip_regulator,
    mutate_reaction_knockout,
    mutate_reaction_scale,
    mutate_scale_parameter,
)
from src.spec import ModelSpec
from src.tester import EvaluationReport, evaluate_model

MutationCategory = Literal[
    "reaction_knockout",
    "reaction_partial",
    "wire_delete",
    "regulation_flip",
    "crosstalk",
    "param_shift",
]

CATEGORY_LABELS: list[tuple[MutationCategory, str]] = [
    ("reaction_knockout", "Reaction\nknockout"),
    ("reaction_partial", "Partial\nreduction"),
    ("wire_delete", "Wire\ndeletion"),
    ("regulation_flip", "Regulation\nflip"),
    ("crosstalk", "Crosstalk"),
    ("param_shift", "Parameter\nshift"),
]


@dataclass
class Mutant:
    mutant_id: str
    spec_id: str
    category: MutationCategory
    target: str
    reaction_id: str | None
    description: str
    sbml_str: str
    severity: float = 1.0


@dataclass
class MutantEval:
    mutant_id: str
    spec_id: str
    category: str
    target: str
    reaction_id: str | None
    description: str
    killed: bool
    static_pass: int
    dynamic_pass: int
    glitch_count: int
    on_off_ratio: float
    amplitude: float
    mean_period: float | None
    mean_burden: float
    killed_by_static: bool
    killed_by_dynamic_only: bool


def generate_mutants(
    spec: ModelSpec,
    analysis: SBMLAnalysis | None = None,
    baseline_report: EvaluationReport | None = None,
    max_crosstalk_per_rxn: int | None = None,
) -> tuple[list[Mutant], SBMLAnalysis, EvaluationReport]:
    """Generate structural, crosstalk, and parametric mutants from any SBML/Antimony model."""
    sbml_str = load_as_sbml(spec.model_path)
    ana = analysis if analysis is not None else inspect_sbml(sbml_str, input_ranges=spec.inputs)
    base = baseline_report if baseline_report is not None else evaluate_model(spec, sbml_str=sbml_str)

    # Infer characteristic concentration scale per species from baseline simulation
    species_scale: dict[str, float] = {}
    for inp, (_, hi) in spec.inputs.items():
        species_scale[inp] = max(0.25 * hi, 0.1)
    for sid in ana.floating_species:
        hi = base.species_max.get(sid, 1.0)
        species_scale[sid] = max(0.25 * hi, 0.1)

    all_candidate_regulators = sorted(set(ana.floating_species) | set(spec.input_names))
    mutants: list[Mutant] = []

    for rxn in ana.production_reactions:
        rid = rxn.id
        target_sp = rxn.net_produced[0]
        reg_ids = [e.source for e in rxn.regulators]

        # 1. Production reaction knockout
        mutants.append(
            Mutant(
                mutant_id=f"{spec.id}__ko_{rid}",
                spec_id=spec.id,
                category="reaction_knockout",
                target=target_sp,
                reaction_id=rid,
                description=f"Knockout production reaction {rid} (-> {target_sp})",
                sbml_str=mutate_reaction_knockout(sbml_str, rid),
                severity=1.0,
            )
        )

        # 2. Partial production reduction (50% and 20%)
        for frac in (0.5, 0.2):
            mutants.append(
                Mutant(
                    mutant_id=f"{spec.id}__part_{rid}_{int(frac * 100)}",
                    spec_id=spec.id,
                    category="reaction_partial",
                    target=target_sp,
                    reaction_id=rid,
                    description=f"Scale {rid} rate to {int(frac * 100)}%",
                    sbml_str=mutate_reaction_scale(sbml_str, rid, frac),
                    severity=1.0 - frac,
                )
            )

        # 3. Single regulatory wire deletion
        for edge in rxn.regulators:
            mutants.append(
                Mutant(
                    mutant_id=f"{spec.id}__delwire_{edge.source}_to_{rid}",
                    spec_id=spec.id,
                    category="wire_delete",
                    target=target_sp,
                    reaction_id=rid,
                    description=f"Delete regulatory edge {edge.source} -> {target_sp} ({rid})",
                    sbml_str=mutate_delete_regulator(sbml_str, rid, edge.source),
                    severity=1.0,
                )
            )

        # 4. Monotonic regulation inversion
        for edge in rxn.regulators:
            ref_val = species_scale.get(edge.source, 0.5)
            mutants.append(
                Mutant(
                    mutant_id=f"{spec.id}__flip_{edge.source}_to_{rid}",
                    spec_id=spec.id,
                    category="regulation_flip",
                    target=target_sp,
                    reaction_id=rid,
                    description=f"Flip regulation {edge.source} -> {target_sp} ({rid})",
                    sbml_str=mutate_flip_regulator(sbml_str, rid, edge.source, ref_val),
                    severity=1.0,
                )
            )

        # 5. Nonspecific crosstalk (all non-connected pairs by default)
        foreign_candidates = [
            s for s in all_candidate_regulators if s != target_sp and s not in reg_ids
        ]
        selected_foreign = (
            foreign_candidates
            if max_crosstalk_per_rxn is None
            else foreign_candidates[:max_crosstalk_per_rxn]
        )
        for foreign in selected_foreign:
            k_ref = species_scale.get(foreign, 0.5)
            for weight in (0.25, 0.5):
                mutants.append(
                    Mutant(
                        mutant_id=f"{spec.id}__ct_{foreign}_to_{rid}_w{int(weight * 100)}",
                        spec_id=spec.id,
                        category="crosstalk",
                        target=target_sp,
                        reaction_id=rid,
                        description=f"Crosstalk {foreign} --| {target_sp} ({rid}, w={weight})",
                        sbml_str=mutate_add_crosstalk(sbml_str, rid, foreign, weight, k_ref),
                        severity=weight,
                    )
                )

    # 6. Global constant parameter perturbations (0.5x and 2.0x)
    for param_id in sorted(ana.tunable_parameters.keys()):
        matched_sp = "GLOBAL"
        for sp in sorted(ana.internal_species, key=len, reverse=True):
            if param_id.endswith(f"_{sp}") or param_id == sp:
                matched_sp = sp
                break
        for factor in (0.5, 2.0):
            mutants.append(
                Mutant(
                    mutant_id=f"{spec.id}__param_{param_id}_x{str(factor).replace('.', 'p')}",
                    spec_id=spec.id,
                    category="param_shift",
                    target=matched_sp,
                    reaction_id=None,
                    description=f"Scale parameter {param_id} by {factor}x",
                    sbml_str=mutate_scale_parameter(sbml_str, param_id, factor),
                    severity=0.5,
                )
            )

    return mutants, ana, base


def run_mutation_testing(
    spec: ModelSpec,
    mutants: list[Mutant] | None = None,
    baseline_report: EvaluationReport | None = None,
    input_subset: list[tuple[int, ...]] | None = None,
    run_dynamic: bool = True,
    max_crosstalk_per_rxn: int | None = None,
) -> tuple[list[MutantEval], SBMLAnalysis, EvaluationReport]:
    """Evaluate all generated mutants for any combinational or oscillator ModelSpec."""
    if mutants is None or baseline_report is None:
        mut_list, ana, base = generate_mutants(spec, max_crosstalk_per_rxn=max_crosstalk_per_rxn)
    else:
        mut_list = mutants
        base = baseline_report
        ana = inspect_sbml(load_as_sbml(spec.model_path), input_ranges=spec.inputs)

    evals: list[MutantEval] = []
    for m in mut_list:
        rep = evaluate_model(
            spec,
            sbml_str=m.sbml_str,
            input_subset=input_subset,
            run_dynamic=run_dynamic,
            baseline_period=base.mean_period,
        )
        if spec.type == "combinational":
            static_ok = (rep.error_message is None) and (rep.static_pass_count == len(rep.static_rows))
            dyn_ok = (
                (rep.error_message is None)
                and (rep.dynamic_pass_count == len(rep.dynamic_steps))
                and (rep.glitch_count == 0)
            )
            killed = not (static_ok and dyn_ok)
            killed_static = not static_ok
            killed_dyn_only = static_ok and (not dyn_ok)
        else:
            killed = not rep.passed
            killed_static = killed
            killed_dyn_only = False

        evals.append(
            MutantEval(
                mutant_id=m.mutant_id,
                spec_id=m.spec_id,
                category=m.category,
                target=m.target,
                reaction_id=m.reaction_id,
                description=m.description,
                killed=killed,
                static_pass=rep.static_pass_count,
                dynamic_pass=rep.dynamic_pass_count,
                glitch_count=rep.glitch_count,
                on_off_ratio=rep.on_off_ratio,
                amplitude=rep.amplitude,
                mean_period=rep.mean_period,
                mean_burden=rep.mean_burden,
                killed_by_static=killed_static,
                killed_by_dynamic_only=killed_dyn_only,
            )
        )
    return evals, ana, base


def run_coverage_comparison(
    spec: ModelSpec, max_crosstalk_per_rxn: int | None = None
) -> pd.DataFrame:
    """Compare mutation detection across weak (25%), medium (50%), full static, and dynamic suites."""
    if spec.type != "combinational":
        raise ValueError("Test suite coverage comparison applies only to combinational models.")

    all_combos = list(itertools.product((0, 1), repeat=len(spec.input_names)))
    n_tot = len(all_combos)
    weak_n = max(2, n_tot // 4)
    med_n = max(weak_n + 1, n_tot // 2)

    weak_subset = [all_combos[0], all_combos[-1]] if weak_n == 2 else all_combos[:weak_n]
    med_subset = all_combos[:med_n]

    mutants, _, base = generate_mutants(spec, max_crosstalk_per_rxn=max_crosstalk_per_rxn)
    suites: list[tuple[str, list[tuple[int, ...]] | None, bool]] = [
        (f"Weak ({int(len(weak_subset) / n_tot * 100)}%)", weak_subset, False),
        (f"Medium ({int(len(med_subset) / n_tot * 100)}%)", med_subset, False),
        ("Full static (100%)", None, False),
        ("Full + dynamic", None, True),
    ]

    rows = []
    for suite_name, subset, use_dyn in suites:
        evals, _, _ = run_mutation_testing(
            spec, mutants=mutants, baseline_report=base, input_subset=subset, run_dynamic=use_dyn
        )
        df = pd.DataFrame([e.__dict__ for e in evals])
        structural = df[df["category"].isin(["reaction_knockout", "wire_delete", "regulation_flip"])]
        parametric = df[df["category"].isin(["reaction_partial", "param_shift", "crosstalk"])]
        rows.append(
            {
                "suite": suite_name,
                "total_mutation_score": df["killed"].mean() * 100.0,
                "structural_killed_pct": structural["killed"].mean() * 100.0,
                "parametric_killed_pct": parametric["killed"].mean() * 100.0,
                "killed_dynamic_only": int(df["killed_by_dynamic_only"].sum()),
            }
        )
    return pd.DataFrame(rows)


def _auto_layout(G: nx.DiGraph, input_ids: list[str]) -> dict[str, tuple[float, float]]:
    """Compute layered layout for DAGs and cycle-ordered circular layout for cyclic graphs."""
    if nx.is_directed_acyclic_graph(G):
        layers: dict[str, int] = {}
        for node in nx.topological_sort(G):
            preds = list(G.predecessors(node))
            layers[node] = 0 if (not preds or node in input_ids) else max(layers[p] for p in preds) + 1

        by_layer: dict[int, list[str]] = {}
        for node, lyr in layers.items():
            by_layer.setdefault(lyr, []).append(node)

        pos: dict[str, tuple[float, float]] = {}
        for lyr, nodes in sorted(by_layer.items()):
            nodes_sorted = sorted(nodes, reverse=True)
            k = len(nodes_sorted)
            for idx, node in enumerate(nodes_sorted):
                pos[node] = (lyr * 1.6, (idx - (k - 1) / 2.0) * 1.15)
        return pos

    try:
        cycles = list(nx.simple_cycles(G))
        if cycles:
            main_cycle = max(cycles, key=len)
            order = list(main_cycle) + [n for n in G.nodes() if n not in main_cycle]
            angles = np.linspace(0, 2 * np.pi, len(order), endpoint=False)
            return {n: (float(np.cos(a)), float(np.sin(a))) for n, a in zip(order, angles)}
    except Exception:
        pass
    return nx.circular_layout(G)


def draw_robustness_graph_on_ax(
    ax: plt.Axes,
    spec: ModelSpec,
    analysis: SBMLAnalysis,
    df_model: pd.DataFrame,
    cmap=plt.cm.RdYlGn,
) -> None:
    """Draw regulatory graph colored by per-species mutation survival and edge sign."""
    G = nx.DiGraph()
    for inp in analysis.input_ids:
        G.add_node(inp)
    for sp in analysis.internal_species:
        G.add_node(sp)
    for edge in analysis.edges:
        G.add_edge(edge.source, edge.target_species, sign=edge.sign)

    pos = _auto_layout(G, analysis.input_ids)
    node_colors = []
    node_labels = {}
    for node in G.nodes():
        if node in analysis.input_ids:
            node_colors.append("#d9e6f2")
            node_labels[node] = node
        else:
            nsub = df_model[df_model["target"] == node]
            surv = (1.0 - nsub["killed"].mean()) if len(nsub) else 0.5
            node_colors.append(cmap(surv))
            node_labels[node] = f"{node}\n{surv * 100:.0f}%"

    act_edges = [(u, v) for u, v, d in G.edges(data=True) if d.get("sign") == "activation"]
    rep_edges = [(u, v) for u, v, d in G.edges(data=True) if d.get("sign") == "repression"]
    unk_edges = [(u, v) for u, v, d in G.edges(data=True) if d.get("sign") not in ("activation", "repression")]

    conn = "arc3,rad=0.12" if not nx.is_directed_acyclic_graph(G) else "arc3,rad=0.0"
    if rep_edges:
        nx.draw_networkx_edges(
            G, pos, edgelist=rep_edges, ax=ax, edge_color="#b5172c",
            arrows=True, arrowsize=14, node_size=1450, width=1.6, connectionstyle=conn,
        )
    if act_edges:
        nx.draw_networkx_edges(
            G, pos, edgelist=act_edges, ax=ax, edge_color="#2a9d8f",
            arrows=True, arrowsize=14, node_size=1450, width=1.8, style="dashed", connectionstyle=conn,
        )
    if unk_edges:
        nx.draw_networkx_edges(
            G, pos, edgelist=unk_edges, ax=ax, edge_color="#666666",
            arrows=True, arrowsize=12, node_size=1450, width=1.2, connectionstyle=conn,
        )

    nx.draw_networkx_nodes(
        G, pos, ax=ax, node_color=node_colors, node_size=1450, edgecolors="#1d3557", linewidths=1.4
    )
    nx.draw_networkx_labels(G, pos, labels=node_labels, ax=ax, font_size=8.5, font_weight="bold")
    ax.set_title(f"{spec.name}\n(red = repression, green dashed = activation)", fontsize=9.5)
    ax.axis("off")


def plot_mutation_comparison(
    specs: list[ModelSpec],
    df_all: pd.DataFrame,
    out_path: Path,
    df_suites: pd.DataFrame | None = None,
    suite_spec_name: str = "",
) -> None:
    """Plot mutation survival across models and optional test-suite strength comparison."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ncols = 2 if df_suites is not None else 1
    fig, axes = plt.subplots(1, ncols, figsize=(7.5 * ncols, 5.2))
    ax0 = axes[0] if ncols == 2 else axes

    palette = ["#457b9d", "#e9c46a", "#2a9d8f", "#e76f51", "#6d597a", "#264653"]
    x = np.arange(len(CATEGORY_LABELS))
    width = 0.78 / max(len(specs), 1)

    for i, spec in enumerate(specs):
        sub = df_all[df_all["spec_id"] == spec.id]
        surv = [
            (1.0 - sub[sub["category"] == ck]["killed"].mean()) * 100.0 if len(sub[sub["category"] == ck]) else 0.0
            for ck, _ in CATEGORY_LABELS
        ]
        offset = (i - (len(specs) - 1) / 2.0) * width
        ax0.bar(
            x + offset,
            surv,
            width=width,
            label=spec.name,
            color=palette[i % len(palette)],
            edgecolor="#1d3557",
            linewidth=0.7,
        )

    ax0.set_xticks(x)
    ax0.set_xticklabels([lbl for _, lbl in CATEGORY_LABELS], fontsize=9)
    ax0.set_ylabel("Mutant survival rate [%]")
    ax0.set_ylim(0, 128)
    ax0.set_title("Mutation survival across model architectures")
    ax0.legend(frameon=False, loc="upper center", ncol=min(len(specs), 2), fontsize=8.5)
    ax0.grid(axis="y", alpha=0.25)

    if df_suites is not None:
        ax1 = axes[1]
        sx = np.arange(len(df_suites))
        w2 = 0.34
        ax1.bar(
            sx - w2 / 2,
            df_suites["structural_killed_pct"],
            width=w2,
            label="Structural mutations (KO, wire, flip)",
            color="#e63946",
            edgecolor="#1d3557",
            linewidth=0.7,
        )
        ax1.bar(
            sx + w2 / 2,
            df_suites["parametric_killed_pct"],
            width=w2,
            label="Parametric + crosstalk mutations",
            color="#264653",
            edgecolor="#1d3557",
            linewidth=0.7,
        )
        ax1.set_xticks(sx)
        ax1.set_xticklabels(df_suites["suite"], fontsize=8.5)
        ax1.set_ylabel("Detected mutations (Mutation Score) [%]")
        ax1.set_ylim(0, 128)
        ax1.set_title(f"Test suite strength vs. robustness ({suite_spec_name})")
        ax1.legend(frameon=False, loc="upper left", fontsize=8.5)
        ax1.grid(axis="y", alpha=0.25)

    plt.tight_layout()
    plt.savefig(out_path, dpi=160)
    plt.close(fig)


def plot_robustness_graphs(
    specs: list[ModelSpec],
    analyses: dict[str, SBMLAnalysis],
    df_all: pd.DataFrame,
    out_path: Path,
) -> None:
    """Plot side-by-side regulatory robustness graphs for any list of specs."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    n = len(specs)
    fig, axes = plt.subplots(1, n, figsize=(5.6 * n, 5.4))
    axes_list = [axes] if n == 1 else list(axes)
    cmap = plt.cm.RdYlGn

    for ax, spec in zip(axes_list, specs):
        draw_robustness_graph_on_ax(ax, spec, analyses[spec.id], df_all[df_all["spec_id"] == spec.id], cmap)

    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(vmin=0, vmax=100))
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=axes_list, fraction=0.025, pad=0.02)
    cbar.set_label("Species robustness (% surviving mutations)")
    plt.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_single_model_report(
    spec: ModelSpec,
    analysis: SBMLAnalysis,
    base_rep: EvaluationReport,
    df_model: pd.DataFrame,
    out_path: Path,
) -> None:
    """Create a 3-panel summary report (baseline trace, regulatory graph, mutation breakdown)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.9))

    if spec.type == "oscillator":
        axes[0].plot(base_rep.trace_times, base_rep.trace_out, color="#1d3557", linewidth=1.8)
        axes[0].axvline(spec.burn_in, color="#e63946", linestyle="--", linewidth=1.1, label=f"burn-in ({spec.burn_in:.0f})")
        p_str = f"{base_rep.mean_period:.1f}" if base_rep.mean_period is not None else "N/A"
        axes[0].set_title(f"Baseline: {spec.output}\n(peaks={base_rep.peak_count}, T={p_str}, amp={base_rep.amplitude:.0f})")
        axes[0].set_xlabel("Time")
        axes[0].legend(frameon=False)
    else:
        labels = ["".join(map(str, r.bits)) for r in base_rep.static_rows]
        vals = [r.out_val for r in base_rep.static_rows]
        colors = ["#2a9d8f" if r.expected == 1 else "#457b9d" for r in base_rep.static_rows]
        axes[0].bar(labels, vals, color=colors, edgecolor="#1d3557", linewidth=0.8)
        axes[0].axhline(spec.threshold, color="#e63946", linestyle="--", linewidth=1.1)
        axes[0].set_title(f"Baseline steady-state: {spec.output}\n(ON/OFF={base_rep.on_off_ratio:.1f}x)")
        axes[0].set_xlabel(f"Inputs ({', '.join(spec.input_names)})")
    axes[0].set_ylabel(spec.output)
    axes[0].grid(alpha=0.25)

    draw_robustness_graph_on_ax(axes[1], spec, analysis, df_model)

    surv = [
        (1.0 - df_model[df_model["category"] == ck]["killed"].mean()) * 100.0 if len(df_model[df_model["category"] == ck]) else 0.0
        for ck, _ in CATEGORY_LABELS
    ]
    axes[2].bar([lbl for _, lbl in CATEGORY_LABELS], surv, color="#2a9d8f", edgecolor="#1d3557", linewidth=0.8)
    axes[2].set_ylim(0, 115)
    axes[2].set_ylabel("Mutant survival [%]")
    axes[2].set_title(f"Mutation summary ({len(df_model)} mutants)\nOverall survival: {(1 - df_model['killed'].mean()) * 100:.1f}%")
    axes[2].grid(axis="y", alpha=0.25)

    plt.tight_layout()
    plt.savefig(out_path, dpi=160)
    plt.close(fig)
