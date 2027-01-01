"""Mutacijsko testiranje, primerjava šibkih/močnih testov in grafi odpornosti za MAJ3 (Tema 2.7)."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd

from src.circuits import CIRCUITS, CircuitSpec
from src.tester import evaluate_circuit

ROOT_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT_DIR / "results"

MutationCategory = Literal[
    "promoter_knockout",
    "promoter_partial",
    "wire_delete",
    "regulation_flip",
    "crosstalk",
    "param_shift",
]


@dataclass
class Mutant:
    mutant_id: str
    circuit_id: str
    category: MutationCategory
    target: str              # ciljni gen / promotor (npr. G1, OUT, OUTa)
    description: str
    source: str
    severity: float = 1.0    # 1.0 = popolna okvara, 0.5 = srednja, 0.25 = blažja


@dataclass
class MutantEval:
    mutant_id: str
    circuit_id: str
    category: str
    target: str
    description: str
    killed: bool
    static_pass: int
    dynamic_pass: int
    glitch_count: int
    on_off_ratio: float
    mean_burden_rpu: float
    killed_by_static: bool
    killed_by_dynamic_only: bool


# --- Pomožne funkcije za parsanje in mutiranje Antimony zapisov ---

PROD_RE = re.compile(
    r"^(\s*prod_([A-Za-z0-9_]+)\s*:\s*->\s*([A-Za-z0-9_]+)\s*;\s*)(.+?)(;\s*)$",
    re.MULTILINE,
)


def parse_promoters(source: str) -> list[dict[str, str]]:
    """Iz Antimony modela izlušči vse tvorbene reakcije (promotorje) in njihove vhode."""
    promoters: list[dict[str, str]] = []
    for m in PROD_RE.finditer(source):
        prom_id = m.group(2)
        species = m.group(3)
        rate_expr = m.group(4)
        # Izlušči izraz znotraj ((...) / K_...) ali (X / K_...)
        in_match = re.search(r"\(\s*\(?([A-Za-z0-9_\s\+]+?)\)?\s*/\s*K_" + re.escape(prom_id), rate_expr)
        inputs: list[str] = []
        if in_match:
            inputs = [tok.strip() for tok in in_match.group(1).split("+") if tok.strip()]
        promoters.append(
            {
                "prom_id": prom_id,
                "species": species,
                "rate_expr": rate_expr,
                "inputs": inputs,
                "full_match": m.group(0),
            }
        )
    return promoters


def _replace_param(source: str, param_name: str, new_value: float) -> str:
    pattern = re.compile(rf"(\b{re.escape(param_name)}\s*=\s*)([0-9eE\.\-\+]+)")
    new_src, count = pattern.subn(rf"\g<1>{new_value:.6g}", source, count=1)
    if count != 1:
        raise ValueError(f"Parameter '{param_name}' ni bil najden natanko enkrat.")
    return new_src


def _get_param(source: str, param_name: str) -> float:
    m = re.search(rf"\b{re.escape(param_name)}\s*=\s*([0-9eE\.\-\+]+)", source)
    if not m:
        raise ValueError(f"Parameter '{param_name}' ne obstaja v modelu.")
    return float(m.group(1))


def generate_mutants(spec: CircuitSpec) -> list[Mutant]:
    """Generira celoten nabor strukturnih, crosstalk in parametričnih mutantov za izbrano vezje."""
    src = spec.load_source()
    promoters = parse_promoters(src)
    mutants: list[Mutant] = []

    all_species = sorted({p["species"] for p in promoters} | {"A", "B", "C"})

    for p in promoters:
        pid = p["prom_id"]
        sp = p["species"]
        inputs = p["inputs"]

        ymax = _get_param(src, f"ymax_{pid}")
        ymin = _get_param(src, f"ymin_{pid}")
        k_val = _get_param(src, f"K_{pid}")
        n_val = _get_param(src, f"n_{pid}")
        delta_name = f"delta_{pid}" if re.search(rf"\bdelta_{re.escape(pid)}\s*=", src) else f"delta_{sp}"
        delta_val = _get_param(src, delta_name)

        # 1. Popolna okvara promotorja (knockout: ymax=0, ymin=0) — Sleight 2010 / Ingram M-state
        ko_src = _replace_param(_replace_param(src, f"ymax_{pid}", 0.0), f"ymin_{pid}", 0.0)
        mutants.append(
            Mutant(
                mutant_id=f"{spec.id}__ko_{pid}",
                circuit_id=spec.id,
                category="promoter_knockout",
                target=pid,
                description=f"Popoln izpad promotorja {pid} (ymax=0, ymin=0)",
                source=ko_src,
                severity=1.0,
            )
        )

        # 2. Delna okvara promotorja (slabljenje na 50 % in 20 %) — Ingram I-state
        for frac in (0.5, 0.2):
            part_src = _replace_param(src, f"ymax_{pid}", max(ymin + 1e-4, ymax * frac))
            mutants.append(
                Mutant(
                    mutant_id=f"{spec.id}__part_{pid}_{int(frac*100)}",
                    circuit_id=spec.id,
                    category="promoter_partial",
                    target=pid,
                    description=f"Delna okvara {pid} (ymax * {frac})",
                    source=part_src,
                    severity=1.0 - frac,
                )
            )

        # 3. Izbris posamezne vhodne povezave (izguba vezavnega mesta)
        for inp in inputs:
            remaining = [x for x in inputs if x != inp]
            new_in_expr = " + ".join(remaining) if remaining else "0.0"
            old_in_expr = " + ".join(inputs)
            mut_rate = p["rate_expr"].replace(f"({old_in_expr})", f"({new_in_expr})", 1)
            if mut_rate == p["rate_expr"]:
                mut_rate = p["rate_expr"].replace(f"({inp} / K_{pid})", f"(0.0 / K_{pid})", 1)
            mut_src = src.replace(p["rate_expr"], mut_rate, 1)
            mutants.append(
                Mutant(
                    mutant_id=f"{spec.id}__delwire_{inp}_to_{pid}",
                    circuit_id=spec.id,
                    category="wire_delete",
                    target=pid,
                    description=f"Izbris povezave {inp} -> {pid}",
                    source=mut_src,
                    severity=1.0,
                )
            )

        # 4. Obrat predznaka regulacije (represija -> aktivacija)
        # 1 / (1 + x^n)  --->  x^n / (1 + x^n)
        flip_pattern = re.compile(
            rf"\(ymax_{re.escape(pid)}\s*-\s*ymin_{re.escape(pid)}\)\s*/\s*\(1\s*\+\s*(\(.+?\)\^n_{re.escape(pid)})\)"
        )
        flip_rate, n_sub = flip_pattern.subn(
            rf"(ymax_{pid} - ymin_{pid}) * (\1 / (1 + \1))", p["rate_expr"], count=1
        )
        if n_sub == 1:
            mutants.append(
                Mutant(
                    mutant_id=f"{spec.id}__flip_{pid}",
                    circuit_id=spec.id,
                    category="regulation_flip",
                    target=pid,
                    description=f"Obrat regulacije na {pid} (represija -> aktivacija)",
                    source=src.replace(p["rate_expr"], flip_rate, 1),
                    severity=1.0,
                )
            )

        # 5. Biološki crosstalk (dodajanje šibke nespecifične represije iz nepovezanega signala)
        # Vzame do 2 nepovezana proteina/vhoda (ni lastna zvrst in ni med obstoječimi vhodi)
        candidates = [s for s in all_species if s != sp and s != "OUT" and s not in inputs]
        for foreign in candidates[:2]:
            for weight in (0.25, 0.5):
                old_in_expr = " + ".join(inputs)
                new_in_expr = f"{old_in_expr} + {weight}*{foreign}"
                if f"({old_in_expr})" in p["rate_expr"]:
                    ct_rate = p["rate_expr"].replace(f"({old_in_expr})", f"({new_in_expr})", 1)
                else:
                    ct_rate = p["rate_expr"].replace(
                        f"({old_in_expr} / K_{pid})", f"(({new_in_expr}) / K_{pid})", 1
                    )
                mutants.append(
                    Mutant(
                        mutant_id=f"{spec.id}__ct_{foreign}_to_{pid}_w{int(weight*100)}",
                        circuit_id=spec.id,
                        category="crosstalk",
                        target=pid,
                        description=f"Crosstalk {foreign} --| {pid} (utež {weight})",
                        source=src.replace(p["rate_expr"], ct_rate, 1),
                        severity=weight,
                    )
                )

        # 6. Parametrične mutacije: prag K (0.25x, 0.5x, 2x, 4x), strmina n -> 1.0, puščanje ymin * 5, delta * 0.3
        for factor in (0.25, 0.5, 2.0, 4.0):
            mutants.append(
                Mutant(
                    mutant_id=f"{spec.id}__K_{pid}_x{str(factor).replace('.', 'p')}",
                    circuit_id=spec.id,
                    category="param_shift",
                    target=pid,
                    description=f"Premik praga K_{pid} za {factor}x",
                    source=_replace_param(src, f"K_{pid}", k_val * factor),
                    severity=abs(np.log2(factor)) / 2.0,
                )
            )
        mutants.append(
            Mutant(
                mutant_id=f"{spec.id}__n_{pid}_soft",
                circuit_id=spec.id,
                category="param_shift",
                target=pid,
                description=f"Zmehčan preklop n_{pid}: {n_val} -> 1.0",
                source=_replace_param(src, f"n_{pid}", 1.0),
                severity=0.7,
            )
        )
        mutants.append(
            Mutant(
                mutant_id=f"{spec.id}__leak_{pid}_x5",
                circuit_id=spec.id,
                category="param_shift",
                target=pid,
                description=f"5x večje puščanje ymin_{pid}",
                source=_replace_param(src, f"ymin_{pid}", min(ymax * 0.8, ymin * 5.0)),
                severity=0.6,
            )
        )
        mutants.append(
            Mutant(
                mutant_id=f"{spec.id}__slowdeg_{pid}_x0p3",
                circuit_id=spec.id,
                category="param_shift",
                target=pid,
                description=f"Počasnejša razgradnja {delta_name} (0.3x)",
                source=_replace_param(src, delta_name, delta_val * 0.3),
                severity=0.5,
            )
        )

    return mutants


def run_mutation_testing(
    spec: CircuitSpec,
    mutants: list[Mutant] | None = None,
    input_subset: list[tuple[int, int, int]] | None = None,
    run_dynamic: bool = True,
) -> list[MutantEval]:
    """Oceni seznam mutantov na izbranem testnem naboru."""
    mut_list = mutants if mutants is not None else generate_mutants(spec)
    evals: list[MutantEval] = []

    for m in mut_list:
        rep = evaluate_circuit(
            spec,
            model_source=m.source,
            input_subset=input_subset,
            run_dynamic=run_dynamic,
        )
        static_ok = rep.static_pass_count == len(rep.static_rows)
        dyn_ok = (rep.dynamic_pass_count == len(rep.dynamic_steps)) and (rep.glitch_count == 0)
        killed = not (static_ok and dyn_ok)
        evals.append(
            MutantEval(
                mutant_id=m.mutant_id,
                circuit_id=m.circuit_id,
                category=m.category,
                target=m.target,
                description=m.description,
                killed=killed,
                static_pass=rep.static_pass_count,
                dynamic_pass=rep.dynamic_pass_count,
                glitch_count=rep.glitch_count,
                on_off_ratio=rep.on_off_ratio,
                mean_burden_rpu=rep.mean_burden_rpu,
                killed_by_static=not static_ok,
                killed_by_dynamic_only=static_ok and (not dyn_ok),
            )
        )
    return evals


def run_weak_vs_strong_comparison(spec: CircuitSpec) -> pd.DataFrame:
    """Primerja zaznavo mutacij pri šibkih (25 %), srednjih (50 %) in močnih (100 % + dinamika) testih."""
    mutants = generate_mutants(spec)
    suites: list[tuple[str, list[tuple[int, int, int]] | None, bool]] = [
        ("Šibki (25 % vhodov: 000, 111)", [(0, 0, 0), (1, 1, 1)], False),
        ("Srednji (50 % vhodov)", [(0, 0, 0), (0, 0, 1), (0, 1, 1), (1, 1, 1)], False),
        ("Polni statični (100 % vhodov)", None, False),
        ("Močni (100 % + dinamika + glitch)", None, True),
    ]

    rows = []
    for suite_name, subset, use_dyn in suites:
        evals = run_mutation_testing(spec, mutants=mutants, input_subset=subset, run_dynamic=use_dyn)
        df = pd.DataFrame([e.__dict__ for e in evals])
        structural = df[df["category"].isin(["promoter_knockout", "wire_delete", "regulation_flip"])]
        parametric = df[df["category"].isin(["promoter_partial", "param_shift", "crosstalk"])]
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


def plot_mutation_summary(df_all: pd.DataFrame, df_suites: pd.DataFrame, out_path: Path) -> None:
    """Nariše 2-panelni graf: (levo) odpornost 3 vezij po razredih mutacij, (desno) šibki vs. močni testi."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.2))

    # Levi graf: Odstotek PREŽIVELIH mutantov (= odpornost vezja) po kategorijah
    cats = [
        ("promoter_knockout", "Izpad\npromotorja"),
        ("promoter_partial", "Delna\nokvara"),
        ("wire_delete", "Izbris\npovezave"),
        ("regulation_flip", "Obrat\nregulacije"),
        ("crosstalk", "Crosstalk\n(mešanje)"),
        ("param_shift", "Nihanje\nparametrov"),
    ]
    circuit_order = ["4gate", "cello_6gate", "redundant"]
    circuit_labels = {
        "4gate": "Kompaktna (4 vrata)",
        "cello_6gate": "Cello NOR2/NOT (6 vrat)",
        "redundant": "Redundantna (8 prom.)",
    }
    colors = {"4gate": "#457b9d", "cello_6gate": "#e9c46a", "redundant": "#2a9d8f"}

    x = np.arange(len(cats))
    width = 0.26
    for i, cid in enumerate(circuit_order):
        sub = df_all[df_all["circuit_id"] == cid]
        surv_rates = []
        for cat_key, _ in cats:
            csub = sub[sub["category"] == cat_key]
            surv_rates.append((1.0 - csub["killed"].mean()) * 100.0 if len(csub) else 0.0)
        axes[0].bar(
            x + (i - 1) * width,
            surv_rates,
            width=width,
            label=circuit_labels[cid],
            color=colors[cid],
            edgecolor="#1d3557",
            linewidth=0.7,
        )

    axes[0].set_xticks(x)
    axes[0].set_xticklabels([lbl for _, lbl in cats], fontsize=9)
    axes[0].set_ylabel("Preživetje mutantov / odpornost [%]")
    axes[0].set_ylim(0, 128)
    axes[0].set_title("Odpornost 3 izvedb MAJ3 na različne razrede mutacij")
    axes[0].legend(frameon=False, loc="upper center", ncol=3, fontsize=8.5)
    axes[0].grid(axis="y", alpha=0.25)

    # Desni graf: Šibki vs. močni testi (Mutation Score na MAJ3 4-gate)
    sx = np.arange(len(df_suites))
    w2 = 0.34
    axes[1].bar(
        sx - w2 / 2,
        df_suites["structural_killed_pct"],
        width=w2,
        label="Strukturne mutacije (izpad, povezava, obrat)",
        color="#e63946",
        edgecolor="#1d3557",
        linewidth=0.7,
    )
    axes[1].bar(
        sx + w2 / 2,
        df_suites["parametric_killed_pct"],
        width=w2,
        label="Parametrične + crosstalk mutacije",
        color="#264653",
        edgecolor="#1d3557",
        linewidth=0.7,
    )
    axes[1].set_xticks(sx)
    axes[1].set_xticklabels(
        ["Šibki\n(25 %)", "Srednji\n(50 %)", "Polni statični\n(100 %)", "Močni\n(100 % + din.)"],
        fontsize=9,
    )
    axes[1].set_ylabel("Zaznane mutacije (Mutation Score) [%]")
    axes[1].set_ylim(0, 125)
    axes[1].set_title("Kakovost testov vs. robustnost (MAJ3 Kompaktna)")
    axes[1].legend(frameon=False, loc="upper left", fontsize=8.5)
    axes[1].grid(axis="y", alpha=0.25)

    plt.tight_layout()
    plt.savefig(out_path, dpi=160)
    plt.close(fig)


def plot_robustness_graphs(df_all: pd.DataFrame, out_path: Path) -> None:
    """Izriše regulacijske grafe vseh 3 MAJ3 vezij, pobarvane glede na odpornost posameznega gena."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2))
    cmap = plt.cm.RdYlGn  # rdeča = krhko (0 % preživetja), zelena = odporno (100 % preživetja)

    layouts = {
        "4gate": {
            "A": (0, 2), "B": (0, 1), "C": (0, 0),
            "G1": (1.5, 2), "G2": (1.5, 1), "G3": (1.5, 0),
            "OUT": (3.0, 1),
        },
        "cello_6gate": {
            "A": (0, 2), "B": (0, 1), "C": (0, 0),
            "G1": (1.2, 2), "G2": (1.2, 1), "G3": (1.2, 0),
            "G4": (2.4, 1.5), "G5": (3.5, 1.5),
            "OUT": (4.6, 0.75),
        },
        "redundant": {
            "A": (0, 2.5), "B": (0, 1.5), "C": (0, 0.5),
            "G1a": (1.5, 3.0), "G1b": (1.5, 2.4),
            "G2a": (1.5, 1.8), "G2b": (1.5, 1.2),
            "G3a": (1.5, 0.6), "G3b": (1.5, 0.0),
            "OUT": (3.2, 1.5),
        },
    }

    for ax, cid in zip(axes, ["4gate", "cello_6gate", "redundant"]):
        spec = CIRCUITS[cid]
        promoters = parse_promoters(spec.load_source())
        sub = df_all[df_all["circuit_id"] == cid]

        G = nx.DiGraph()
        for inp in ("A", "B", "C"):
            G.add_node(inp)
        for p in promoters:
            sp = p["species"]
            G.add_node(sp)
            for src_node in p["inputs"]:
                G.add_edge(src_node, sp)

        # Izračunaj stopnjo preživetja (odpornost) na gen/zvrst
        node_colors = []
        node_labels = {}
        for node in G.nodes():
            if node in ("A", "B", "C"):
                node_colors.append("#d9e6f2")
                node_labels[node] = node
            else:
                # Združi promotorje iste zvrsti (npr. OUTa + OUTb -> OUT)
                nsub = sub[sub["target"].str.startswith(node)]
                surv = (1.0 - nsub["killed"].mean()) if len(nsub) else 0.5
                node_colors.append(cmap(surv))
                node_labels[node] = f"{node}\n{surv*100:.0f}%"

        pos = layouts[cid]
        nx.draw_networkx_edges(
            G, pos, ax=ax, edge_color="#555555", arrows=True, arrowsize=14, node_size=1450, width=1.4
        )
        nx.draw_networkx_nodes(
            G, pos, ax=ax, node_color=node_colors, node_size=1450, edgecolors="#1d3557", linewidths=1.4
        )
        nx.draw_networkx_labels(G, pos, labels=node_labels, ax=ax, font_size=8.5, font_weight="bold")
        ax.set_title(f"{spec.name}\n(delež preživelih mutacij po genu)", fontsize=10.5)
        ax.axis("off")

    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(vmin=0, vmax=100))
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=axes, fraction=0.02, pad=0.02)
    cbar.set_label("Odpornost gena (% preživelih mutacij)")

    plt.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    all_evals: list[MutantEval] = []
    print("=" * 98)
    print(
        f"{'Vezje':<28} {'Mutanti':<9} {'Ubiti (MS)':<13} {'Preživeli':<11} "
        f"{'KO preživ.':<12} {'Crosstalk prež.':<16} {'Samo din. ubiti'}"
    )
    print("=" * 98)

    for cid, spec in CIRCUITS.items():
        evals = run_mutation_testing(spec, run_dynamic=True)
        all_evals.extend(evals)
        df = pd.DataFrame([e.__dict__ for e in evals])
        n_tot = len(df)
        n_kill = int(df["killed"].sum())
        n_surv = n_tot - n_kill
        ko_df = df[df["category"] == "promoter_knockout"]
        ko_surv = int((~ko_df["killed"]).sum())
        ct_df = df[df["category"] == "crosstalk"]
        ct_surv_pct = (1.0 - ct_df["killed"].mean()) * 100.0 if len(ct_df) else 0.0
        dyn_only = int(df["killed_by_dynamic_only"].sum())

        print(
            f"{spec.name:<28} {n_tot:<9} {n_kill} ({n_kill/n_tot*100:4.1f}%)   "
            f"{n_surv} ({n_surv/n_tot*100:4.1f}%)  "
            f"{ko_surv}/{len(ko_df):<9} "
            f"{ct_surv_pct:5.1f}%{'':<10} "
            f"{dyn_only}"
        )

    df_all = pd.DataFrame([e.__dict__ for e in all_evals])
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = RESULTS_DIR / "mutation_results.csv"
    df_all.to_csv(csv_path, index=False)

    print("\n--- Primerjava kakovosti testnih zbirk (MAJ3 Kompaktna) ---")
    df_suites = run_weak_vs_strong_comparison(CIRCUITS["4gate"])
    print(df_suites.to_string(index=False))

    fig1 = RESULTS_DIR / "mutation_comparison.png"
    fig2 = RESULTS_DIR / "robustness_graphs.png"
    plot_mutation_summary(df_all, df_suites, fig1)
    plot_robustness_graphs(df_all, fig2)
    print(f"\nShranjeno:\n - {csv_path}\n - {fig1}\n - {fig2}")


if __name__ == "__main__":
    main()
