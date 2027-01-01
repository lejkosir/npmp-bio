"""Command-line interface for model-agnostic GRN verification, mutation testing, and degradation."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

import pandas as pd

from src.degradation import (
    DegradationResult,
    build_state_landscape,
    get_generation_breakdown,
    plot_degradation_comparison,
    plot_single_degradation,
    simulate_degradation,
)
from src.mutator import (
    MutantEval,
    plot_mutation_comparison,
    plot_robustness_graphs,
    plot_single_model_report,
    run_coverage_comparison,
    run_mutation_testing,
)
from src.sbml_model import SBMLAnalysis, inspect_sbml, load_as_sbml
from src.spec import ModelSpec, discover_specs
from src.tester import (
    EvaluationReport,
    evaluate_model,
    plot_combinational_comparison,
    plot_oscillator_trace,
)


def cmd_inspect(args: argparse.Namespace) -> int:
    specs = discover_specs(args.specs, recursive=args.recursive)
    for spec in specs:
        sbml_str = load_as_sbml(spec.model_path)
        ana = inspect_sbml(sbml_str, input_ranges=spec.inputs)
        print("=" * 90)
        print(f"Model: {spec.name} ({spec.id}) | Type: {spec.type} | File: {spec.model_path.name}")
        print(f"  Floating species ({len(ana.floating_species)}): {ana.floating_species}")
        print(f"  Inputs ({len(ana.input_ids)}): {ana.input_ids}")
        print(f"  Tunable constant parameters ({len(ana.tunable_parameters)}): {sorted(ana.tunable_parameters.keys())}")
        print(f"  Production reactions ({len(ana.production_reactions)}): {[r.id for r in ana.production_reactions]}")
        edge_strs = [
            f"{e.source} {'-->' if e.sign == 'activation' else '--|' if e.sign == 'repression' else '->'} {e.target_species} ({e.reaction_id})"
            for e in ana.edges
        ]
        print(f"  Regulatory edges ({len(edge_strs)}):")
        for es in edge_strs:
            print(f"    {es}")
    return 0


def cmd_test(args: argparse.Namespace) -> int:
    specs = discover_specs(args.specs, recursive=args.recursive)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    run_dyn = not args.no_dynamic

    comb_specs: list[ModelSpec] = []
    comb_reps: list[EvaluationReport] = []
    all_passed = True

    print("=" * 104)
    print(f"{'Model':<34} {'Type':<14} {'Status':<8} {'Metrics':<32} {'Burden'}")
    print("=" * 104)

    for spec in specs:
        rep = evaluate_model(spec, run_dynamic=run_dyn)
        all_passed = all_passed and rep.passed
        status = "PASS" if rep.passed else "FAIL"

        if spec.type == "combinational":
            comb_specs.append(spec)
            comb_reps.append(rep)
            metrics = (
                f"stat={rep.static_pass_count}/{len(rep.static_rows)} "
                f"dyn={rep.dynamic_pass_count}/{len(rep.dynamic_steps)} "
                f"gl={rep.glitch_count} ON/OFF={rep.on_off_ratio:.1f}x"
            )
        else:
            p_str = f"{rep.mean_period:.1f}" if rep.mean_period is not None else "N/A"
            metrics = f"peaks={rep.peak_count} amp={rep.amplitude:.1f} T={p_str}"
            plot_oscillator_trace(spec, rep, out_dir / f"baseline_{spec.id}.png")

        print(f"{spec.name:<34} {spec.type:<14} {status:<8} {metrics:<32} {rep.mean_burden:.2f}")

    if comb_specs:
        fig_name = f"baseline_{comb_specs[0].id}.png" if len(comb_specs) == 1 else "baseline_comparison.png"
        plot_combinational_comparison(comb_specs, comb_reps, out_dir / fig_name)

    print(f"\nSaved baseline plots to: {out_dir.resolve()}")
    return 0 if all_passed else 1


def cmd_mutate(args: argparse.Namespace) -> int:
    specs = discover_specs(args.specs, recursive=args.recursive)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    run_dyn = not args.no_dynamic

    all_evals: list[MutantEval] = []
    analyses: dict[str, SBMLAnalysis] = {}
    baselines: dict[str, EvaluationReport] = {}

    print("=" * 102)
    print(
        f"{'Model':<34} {'Mutants':<9} {'Killed (MS)':<14} {'Survived':<13} "
        f"{'KO surv.':<10} {'Crosstalk':<11} {'Dyn-only'}"
    )
    print("=" * 102)

    for spec in specs:
        evals, ana, base = run_mutation_testing(
            spec,
            run_dynamic=run_dyn,
            max_crosstalk_per_rxn=args.max_crosstalk,
        )
        analyses[spec.id] = ana
        baselines[spec.id] = base
        all_evals.extend(evals)

        df = pd.DataFrame([e.__dict__ for e in evals])
        df.to_csv(out_dir / f"mutations_{spec.id}.csv", index=False)

        n_tot = len(df)
        n_kill = int(df["killed"].sum())
        n_surv = n_tot - n_kill
        ko = df[df["category"] == "reaction_knockout"]
        ct = df[df["category"] == "crosstalk"]
        ct_pct = (1.0 - ct["killed"].mean()) * 100.0 if len(ct) else 0.0

        print(
            f"{spec.name:<34} {n_tot:<9} {n_kill} ({n_kill / n_tot * 100:4.1f}%)    "
            f"{n_surv} ({n_surv / n_tot * 100:4.1f}%)   "
            f"{int((~ko['killed']).sum())}/{len(ko):<7} "
            f"{ct_pct:5.1f}%{'':<5} "
            f"{int(df['killed_by_dynamic_only'].sum())}"
        )

    df_all = pd.DataFrame([e.__dict__ for e in all_evals])
    if len(specs) > 1:
        df_all.to_csv(out_dir / "mutations_all.csv", index=False)

    df_suites: pd.DataFrame | None = None
    suite_target_name = ""
    if args.compare_suites:
        comb_specs = [s for s in specs if s.type == "combinational"]
        if comb_specs:
            target = comb_specs[0]
            suite_target_name = target.name
            df_suites = run_coverage_comparison(target, max_crosstalk_per_rxn=args.max_crosstalk)
            print(f"\n--- Test suite strength comparison ({target.name}) ---")
            print(df_suites.to_string(index=False))

    if len(specs) == 1:
        s0 = specs[0]
        plot_single_model_report(
            s0, analyses[s0.id], baselines[s0.id], df_all, out_dir / f"mutation_report_{s0.id}.png"
        )
    else:
        plot_mutation_comparison(
            specs,
            df_all,
            out_dir / "mutation_comparison.png",
            df_suites=df_suites,
            suite_spec_name=suite_target_name,
        )
        plot_robustness_graphs(specs, analyses, df_all, out_dir / "robustness_graphs.png")

    print(f"\nSaved mutation outputs to: {out_dir.resolve()}")
    return 0


def cmd_degrade(args: argparse.Namespace) -> int:
    specs = discover_specs(args.specs, recursive=args.recursive)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    z_sweep = sorted(set(args.z_sweep + [args.z_m]))
    results_primary: list[DegradationResult] = []
    sweep_rows = []

    print("=" * 102)
    print(
        f"{'Model':<34} {'States':<8} {'Functional':<12} {'Healthy gr.':<13} "
        f"{'T90':<11} {'T½ (z_M=' + f'{args.z_m:.0e}' + ')'}"
    )
    print("=" * 102)

    for spec in specs:
        ls = build_state_landscape(
            spec,
            c_burden=args.burden_coeff,
            max_exhaustive_dims=args.max_dims,
        )
        pd.DataFrame([s.__dict__ for s in ls.states]).to_csv(
            out_dir / f"degradation_states_{spec.id}.csv", index=False
        )

        primary_res: DegradationResult | None = None
        for zm in z_sweep:
            r = simulate_degradation(
                ls,
                z_m=zm,
                max_generations=args.generations,
                population_size=args.population,
            )
            if zm == args.z_m:
                primary_res = r
            sweep_rows.append(
                {
                    "spec_id": spec.id,
                    "spec_name": spec.name,
                    "z_m": zm,
                    "t_90": r.t_90,
                    "t_half": r.t_half,
                    "func_at_end_pct": float(r.functional_fraction[-1] * 100.0),
                }
            )

        assert primary_res is not None
        results_primary.append(primary_res)

        n_func = sum(st.functional for st in ls.states)
        healthy_idx = ls.bitmask_to_idx["1" * len(ls.production_rxn_ids)]
        healthy_g = ls.states[healthy_idx].relative_growth
        t90_s = f"{primary_res.t_90:.1f} g" if primary_res.t_90 is not None else f">{args.generations} g"
        th_s = f"{primary_res.t_half:.1f} g" if primary_res.t_half is not None else f">{args.generations} g"
        print(f"{spec.name:<34} {len(ls.states):<8} {n_func:<12} {healthy_g:<13.3f} {t90_s:<11} {th_s}")

    sweep_df = pd.DataFrame(sweep_rows)
    sweep_df.to_csv(out_dir / "degradation_sweep.csv", index=False)

    if len(results_primary) == 1:
        r0 = results_primary[0]
        plot_single_degradation(r0, out_dir / f"degradation_{r0.spec_id}.png")
    else:
        plot_degradation_comparison(results_primary, sweep_df, out_dir / "degradation_comparison.png")

    for r in results_primary:
        gen = args.breakdown_gen if args.breakdown_gen is not None else (
            int(round(r.t_half)) if r.t_half is not None else args.generations // 2
        )
        bk = get_generation_breakdown(r, gen, min_cells=max(1.0, args.population * 1e-3))
        print(f"\n--- Population breakdown (N={args.population:,}) for {r.spec_name} at G={gen} ---")
        print(bk.head(8).to_string(index=False))

    print(f"\nSaved degradation outputs to: {out_dir.resolve()}")
    return 0


def cmd_run_all(args: argparse.Namespace) -> int:
    rc = cmd_test(args)
    if rc != 0:
        return rc
    cmd_mutate(args)
    cmd_degrade(args)
    return 0


def _add_common_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "specs",
        nargs="+",
        help="One or more YAML specification files or directories containing YAML specs.",
    )
    parser.add_argument(
        "-r", "--recursive",
        action="store_true",
        help="Search directories recursively for YAML specifications.",
    )
    parser.add_argument(
        "-o", "--out-dir",
        default="results",
        help="Output directory for CSV files and plots (default: results).",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="main.py",
        description="Model-agnostic verification, mutation testing, and evolutionary degradation tool for GRN models.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # inspect
    p_insp = sub.add_parser("inspect", help="Inspect SBML/Antimony structure and inferred regulatory graph.")
    _add_common_args(p_insp)
    p_insp.set_defaults(func=cmd_inspect)

    # test
    p_test = sub.add_parser("test", help="Run baseline verification and coverage metrics.")
    _add_common_args(p_test)
    p_test.add_argument("--no-dynamic", action="store_true", help="Skip dynamic transition tests.")
    p_test.set_defaults(func=cmd_test)

    # mutate
    p_mut = sub.add_parser("mutate", help="Run libSBML AST mutation testing and plot robustness graphs.")
    _add_common_args(p_mut)
    p_mut.add_argument("--no-dynamic", action="store_true", help="Skip dynamic transition tests during mutation eval.")
    p_mut.add_argument(
        "--max-crosstalk", type=int, default=None,
        help="Optional cap on foreign crosstalk regulators per production reaction (default: exhaustive).",
    )
    p_mut.add_argument(
        "--compare-suites", action="store_true",
        help="Also run weak vs. strong test suite comparison on the first combinational model.",
    )
    p_mut.set_defaults(func=cmd_mutate)

    # degrade
    p_deg = sub.add_parser("degrade", help="Simulate evolutionary degradation across generations.")
    _add_common_args(p_deg)
    p_deg.add_argument("--generations", type=int, default=500, help="Number of generations to simulate (default: 500).")
    p_deg.add_argument("--z-m", type=float, default=1e-5, help="Primary mutation probability per reaction per generation.")
    p_deg.add_argument(
        "--z-sweep", type=float, nargs="+", default=[1e-7, 1e-6, 1e-5, 1e-4, 1e-3],
        help="Mutation probabilities for half-life sweep.",
    )
    p_deg.add_argument("--population", type=int, default=100_000, help="Turbidostat population size N (default: 100000).")
    p_deg.add_argument(
        "--burden-coeff", type=float, default=None,
        help="Shared burden coefficient c_burden (default: auto-calibrated to 15% healthy penalty per model).",
    )
    p_deg.add_argument(
        "--max-dims", type=int, default=8,
        help="Max production reactions for exhaustive 2^d state enumeration (default: 8).",
    )
    p_deg.add_argument(
        "--breakdown-gen", type=int, default=None,
        help="Generation at which to print detailed fault breakdown (default: around T_1/2).",
    )
    p_deg.set_defaults(func=cmd_degrade)

    # run-all
    p_all = sub.add_parser("run-all", help="Run test, mutate, and degrade pipelines sequentially.")
    _add_common_args(p_all)
    p_all.add_argument("--no-dynamic", action="store_true", help="Skip dynamic transition tests.")
    p_all.add_argument("--max-crosstalk", type=int, default=None, help="Optional cap on crosstalk pairs per reaction.")
    p_all.add_argument("--compare-suites", action="store_true", help="Include weak vs. strong test suite comparison.")
    p_all.add_argument("--generations", type=int, default=500, help="Number of generations (default: 500).")
    p_all.add_argument("--z-m", type=float, default=1e-5, help="Primary mutation probability (default: 1e-5).")
    p_all.add_argument(
        "--z-sweep", type=float, nargs="+", default=[1e-7, 1e-6, 1e-5, 1e-4, 1e-3],
        help="Mutation probabilities for sweep.",
    )
    p_all.add_argument("--population", type=int, default=100_000, help="Population size N (default: 100000).")
    p_all.add_argument("--burden-coeff", type=float, default=None, help="Optional shared burden coefficient.")
    p_all.add_argument("--max-dims", type=int, default=8, help="Max dims for exhaustive 2^d enumeration.")
    p_all.add_argument("--breakdown-gen", type=int, default=None, help="Generation for breakdown printout.")
    p_all.set_defaults(func=cmd_run_all)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
