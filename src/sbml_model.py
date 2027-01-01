"""Model-agnostic SBML/Antimony structural analysis and AST-level mutation operators via libSBML."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import libsbml
import tellurium as te

ReactionRole = Literal["production", "degradation", "conversion"]
RegSign = Literal["activation", "repression", "unknown"]


@dataclass
class RegulatorEdge:
    source: str
    target_species: str
    reaction_id: str
    sign: RegSign


@dataclass
class ReactionInfo:
    id: str
    role: ReactionRole
    reactants: list[str]
    products: list[str]
    net_produced: list[str]
    regulators: list[RegulatorEdge] = field(default_factory=list)
    formula: str = ""


@dataclass
class SBMLAnalysis:
    model_id: str
    model_name: str
    sbml_str: str
    floating_species: list[str]
    input_ids: list[str]
    internal_species: list[str]
    tunable_parameters: dict[str, float]
    reactions: list[ReactionInfo]
    edges: list[RegulatorEdge]

    @property
    def production_reactions(self) -> list[ReactionInfo]:
        return [r for r in self.reactions if r.role == "production"]


def load_as_sbml(path_or_source: Path | str) -> str:
    """Convert any Antimony (.ant) or SBML (.xml) file or inline string into SBML XML."""
    is_path = isinstance(path_or_source, Path) or (
        isinstance(path_or_source, str) and "\n" not in path_or_source and Path(path_or_source).exists()
    )
    if is_path:
        p = Path(path_or_source)
        text = p.read_text(encoding="utf-8")
        if p.suffix.lower() == ".xml" or text.lstrip().startswith("<"):
            return text
        return te.loada(text).getSBML()

    text = str(path_or_source)
    if text.lstrip().startswith("<"):
        return text
    return te.loada(text).getSBML()


def _parse_doc(sbml_str: str) -> tuple[libsbml.SBMLDocument, libsbml.Model]:
    doc = libsbml.readSBMLFromString(sbml_str)
    model = doc.getModel()
    if model is None:
        raise ValueError("Invalid SBML document: missing <model> element.")
    return doc, model


def _collect_ast_names(node: libsbml.ASTNode | None) -> set[str]:
    names: set[str] = set()
    if node is None:
        return names
    if node.isName():
        names.add(node.getName())
    for i in range(node.getNumChildren()):
        names.update(_collect_ast_names(node.getChild(i)))
    return names


def _probe_regulator_sign(
    rr: te.roadrunner.RoadRunner,
    rxn_idx: int,
    reg_id: str,
    probe_low: float,
    probe_high: float,
    all_floating: list[str],
) -> RegSign:
    """Infer regulatory sign (activation vs. repression) via finite-difference reaction-rate probing."""
    rr.resetToOrigin()
    for sid in all_floating:
        try:
            if float(rr[sid]) <= 0.0:
                rr[sid] = 0.5
        except Exception:
            pass

    try:
        rr[reg_id] = probe_low
        rate_lo = float(rr.getReactionRates()[rxn_idx])
        rr[reg_id] = probe_high
        rate_hi = float(rr.getReactionRates()[rxn_idx])
    except Exception:
        return "unknown"

    diff = rate_hi - rate_lo
    tol = 1e-9 * max(abs(rate_lo), abs(rate_hi), 1.0)
    if diff > tol:
        return "activation"
    if diff < -tol:
        return "repression"
    return "unknown"


def inspect_sbml(
    sbml_str: str,
    input_ranges: dict[str, tuple[float, float]] | None = None,
) -> SBMLAnalysis:
    """Extract species, constant parameters, reaction roles, and regulatory edges from SBML."""
    _, model = _parse_doc(sbml_str)
    input_ranges = input_ranges or {}
    input_set = set(input_ranges.keys())

    floating_species = [
        s.getId() for s in model.getListOfSpecies() if not s.getBoundaryCondition()
    ]
    all_species_ids = {s.getId() for s in model.getListOfSpecies()}
    internal_species = [s for s in floating_species if s not in input_set]

    # Collect constant non-zero parameters that are not driven by assignment/rate rules or inputs
    rule_targets = {
        rule.getVariable() for rule in model.getListOfRules() if rule.isAssignment() or rule.isRate()
    }
    tunable_params: dict[str, float] = {}
    for p in model.getListOfParameters():
        pid = p.getId()
        if pid in input_set or pid in rule_targets:
            continue
        if p.getConstant() and p.isSetValue() and p.getValue() != 0.0:
            tunable_params[pid] = float(p.getValue())

    rr = te.loadSBMLModel(sbml_str)
    rxn_index_map = {rid: idx for idx, rid in enumerate(rr.getReactionIds())}
    regulator_symbols = all_species_ids | input_set

    reactions: list[ReactionInfo] = []
    edges: list[RegulatorEdge] = []

    for rxn in model.getListOfReactions():
        rid = rxn.getId()
        reactants = [r.getSpecies() for r in rxn.getListOfReactants()]
        products = [p.getSpecies() for p in rxn.getListOfProducts()]

        # Classify reaction role purely from net stoichiometry
        stoich: dict[str, float] = {}
        for r in rxn.getListOfReactants():
            stoich[r.getSpecies()] = stoich.get(r.getSpecies(), 0.0) - (r.getStoichiometry() or 1.0)
        for p in rxn.getListOfProducts():
            stoich[p.getSpecies()] = stoich.get(p.getSpecies(), 0.0) + (p.getStoichiometry() or 1.0)

        net_pos = [s for s, v in stoich.items() if v > 0]
        net_neg = [s for s, v in stoich.items() if v < 0]

        if net_pos and not net_neg:
            role: ReactionRole = "production"
        elif net_neg and not net_pos:
            role = "degradation"
        else:
            role = "conversion"

        kl = rxn.getKineticLaw()
        math = kl.getMath() if kl is not None else None
        formula = libsbml.formulaToL3String(math) if math is not None else ""
        used_names = _collect_ast_names(math)

        rxn_edges: list[RegulatorEdge] = []
        if role == "production":
            for target_sp in net_pos:
                regs = sorted((used_names & regulator_symbols) - {target_sp})
                for reg_id in regs:
                    lo, hi = input_ranges.get(reg_id, (0.01, 50.0))
                    sign = _probe_regulator_sign(
                        rr, rxn_index_map[rid], reg_id, lo, hi, floating_species
                    )
                    edge = RegulatorEdge(
                        source=reg_id,
                        target_species=target_sp,
                        reaction_id=rid,
                        sign=sign,
                    )
                    rxn_edges.append(edge)
                    edges.append(edge)

        reactions.append(
            ReactionInfo(
                id=rid,
                role=role,
                reactants=reactants,
                products=products,
                net_produced=net_pos,
                regulators=rxn_edges,
                formula=formula,
            )
        )

    return SBMLAnalysis(
        model_id=model.getId() or "model",
        model_name=model.getName() or model.getId() or "model",
        sbml_str=sbml_str,
        floating_species=floating_species,
        input_ids=list(input_ranges.keys()),
        internal_species=internal_species,
        tunable_parameters=tunable_params,
        reactions=reactions,
        edges=edges,
    )


def _replace_ast_symbol(
    node: libsbml.ASTNode, target_name: str, replacement: libsbml.ASTNode
) -> libsbml.ASTNode:
    """Recursively substitute all AST_NAME occurrences matching target_name."""
    if node.isName() and node.getName() == target_name:
        return replacement.deepCopy()
    copy = node.deepCopy()
    for i in range(copy.getNumChildren()):
        new_child = _replace_ast_symbol(copy.getChild(i), target_name, replacement)
        copy.replaceChild(i, new_child)
    return copy


def mutate_reaction_knockout(sbml_str: str, rxn_id: str) -> str:
    """Disable a reaction completely by setting its kinetic rate law to 0."""
    doc, model = _parse_doc(sbml_str)
    rxn = model.getReaction(rxn_id)
    rxn.getKineticLaw().setMath(libsbml.parseL3Formula("0.0"))
    return libsbml.writeSBMLToString(doc)


def mutate_reaction_scale(sbml_str: str, rxn_id: str, factor: float) -> str:
    """Scale a reaction kinetic rate law by a constant factor."""
    doc, model = _parse_doc(sbml_str)
    rxn = model.getReaction(rxn_id)
    orig_formula = libsbml.formulaToL3String(rxn.getKineticLaw().getMath())
    rxn.getKineticLaw().setMath(libsbml.parseL3Formula(f"({factor:.8g}) * ({orig_formula})"))
    return libsbml.writeSBMLToString(doc)


def mutate_delete_regulator(sbml_str: str, rxn_id: str, reg_id: str) -> str:
    """Remove a regulator from a reaction kinetic law by substituting it with 0."""
    doc, model = _parse_doc(sbml_str)
    rxn = model.getReaction(rxn_id)
    zero = libsbml.parseL3Formula("0.0")
    new_math = _replace_ast_symbol(rxn.getKineticLaw().getMath(), reg_id, zero)
    rxn.getKineticLaw().setMath(new_math)
    return libsbml.writeSBMLToString(doc)


def mutate_flip_regulator(sbml_str: str, rxn_id: str, reg_id: str, ref_val: float) -> str:
    """Invert a regulator signal monotonically using strictly positive mapping ref^2 / (X + 1e-4*ref)."""
    doc, model = _parse_doc(sbml_str)
    rxn = model.getReaction(rxn_id)
    ref = max(float(ref_val), 1e-3)
    inv_expr = libsbml.parseL3Formula(f"({ref**2:.8g}) / ({reg_id} + {1e-4 * ref:.8g})")
    new_math = _replace_ast_symbol(rxn.getKineticLaw().getMath(), reg_id, inv_expr)
    rxn.getKineticLaw().setMath(new_math)
    return libsbml.writeSBMLToString(doc)


def mutate_add_crosstalk(
    sbml_str: str,
    rxn_id: str,
    foreign_id: str,
    weight: float,
    k_ref: float,
) -> str:
    """Inject nonspecific repressive crosstalk from foreign_id into a reaction rate law."""
    doc, model = _parse_doc(sbml_str)
    rxn = model.getReaction(rxn_id)
    orig_formula = libsbml.formulaToL3String(rxn.getKineticLaw().getMath())
    k = max(float(k_ref), 1e-3)
    new_formula = f"({orig_formula}) / (1.0 + (({weight:.6g} * {foreign_id}) / {k:.6g})^2)"
    rxn.getKineticLaw().setMath(libsbml.parseL3Formula(new_formula))
    return libsbml.writeSBMLToString(doc)


def mutate_scale_parameter(sbml_str: str, param_id: str, factor: float) -> str:
    """Scale a global SBML parameter by a constant factor."""
    doc, model = _parse_doc(sbml_str)
    param = model.getParameter(param_id)
    if param is None:
        raise ValueError(f"SBML parameter '{param_id}' does not exist.")
    param.setValue(float(param.getValue()) * float(factor))
    return libsbml.writeSBMLToString(doc)
