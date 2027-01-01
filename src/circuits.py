"""Register vseh primerjalnih izvedb 3-vhodnih majoritetnih vrat (MAJ3)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT_DIR / "models"


@dataclass(frozen=True)
class CircuitSpec:
    id: str
    name: str
    model_path: Path
    num_gates: int
    num_promoters: int
    depth: int
    description: str
    # Pragovi K [RPU] za posamezne notranje zvrsti (za mero pokritosti delovnega območja)
    internal_thresholds: dict[str, float]
    # Preslikava zvrst -> ime vrat v Eco1C1G1T1.UCF.json (za realno toksičnost/rast)
    ucf_gate_map: dict[str, str]
    # Priporočen odločitveni prag za binarizacijo izhoda OUT [RPU]
    output_threshold: float = 0.7

    def load_source(self) -> str:
        return self.model_path.read_text(encoding="utf-8")


CIRCUITS: dict[str, CircuitSpec] = {
    "4gate": CircuitSpec(
        id="4gate",
        name="MAJ3 Kompaktna (4 vrata)",
        model_path=MODELS_DIR / "maj3_4gate.ant",
        num_gates=4,
        num_promoters=4,
        depth=2,
        description="3x NOR2 + 1x NOR3 z realnimi Cello vrati (najmanj genov, 2 plasti).",
        internal_thresholds={"G1": 0.21, "G2": 0.21, "G3": 0.21},
        ucf_gate_map={
            "G1": "P2_PhlF",
            "G2": "S4_SrpR",
            "G3": "B3_BM3R1",
            "OUT": "Q2_QacR",
        },
        output_threshold=0.7,
    ),
    "cello_6gate": CircuitSpec(
        id="cello_6gate",
        name="MAJ3 Cello NOR2/NOT (6 vrat)",
        model_path=MODELS_DIR / "maj3_cello_6gate.ant",
        num_gates=6,
        num_promoters=6,
        depth=4,
        description="Stroga 2-vhodna Cello kaskada (6 ortogonalnih represorjev, 4 plasti).",
        internal_thresholds={
            "G1": 0.26,
            "G2": 0.26,
            "G3": 0.41,
            "G4": 0.19,
            "G5": 0.41,
        },
        ucf_gate_map={
            "G1": "P2_PhlF",
            "G2": "S4_SrpR",
            "G3": "Q2_QacR",
            "G4": "B3_BM3R1",
            "G5": "H1_HlyIIR",
            "OUT": "E1_BetI",
        },
        output_threshold=0.7,
    ),
    "redundant": CircuitSpec(
        id="redundant",
        name="MAJ3 Redundantna (8 promotorjev)",
        model_path=MODELS_DIR / "maj3_redundant.ant",
        num_gates=7,
        num_promoters=8,
        depth=2,
        description="Podvojena 1. plast (6 vrat) + podvojen izhodni promotor (odporna na 1 izpad).",
        internal_thresholds={
            "G1a": 0.41,
            "G1b": 0.41,
            "G2a": 0.41,
            "G2b": 0.41,
            "G3a": 0.41,
            "G3b": 0.41,
        },
        ucf_gate_map={
            "G1a": "P2_PhlF",
            "G1b": "Q2_QacR",
            "G2a": "S4_SrpR",
            "G2b": "A1_AmtR",
            "G3a": "B3_BM3R1",
            "G3b": "H1_HlyIIR",
            "OUT": "E1_BetI",
        },
        output_threshold=0.7,
    ),
}
