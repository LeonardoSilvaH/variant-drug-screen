"""The primary input: PDB structures and SDF ligands, read once.

Every tool downstream wants the same two things in a different shape:

* **CoBDock** wants a target PDB and a ligand SDF, plus a mapping saying
  which ligands go against which targets.
* **Boltz-2** wants an amino-acid *sequence* and a *SMILES* string -- so the
  PDB and the SDF again, read rather than passed.
* **MIVIDIA** wants CoBDock's output *and* the original PDBs, because it
  superimposes each mutant on its wild type before matching pockets.

So the project directory is the single source, and this module is the only
place that walks it. Nothing downstream re-reads the filesystem.

Layout, one directory per gene::

    <project>/<GENE>/<DRUG>.sdf            ligands, shared by every variant
    <project>/<GENE>/wild-type/*.pdb       the reference structure
    <project>/<GENE>/<VARIANT>/*.pdb       one modelled mutant per directory

**A gene needs its wild type.** Both halves of this pipeline report a delta
against it: MIVIDIA matches mutant pockets to wild-type pockets, and Boltz-2's
deltas.csv subtracts the wild-type affinity. A lone mutant PDB is a structure
to dock, not a result -- there is nothing to take a difference from -- so a
gene without one is rejected rather than half-processed.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

WT_DIRNAME = "wild-type"

AA3TO1 = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
    "MSE": "M", "SEC": "U", "PYL": "O",
}

SUBSTITUTION = re.compile(r"^[A-Z]\d+[A-Z]$")


class ProjectError(ValueError):
    """The input directory cannot be screened as given."""


@dataclass(frozen=True)
class Variant:
    gene: str
    name: str          # directory name, e.g. "pG12D" or "wild-type"
    pdb: Path
    is_wild_type: bool

    @property
    def core(self) -> str:
        """``G12D`` -- the substitution without AlphaFold's ``p`` prefix."""
        if self.is_wild_type:
            return "WILD-TYPE"
        name = self.name
        if len(name) > 1 and name[0] == "p" and name[1].isupper():
            name = name[1:]
        return name

    @property
    def key(self) -> str:
        """``KRAS-G12D`` -- the canonical key the consensus layer joins on."""
        return f"{self.gene}-{self.core}"


@dataclass(frozen=True)
class Ligand:
    gene: str
    name: str
    sdf: Path


@dataclass
class Gene:
    name: str
    wild_type: Variant
    mutants: list[Variant] = field(default_factory=list)
    ligands: list[Ligand] = field(default_factory=list)

    @property
    def variants(self) -> list[Variant]:
        return [self.wild_type, *self.mutants]

    @property
    def jobs(self) -> int:
        return len(self.variants) * len(self.ligands)


def extract_sequence(pdb: Path) -> tuple[str, str]:
    """Return ``(sequence, chain_id)`` for the first protein chain.

    Reads CA atoms only, keyed by (residue number, insertion code) so that
    altlocs and duplicated atoms cannot inflate the sequence. Predicted models
    carry no SEQRES records, which is why the sequence is recovered from
    coordinates rather than read from a header.
    """
    residues: dict[tuple[int, str], str] = {}
    chain = ""
    for line in pdb.read_text(errors="replace").splitlines():
        if not line.startswith("ATOM"):
            continue
        if line[12:16].strip() != "CA":
            continue
        altloc = line[16]
        if altloc not in (" ", "A"):
            continue
        this_chain = line[21]
        if not chain:
            chain = this_chain
        elif this_chain != chain:
            break
        try:
            number = int(line[22:26])
        except ValueError:
            continue
        key = (number, line[26])
        if key in residues:
            continue
        residues[key] = AA3TO1.get(line[17:20].strip().upper(), "X")
    sequence = "".join(residues[k] for k in sorted(residues))
    return sequence, chain or "A"


def _pick_pdb(directory: Path) -> Path | None:
    pdbs = sorted(directory.glob("*.pdb"))
    if not pdbs:
        return None
    # AlphaFold's top-ranked model when several are present.
    return next((p for p in pdbs if p.stem == "ranked_0"), pdbs[0])


def load_gene(gene_dir: Path) -> Gene:
    """Read one gene directory into a :class:`Gene`."""
    name = gene_dir.name

    wt_dir = gene_dir / WT_DIRNAME
    wt_pdb = _pick_pdb(wt_dir) if wt_dir.is_dir() else None
    if wt_pdb is None:
        raise ProjectError(
            f"{name}: no wild-type structure at {wt_dir}/*.pdb. "
            "Both pipelines report a delta against the wild type, so a gene "
            "without one has nothing to compare its mutants to."
        )

    wild_type = Variant(name, WT_DIRNAME, wt_pdb, True)

    mutants: list[Variant] = []
    for sub in sorted(p for p in gene_dir.iterdir() if p.is_dir()):
        if sub.name == WT_DIRNAME:
            continue
        pdb = _pick_pdb(sub)
        if pdb is None:
            raise ProjectError(f"{name}/{sub.name}: directory has no .pdb")
        mutants.append(Variant(name, sub.name, pdb, False))

    if not mutants:
        raise ProjectError(
            f"{name}: wild type only, no mutant directories. There is no "
            "delta to compute."
        )

    ligands = [Ligand(name, sdf.stem, sdf) for sdf in sorted(gene_dir.glob("*.sdf"))]
    if not ligands:
        raise ProjectError(f"{name}: no .sdf ligands at the top of {gene_dir}")

    return Gene(name, wild_type, mutants, ligands)


def load_project(root: Path, genes: list[str] | None = None) -> list[Gene]:
    """Read every gene directory under *root*.

    Raises :class:`ProjectError` on the first gene that cannot be screened:
    the stages after this one cost hours, so a bad input should stop here.
    """
    root = Path(root)
    if not root.is_dir():
        raise ProjectError(f"project directory not found: {root}")

    directories = sorted(p for p in root.iterdir() if p.is_dir())
    if genes:
        wanted = set(genes)
        directories = [d for d in directories if d.name in wanted]
        missing = wanted - {d.name for d in directories}
        if missing:
            raise ProjectError(f"no such gene(s) under {root}: {', '.join(sorted(missing))}")

    if not directories:
        raise ProjectError(f"no gene directories under {root}")

    return [load_gene(d) for d in directories]


def describe_difference(wild_type: str, mutant: str) -> str:
    """How a mutant sequence departs from its wild type; '' when it is clean.

    A clean mutant is exactly one substitution. Anything else -- a length
    change, several substitutions -- means the model is not what its directory
    name claims, and it cannot share the wild type's MSA either.
    """
    if len(wild_type) != len(mutant):
        return f"length {len(mutant)} vs wild-type {len(wild_type)}"
    diffs = [
        (i + 1, a, b)
        for i, (a, b) in enumerate(zip(wild_type, mutant))
        if a != b
    ]
    if len(diffs) == 1:
        return ""
    if not diffs:
        return "identical to wild-type"
    shown = ", ".join(f"{a}{i}{b}" for i, a, b in diffs[:5])
    return f"{len(diffs)} substitutions ({shown}{', ...' if len(diffs) > 5 else ''})"
