"""The stage graph: one PDB+SDF project in, one merged table out.

    project/<GENE>/{wild-type,p<VAR>}/*.pdb + <DRUG>.sdf
            |
            |-- 1. CoBDock  (PDB target + SDF ligand -> pockets + PLANTS poses)
            |        |
            |        '-- 2. MIVIDIA  (+ the same PDBs, to align WT vs mutant)
            |                            -> Δ PLANTS per matched pocket
            |
            '-- 3. Boltz-2  (the same PDB read as *sequence*,
                             the same SDF read as *SMILES*)
                             -> Δ predicted affinity
                                 |
                                 '-- 4. consensus -> agreement
                                         |
                                         '-- 5. merge -> one table

The two arms read the same two files and share nothing else, which is what
makes their agreement worth measuring. Each stage shells out to the
repository that owns it; this package reimplements none of them.

Why stages rather than one script
---------------------------------
They cannot share a Python environment: CoBDock pins an old AutoDock/MGLTools
stack and Boltz-2 pins a CUDA-matched torch. They also have wildly different
costs -- the MSA stage is network-bound, prediction is hundreds of GPU-hours,
and the analysis stages are seconds. So each stage declares its environment
and its output, and the runner skips any stage whose output already exists.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from .config import Config


@dataclass(frozen=True)
class Stage:
    name: str
    title: str
    command: list[str]
    produces: Path
    env: str | None = None
    cwd: Path | None = None
    extra_env: dict[str, str] = field(default_factory=dict)
    # Stages that need a GPU or the network are called out so --dry-run can
    # say what a run will actually cost before it starts.
    gpu: bool = False
    network: bool = False
    note: str = ""


def _python(path: Path) -> list[str]:
    return ["python", str(path)]


def build_stages(config: Config) -> list[Stage]:
    """The full ordered graph for *config*."""
    mividia_scripts = config.mividia_dir / "Scripts"
    consensus_scripts = config.repos.consensus / "scripts"
    boltz2_scripts = config.repos.boltz2 / "boltz2"

    # MIVIDIA reads the docking results through this variable and nothing
    # else; its model directory is not configurable, which is why the runner
    # stages a private tree (see Config.mividia_dir).
    mividia_env = {"MIVIDIA_RESULTS": str(config.cobdock_results)}

    summary = config.mividia_analysis / "03_compute_delta_scores" / "docking_summary.csv"
    matched = config.mividia_analysis / "02_matched_pockets" / "02_matched_pockets.csv"
    deltas = config.boltz2_work / "deltas.csv"
    consensus_csv = config.consensus_dir / "consensus.csv"

    return [
        Stage(
            name="cobdock",
            title="Dock every ligand against every variant (CoBDock)",
            command=["python", str(config.cobdock_dir / "run_cobdock_stage.py")],
            produces=config.cobdock_results / "pocket_locations" / "top_3_pockets.json",
            env=config.envs.cobdock,
            cwd=config.repos.cobdock,
            note="the long CPU stage; pocket detection plus PLANTS docking",
        ),
        Stage(
            name="mividia-check",
            title="Vet the CoBDock output before analysing it",
            command=_python(mividia_scripts / "00_check_results.py"),
            produces=config.mividia_dir / ".check.ok",
            env=config.envs.mividia,
            cwd=config.mividia_dir,
            extra_env=mividia_env,
        ),
        Stage(
            name="mividia-align",
            title="Superimpose each mutant on its wild type",
            command=_python(mividia_scripts / "01_align_structures.py"),
            produces=config.mividia_analysis / "01_align_structures" / "alignment_matrices.pkl",
            env=config.envs.mividia,
            cwd=config.mividia_dir,
            extra_env=mividia_env,
        ),
        Stage(
            name="mividia-match",
            title="Match wild-type and mutant pockets by residue overlap",
            command=_python(mividia_scripts / "02_match_pockets.py"),
            produces=matched,
            env=config.envs.mividia,
            cwd=config.mividia_dir,
            extra_env=mividia_env,
        ),
        Stage(
            name="mividia-delta",
            title="Δ PLANTS score, matched pockets only",
            command=_python(mividia_scripts / "03_compute_delta_scores.py"),
            produces=summary,
            env=config.envs.mividia,
            cwd=config.mividia_dir,
            extra_env=mividia_env,
        ),
        Stage(
            name="mividia-heatmaps",
            title="Mutation × drug heatmaps per protein",
            command=_python(mividia_scripts / "04_generate_heatmaps.py"),
            produces=config.mividia_dir / "Results" / "Heatmaps",
            env=config.envs.mividia,
            cwd=config.mividia_dir,
            extra_env=mividia_env,
        ),
        Stage(
            name="mividia-global",
            title="MIVIDIA summary statistics and figures",
            command=_python(mividia_scripts / "05_global_analysis.py"),
            produces=config.mividia_dir / "Results" / "Statistics",
            env=config.envs.mividia,
            cwd=config.mividia_dir,
            extra_env=mividia_env,
        ),
        Stage(
            name="boltz2-qc",
            title="Check each mutant really is one substitution of its wild type",
            command=_python(boltz2_scripts / "qc_structures.py")
            + ["--root", str(config.project)],
            produces=config.boltz2_work / ".qc.ok",
            env=config.envs.boltz2,
            cwd=config.repos.boltz2,
        ),
        Stage(
            name="boltz2-msa",
            title="Fetch one MSA per gene and patch it per mutant",
            command=_python(boltz2_scripts / "prepare_msas.py")
            + ["--root", str(config.project), "--work", str(config.boltz2_work)],
            produces=config.boltz2_work / "msa",
            env=config.envs.boltz2,
            cwd=config.repos.boltz2,
            network=True,
            note="one MMseqs2 search per gene, not per job; resumable",
        ),
        Stage(
            name="boltz2-yaml",
            title="PDB → sequence and SDF → SMILES, written as Boltz-2 YAML",
            command=_python(boltz2_scripts / "make_yamls.py")
            + ["--root", str(config.project), "--work", str(config.boltz2_work)],
            produces=config.boltz2_work / "jobs",
            env=config.envs.boltz2,
            cwd=config.repos.boltz2,
        ),
        Stage(
            name="boltz2-predict",
            title="Co-fold every variant × ligand and predict affinity",
            command=[
                "bash", str(config.repos.boltz2 / "boltz2" / "run_boltz.sh"),
                "-w", str(config.boltz2_work),
                "-o", str(config.boltz2_out),
            ],
            produces=config.boltz2_out,
            env=config.envs.boltz2,
            cwd=config.repos.boltz2,
            gpu=True,
            note="hundreds of GPU-hours for a full project; restartable per gene",
        ),
        Stage(
            name="boltz2-collect",
            title="Gather predictions into results.csv and deltas.csv",
            command=_python(boltz2_scripts / "collect_results.py")
            + ["--work", str(config.boltz2_work), "--out", str(config.boltz2_out)],
            produces=deltas,
            env=config.envs.boltz2,
            cwd=config.repos.boltz2,
        ),
        Stage(
            name="consensus-build",
            title="Join the two arms on (gene, mutation, drug)",
            command=_python(consensus_scripts / "build_consensus.py")
            + [
                "--mividia", str(summary),
                "--boltz2", str(deltas),
                "--matched", str(matched),
                "--out", str(config.consensus_dir),
            ],
            produces=consensus_csv,
            env=config.envs.consensus,
            cwd=config.repos.consensus,
        ),
        Stage(
            name="consensus-analyze",
            title="Correlation, sign concordance, disagreements",
            command=_python(consensus_scripts / "analyze_agreement.py")
            + ["--consensus", str(consensus_csv), "--out", str(config.consensus_dir)],
            produces=config.consensus_dir / "agreement_counts.csv",
            env=config.envs.consensus,
            cwd=config.repos.consensus,
        ),
        Stage(
            name="consensus-figures",
            title="Scatter, paired heatmaps, per-gene correlation",
            command=_python(consensus_scripts / "make_figures.py")
            + ["--consensus", str(consensus_csv),
               "--out", str(config.consensus_dir / "Figures")],
            produces=config.consensus_dir / "Figures",
            env=config.envs.consensus,
            cwd=config.repos.consensus,
        ),
    ]


def stage_names(config: Config) -> list[str]:
    return [s.name for s in build_stages(config)]


def select(
    stages: list[Stage],
    only: list[str] | None = None,
    start: str | None = None,
    end: str | None = None,
) -> list[Stage]:
    """Narrow the graph with ``--only`` / ``--from`` / ``--to``."""
    names = [s.name for s in stages]

    for label, value in (("--only", only), ("--from", [start] if start else None),
                         ("--to", [end] if end else None)):
        for item in value or []:
            if item not in names:
                raise ValueError(
                    f"{label} {item!r} is not a stage. Stages are: {', '.join(names)}"
                )

    if only:
        wanted = set(only)
        return [s for s in stages if s.name in wanted]

    low = names.index(start) if start else 0
    high = names.index(end) + 1 if end else len(stages)
    if low > high:
        raise ValueError(f"--from {start!r} comes after --to {end!r}")
    return stages[low:high]
