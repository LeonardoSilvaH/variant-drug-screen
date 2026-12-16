"""Merge the three result sets into one table and a readable report.

The consensus layer already joins MIVIDIA and Boltz-2 per (gene, mutation,
drug). What it cannot carry is anything about the *run*: which project
produced it, which structure each row came from, how many drugs a gene was
screened against. That provenance only exists here, where the project
directory and the stage graph are both in view -- and without it a
``consensus.csv`` six months old cannot be traced back to its inputs.

So the merged table is the consensus table plus provenance, and the report is
what a person reads instead of the table.
"""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import pandas as pd

from .config import Config
from .project import Gene, describe_difference, extract_sequence

NA = "—"


def _read(path: Path) -> pd.DataFrame:
    if not path.is_file():
        return pd.DataFrame()
    try:
        return pd.read_csv(path)
    except pd.errors.EmptyDataError:
        return pd.DataFrame()


def structure_provenance(genes: list[Gene]) -> pd.DataFrame:
    """One row per variant: the PDB it came from, and whether it is clean.

    ``manifest.tsv`` in the Boltz-2 run records which PDB each *job* used, but
    nothing records the wild type each mutant was compared against, which is
    the relationship both deltas rest on. This is that record.
    """
    rows = []
    for gene in genes:
        wt_sequence, _ = extract_sequence(gene.wild_type.pdb)
        rows.append(
            {
                "gene": gene.name,
                "mutation": None,
                "variant_dir": gene.wild_type.name,
                "pdb": str(gene.wild_type.pdb),
                "residues": len(wt_sequence),
                "is_wild_type": True,
                "model_issue": None,
            }
        )
        for mutant in gene.mutants:
            sequence, _ = extract_sequence(mutant.pdb)
            rows.append(
                {
                    "gene": gene.name,
                    "mutation": mutant.key,
                    "variant_dir": mutant.name,
                    "pdb": str(mutant.pdb),
                    "residues": len(sequence),
                    "is_wild_type": False,
                    "model_issue": describe_difference(wt_sequence, sequence) or None,
                }
            )
    return pd.DataFrame(rows)


def merge(config: Config, genes: list[Gene]) -> dict:
    """Write the merged table and reports; return a summary dict."""
    out = config.merged_dir
    out.mkdir(parents=True, exist_ok=True)

    consensus = _read(config.consensus_dir / "consensus.csv")
    counts = _read(config.consensus_dir / "agreement_counts.csv")
    by_gene = _read(config.consensus_dir / "correlation_by_gene.csv")
    provenance = structure_provenance(genes)

    provenance.to_csv(out / "structures.csv", index=False)

    if consensus.empty:
        summary = {
            "rows": 0,
            "note": "no consensus.csv yet -- the arms have not both finished",
        }
        (out / "summary.md").write_text(
            _summary_markdown(config, genes, consensus, counts, by_gene)
        )
        (out / "summary.json").write_text(json.dumps(summary, indent=2))
        return summary

    merged = consensus.merge(
        provenance[["gene", "mutation", "variant_dir", "pdb", "residues", "model_issue"]],
        on=["gene", "mutation"],
        how="left",
    )
    merged.insert(0, "project", config.project.name)
    merged.to_csv(out / "screen_results.csv", index=False)

    (out / "summary.md").write_text(
        _summary_markdown(config, genes, merged, counts, by_gene)
    )

    gene_dir = out / "genes"
    gene_dir.mkdir(exist_ok=True)
    for gene in genes:
        rows = merged[merged["gene"] == gene.name]
        if rows.empty:
            continue
        (gene_dir / f"{gene.name}.md").write_text(_gene_markdown(gene, rows))

    summary = {
        "rows": int(len(merged)),
        "genes": int(merged["gene"].nunique()),
        "comparable": int(merged["comparable"].fillna(False).astype(bool).sum())
        if "comparable" in merged.columns else 0,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def _fmt(value, spec: str = ".3f") -> str:
    if value is None or (isinstance(value, float) and value != value):
        return NA
    try:
        return format(value, spec)
    except (TypeError, ValueError):
        return str(value)


def _summary_markdown(
    config: Config,
    genes: list[Gene],
    merged: pd.DataFrame,
    counts: pd.DataFrame,
    by_gene: pd.DataFrame,
) -> str:
    lines = [
        f"# Screen summary — {config.project.name}",
        "",
        f"Run on {date.today().isoformat()} from `{config.project}`.",
        "",
        "## Input",
        "",
        "| | |",
        "|---|---|",
        f"| genes | {len(genes)} |",
        f"| variants | {sum(len(g.variants) for g in genes)} "
        f"({sum(len(g.mutants) for g in genes)} mutants + {len(genes)} wild-type) |",
        f"| ligands | {sum(len(g.ligands) for g in genes)} |",
        f"| jobs per arm | {sum(g.jobs for g in genes)} |",
        "",
    ]

    if merged.empty:
        lines += [
            "## Results",
            "",
            "No consensus table yet. Both arms must finish before the two can "
            "be compared — run `scripts/run_screen.py` again to continue.",
            "",
        ]
        return "\n".join(lines)

    lines += ["## Agreement", ""]
    if not counts.empty:
        lines += ["| category | pairs | share |", "|---|---:|---:|"]
        for _, row in counts.iterrows():
            lines.append(
                f"| `{row['agreement']}` | {int(row['pairs'])} | {row['share']:.1%} |"
            )
        lines.append("")
        lines += [
            "`agree_*` and `disagree` are the evidence; the rest records why a "
            "pair could not be compared. A `pocket_lost` row is Boltz-2 scoring "
            "a pair whose binding site MIVIDIA found did not survive the "
            "mutation.",
            "",
        ]

    if not by_gene.empty:
        lines += ["## Rank correlation per gene", "",
                  "| gene | n | Spearman ρ | p |", "|---|---:|---:|---:|"]
        for _, row in by_gene.iterrows():
            lines.append(
                f"| {row['gene']} | {int(row['n'])} | {_fmt(row.get('rho'))} "
                f"| {_fmt(row.get('p_value'), '.3g')} |"
            )
        lines.append("")

    issues = merged[merged["model_issue"].notna()][
        ["gene", "mutation", "model_issue"]
    ].drop_duplicates()
    if not issues.empty:
        lines += [
            "## Structures worth re-modelling",
            "",
            "These mutants are not a clean single substitution of their wild "
            "type, so both arms screened something other than the variant the "
            "directory names. They are flagged, not dropped.",
            "",
            "| gene | mutation | problem |",
            "|---|---|---|",
        ]
        for _, row in issues.iterrows():
            lines.append(f"| {row['gene']} | {row['mutation']} | {row['model_issue']} |")
        lines.append("")

    lines += [
        "## Files",
        "",
        "| file | what |",
        "|---|---|",
        "| `screen_results.csv` | every pair, both arms, agreement, provenance |",
        "| `structures.csv` | one row per variant: source PDB, length, issues |",
        "| `genes/<GENE>.md` | per-gene detail |",
        "",
    ]
    return "\n".join(lines)


def _gene_markdown(gene: Gene, rows: pd.DataFrame) -> str:
    lines = [
        f"# {gene.name}",
        "",
        f"{len(gene.mutants)} mutants × {len(gene.ligands)} ligands "
        f"= {gene.jobs} jobs per arm.",
        "",
        f"Wild type: `{gene.wild_type.pdb}`",
        "",
    ]

    if "agreement" in rows.columns:
        lines += ["## Agreement", "", "| category | pairs |", "|---|---:|"]
        for category, count in rows["agreement"].value_counts().items():
            lines.append(f"| `{category}` | {count} |")
        lines.append("")

    interesting = rows[rows["agreement"].isin(["disagree", "pocket_lost"])] \
        if "agreement" in rows.columns else pd.DataFrame()

    if not interesting.empty:
        lines += [
            "## Pairs to look at",
            "",
            "| mutation | drug | agreement | Δ PLANTS | Δ log₁₀(IC50) |",
            "|---|---|---|---:|---:|",
        ]
        for _, row in interesting.head(40).iterrows():
            lines.append(
                f"| {row['mutation']} | {row['drug']} | `{row['agreement']}` "
                f"| {_fmt(row.get('delta_plants'), '.2f')} "
                f"| {_fmt(row.get('delta_pred'), '.2f')} |"
            )
        lines.append("")

    lines += ["", "Negative deltas mean the mutant binds more tightly, on both scales."]
    return "\n".join(lines)
