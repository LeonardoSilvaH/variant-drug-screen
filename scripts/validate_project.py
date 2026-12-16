#!/usr/bin/env python3
"""Check a PDB + SDF project before committing days of compute to it.

    python scripts/validate_project.py --project path/to/project

Read-only, seconds to run, exits non-zero on anything that would make the
screen meaningless. Catches, per gene: a missing wild type (there would be
nothing to take a delta against), a variant directory with no PDB, no
ligands, and mutants whose sequence is not a clean single substitution of
their wild type -- those cannot share the wild type's MSA and usually mean
the model is not the variant its directory claims.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from screen.project import (  # noqa: E402
    ProjectError,
    describe_difference,
    extract_sequence,
    load_project,
)


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--gene", action="append", help="only this gene; repeatable")
    args = parser.parse_args()

    try:
        genes = load_project(args.project, args.gene)
    except ProjectError as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1

    problems = 0
    total_jobs = 0

    for gene in genes:
        wt_sequence, chain = extract_sequence(gene.wild_type.pdb)
        issues = []

        if not wt_sequence:
            issues.append("wild-type PDB has no readable CA atoms")
        if "X" in wt_sequence:
            issues.append(f"wild type has {wt_sequence.count('X')} unknown residue(s)")

        for mutant in gene.mutants:
            sequence, _ = extract_sequence(mutant.pdb)
            if not sequence:
                issues.append(f"{mutant.name}: no readable CA atoms")
                continue
            difference = describe_difference(wt_sequence, sequence)
            if difference:
                issues.append(f"{mutant.name}: {difference}")

        total_jobs += gene.jobs
        mark = "!!" if issues else "ok"
        print(f"{mark} {gene.name:<10} {len(gene.mutants):>3} mutants  "
              f"{len(gene.ligands):>3} ligands  {len(wt_sequence):>5} aa (chain {chain})"
              f"  {gene.jobs:>5} jobs")
        for issue in issues:
            print(f"     - {issue}")
        problems += len(issues)

    print(f"\n{len(genes)} genes, {total_jobs} protein x ligand jobs per arm")
    if problems:
        print(f"{problems} problem(s) found. They are reported, not fixed: a "
              "flagged mutant still screens, but its delta describes whatever "
              "the model actually is.")
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
