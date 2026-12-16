#!/usr/bin/env python3
"""Run the whole screen from one PDB + SDF project.

    python scripts/run_screen.py --config screen.yaml --dry-run
    python scripts/run_screen.py --config screen.yaml
    python scripts/run_screen.py --config screen.yaml --from boltz2-collect

Every stage is skipped if its output already exists, so re-running the same
command resumes an interrupted screen. Start with ``--dry-run``: it reads the
project, reports how many jobs the run implies, and says which stages would
run and which need a GPU or the network.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from screen import ConfigError, ProjectError, build_stages, load_config, run, select  # noqa: E402
from screen.merge import merge  # noqa: E402
from screen.project import load_project  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--config", type=Path, default=Path("screen.yaml"))
    parser.add_argument("--only", action="append",
                        help="run just this stage; repeatable")
    parser.add_argument("--from", dest="start", help="start at this stage")
    parser.add_argument("--to", dest="end", help="stop after this stage")
    parser.add_argument("--dry-run", action="store_true",
                        help="report the plan and cost, run nothing")
    parser.add_argument("--force", action="store_true",
                        help="re-run stages whose output already exists")
    parser.add_argument("--no-merge", action="store_true",
                        help="skip the final merge step")
    parser.add_argument("--list-stages", action="store_true")
    args = parser.parse_args()

    try:
        config = load_config(args.config)
    except ConfigError as error:
        print(f"ERROR: {error}", file=sys.stderr)
        print("\nStart from screen.example.yaml.", file=sys.stderr)
        return 2

    stages = build_stages(config)

    if args.list_stages:
        for stage in stages:
            flags = " ".join(f"[{f}]" for f, on in
                             (("GPU", stage.gpu), ("network", stage.network)) if on)
            print(f"{stage.name:<20} {stage.title} {flags}".rstrip())
        return 0

    try:
        selected = select(stages, args.only, args.start, args.end)
    except ValueError as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 2

    try:
        results = run(config, selected, dry_run=args.dry_run, force=args.force)
    except (ProjectError, FileNotFoundError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1

    if any(r.status == "failed" for r in results):
        print("\nScreen stopped at the first failing stage. "
              "Fix the cause and re-run the same command: finished stages are "
              "skipped.", file=sys.stderr)
        return 1

    if args.dry_run or args.no_merge:
        return 0

    genes = load_project(config.project, config.genes)
    summary = merge(config, genes)
    print(f"\nmerged → {config.merged_dir}")
    for key, value in summary.items():
        print(f"  {key}: {value}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
