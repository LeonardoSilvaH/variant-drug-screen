#!/usr/bin/env python3
"""Merge the three result sets without re-running anything.

    python scripts/merge_results.py --config screen.yaml

Useful when the stages were run by hand, or on another machine, and only the
final table and reports are wanted.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from screen import ConfigError, load_config  # noqa: E402
from screen.merge import merge  # noqa: E402
from screen.project import load_project  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--config", type=Path, default=Path("screen.yaml"))
    args = parser.parse_args()

    try:
        config = load_config(args.config)
    except ConfigError as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 2

    genes = load_project(config.project, config.genes)
    summary = merge(config, genes)
    print(f"merged -> {config.merged_dir}")
    for key, value in summary.items():
        print(f"  {key}: {value}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
