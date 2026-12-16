"""One PDB + SDF project in, four pipelines driven, one merged result out.

This package orchestrates four repositories and reimplements none of them:
CoBDock (docking), MIVIDIA (pocket-matched deltas), boltz2-mutation-screening
(co-folding affinity) and mividia-boltz2-consensus (the join).
"""

from .config import Config, ConfigError, load_config
from .merge import merge
from .project import Gene, ProjectError, Variant, load_project
from .runner import run
from .stages import build_stages, select

__all__ = [
    "Config", "ConfigError", "load_config",
    "Gene", "Variant", "ProjectError", "load_project",
    "build_stages", "select", "run", "merge",
]

__version__ = "0.1.0"
