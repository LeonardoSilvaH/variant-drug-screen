"""Where the four repositories and their environments live.

Nothing here is hardcoded to one machine. The reference drivers in these
repositories carry absolute paths like ``/hd/<user>/models/consolidated_projects``
baked into the source, which is why a run cannot be reproduced anywhere else;
this file is the replacement for that.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import yaml


class ConfigError(ValueError):
    """The configuration does not describe a runnable screen."""


@dataclass
class Repos:
    cobdock: Path
    mividia: Path
    boltz2: Path
    consensus: Path


@dataclass
class Envs:
    """Conda environment per stage group, or ``None`` to use the current one.

    These genuinely cannot be one environment: CoBDock pins an old MGLTools /
    AutoDock stack, and Boltz-2 pins a CUDA-matched torch. Trying to merge
    them is how both end up broken, so each stage names its own and the
    runner shells out with ``conda run``.
    """

    cobdock: str | None = "cobdock-env"
    mividia: str | None = None
    boltz2: str | None = "boltz2"
    consensus: str | None = None


@dataclass
class CobdockOptions:
    docking_program: str = "plants"
    num_top_pockets: int = 3
    num_poses: int = 10


@dataclass
class Config:
    project: Path
    work: Path
    repos: Repos
    envs: Envs = field(default_factory=Envs)
    cobdock: CobdockOptions = field(default_factory=CobdockOptions)
    genes: list[str] | None = None

    # ---- derived paths, all inside work/ so a run is self-contained ----

    @property
    def cobdock_dir(self) -> Path:
        return self.work / "01_cobdock"

    @property
    def cobdock_results(self) -> Path:
        """CoBDock's own output tree -- what MIVIDIA reads as MIVIDIA_RESULTS."""
        return self.cobdock_dir / "output"

    @property
    def mividia_dir(self) -> Path:
        """A run-local MIVIDIA tree.

        MIVIDIA resolves ``Data/models``, ``Analysis/`` and ``Results/``
        from its own ``__file__``, with no override. Run in place it would
        read whatever happens to be in its repository and write results back
        into it, so two projects could not be screened without clobbering
        each other and the repository would never be clean.

        So the runner builds a throwaway tree here -- its ``Scripts/`` copied
        in, ``Data/models`` symlinked at the project -- and MIVIDIA's own
        path logic then puts every output inside this run.
        """
        return self.work / "02_mividia"

    @property
    def mividia_analysis(self) -> Path:
        return self.mividia_dir / "Analysis"

    @property
    def boltz2_work(self) -> Path:
        return self.work / "03_boltz2_work"

    @property
    def boltz2_out(self) -> Path:
        return self.work / "03_boltz2_out"

    @property
    def consensus_dir(self) -> Path:
        return self.work / "04_consensus"

    @property
    def merged_dir(self) -> Path:
        return self.work / "05_merged"

    @property
    def state_file(self) -> Path:
        return self.work / "state.json"


def _path(value, base: Path, what: str) -> Path:
    if value is None:
        raise ConfigError(f"missing required path: {what}")
    path = Path(str(value)).expanduser()
    return path if path.is_absolute() else (base / path).resolve()


def load_config(path: Path) -> Config:
    """Read ``screen.yaml``. Relative paths resolve against the file itself."""
    path = Path(path).resolve()
    if not path.is_file():
        raise ConfigError(f"no configuration file at {path}")

    raw = yaml.safe_load(path.read_text()) or {}
    base = path.parent

    repos_raw = raw.get("repos") or {}
    missing = [k for k in ("cobdock", "mividia", "boltz2", "consensus")
               if not repos_raw.get(k)]
    if missing:
        raise ConfigError(
            f"{path}: repos.{{{', '.join(missing)}}} must be set. "
            "Each is the checkout of one of the four repositories this "
            "screen drives."
        )

    repos = Repos(
        cobdock=_path(repos_raw["cobdock"], base, "repos.cobdock"),
        mividia=_path(repos_raw["mividia"], base, "repos.mividia"),
        boltz2=_path(repos_raw["boltz2"], base, "repos.boltz2"),
        consensus=_path(repos_raw["consensus"], base, "repos.consensus"),
    )

    envs_raw = raw.get("envs") or {}
    envs = Envs(
        cobdock=envs_raw.get("cobdock", "cobdock-env"),
        mividia=envs_raw.get("mividia"),
        boltz2=envs_raw.get("boltz2", "boltz2"),
        consensus=envs_raw.get("consensus"),
    )

    cobdock_raw = raw.get("cobdock") or {}
    options = CobdockOptions(
        docking_program=cobdock_raw.get("docking_program", "plants"),
        num_top_pockets=int(cobdock_raw.get("num_top_pockets", 3)),
        num_poses=int(cobdock_raw.get("num_poses", 10)),
    )

    config = Config(
        project=_path(raw.get("project"), base, "project"),
        work=_path(raw.get("work", "runs/default"), base, "work"),
        repos=repos,
        envs=envs,
        cobdock=options,
        genes=raw.get("genes") or None,
    )

    for name, repo in (
        ("cobdock", repos.cobdock),
        ("mividia", repos.mividia),
        ("boltz2", repos.boltz2),
        ("consensus", repos.consensus),
    ):
        if not repo.is_dir():
            raise ConfigError(f"repos.{name} does not exist: {repo}")

    return config
