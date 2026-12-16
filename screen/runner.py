"""Execute the stage graph: prepare, run, resume.

Resumability is the whole design. A full screen spans a long CPU docking
stage, a network MSA stage and hundreds of GPU-hours of prediction, so it
*will* be interrupted. Every stage declares the path it produces; a stage
whose output already exists is skipped, so re-running the same command picks
up where it stopped. Nothing is recomputed to find out it was already done.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

from .cobdock_input import write_cobdock_stage
from .config import Config
from .project import Gene, load_project
from .stages import Stage


@dataclass
class StageResult:
    name: str
    status: str            # "ok" | "skipped" | "failed" | "would-run"
    seconds: float = 0.0
    message: str = ""


def prepare(config: Config, genes: list[Gene]) -> None:
    """Materialise everything the stages need before any of them runs.

    Two pieces of staging happen here:

    * CoBDock's inputs and driver, generated from the project rather than
      hardcoded, so a finished run can be audited.
    * A run-local MIVIDIA tree. MIVIDIA resolves ``Data/models``,
      ``Analysis/`` and ``Results/`` from its own ``__file__`` and offers no
      override, so running it in place would read whatever is in the
      repository and write results back into it. Copying ``Scripts/`` into
      the run and symlinking ``Data/models`` at the project makes MIVIDIA's
      own path logic land everything inside this run instead -- the
      repository is left untouched and two projects cannot collide.
    """
    config.work.mkdir(parents=True, exist_ok=True)

    write_cobdock_stage(
        genes,
        config.cobdock_dir,
        config.cobdock_results,
        docking_program=config.cobdock.docking_program,
        num_top_pockets=config.cobdock.num_top_pockets,
        num_poses=config.cobdock.num_poses,
    )

    tree = config.mividia_dir
    scripts_src = config.repos.mividia / "Scripts"
    if not scripts_src.is_dir():
        raise FileNotFoundError(f"MIVIDIA Scripts/ not found at {scripts_src}")

    tree.mkdir(parents=True, exist_ok=True)
    scripts_dst = tree / "Scripts"
    if scripts_dst.exists():
        shutil.rmtree(scripts_dst)
    shutil.copytree(scripts_src, scripts_dst,
                    ignore=shutil.ignore_patterns("__pycache__"))

    data = tree / "Data"
    data.mkdir(exist_ok=True)
    models = data / "models"
    if models.is_symlink() or models.exists():
        if models.is_symlink():
            models.unlink()
        else:
            shutil.rmtree(models)
    models.symlink_to(config.project.resolve(), target_is_directory=True)

    config.boltz2_work.mkdir(parents=True, exist_ok=True)


def _produced(stage: Stage) -> bool:
    path = stage.produces
    if not path.exists():
        return False
    if path.is_dir():
        # A directory counts only once it has something in it: boltz2's
        # output root is created before the first prediction lands.
        return any(path.iterdir())
    return True


def _command(stage: Stage, config: Config) -> list[str]:
    if stage.env:
        # conda run keeps each stage in its own interpreter, which is the
        # point: these environments cannot be merged.
        return ["conda", "run", "-n", stage.env, "--no-capture-output", *stage.command]
    return [sys.executable if stage.command[0] == "python" else stage.command[0],
            *stage.command[1:]]


def run_stage(stage: Stage, config: Config, log_dir: Path) -> StageResult:
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"{stage.name}.log"

    environment = dict(os.environ)
    environment.update(stage.extra_env)

    command = _command(stage, config)
    started = time.monotonic()

    with log_path.open("w") as log:
        log.write(f"$ {' '.join(command)}\n\n")
        log.flush()
        completed = subprocess.run(
            command,
            cwd=str(stage.cwd or config.work),
            env=environment,
            stdout=log,
            stderr=subprocess.STDOUT,
        )

    seconds = time.monotonic() - started

    if completed.returncode != 0:
        tail = "\n".join(log_path.read_text(errors="replace").splitlines()[-15:])
        return StageResult(
            stage.name, "failed", seconds,
            f"exit {completed.returncode}; last lines of {log_path}:\n{tail}",
        )

    # A stage that exits 0 without producing its output is a silent failure,
    # and the next stage would fail far from the cause.
    if not _produced(stage):
        return StageResult(
            stage.name, "failed", seconds,
            f"exited 0 but did not produce {stage.produces}. Full log: {log_path}",
        )

    if stage.name in ("mividia-check", "boltz2-qc"):
        stage.produces.parent.mkdir(parents=True, exist_ok=True)
        stage.produces.touch()

    return StageResult(stage.name, "ok", seconds)


def _marker_stage(stage: Stage) -> bool:
    return stage.produces.name.startswith(".")


def run(
    config: Config,
    stages: list[Stage],
    dry_run: bool = False,
    force: bool = False,
) -> list[StageResult]:
    """Run *stages* in order, skipping those already done."""
    genes = load_project(config.project, config.genes)

    jobs = sum(g.jobs for g in genes)
    print(f"project : {config.project}")
    print(f"genes   : {len(genes)}")
    print(f"variants: {sum(len(g.variants) for g in genes)}")
    print(f"ligands : {sum(len(g.ligands) for g in genes)}")
    print(f"jobs    : {jobs} protein × ligand pairs, per arm")
    print(f"work    : {config.work}\n")

    if not dry_run:
        prepare(config, genes)

    results: list[StageResult] = []
    log_dir = config.work / "logs"

    for stage in stages:
        done = _produced(stage) and not (force and not _marker_stage(stage))

        if dry_run:
            flags = []
            if stage.gpu:
                flags.append("GPU")
            if stage.network:
                flags.append("network")
            suffix = f"  [{', '.join(flags)}]" if flags else ""
            status = "done" if done else "would run"
            print(f"  {stage.name:<20} {status:<9} {stage.title}{suffix}")
            if stage.note:
                print(f"  {'':<20} {'':<9} ({stage.note})")
            results.append(StageResult(stage.name, "would-run"))
            continue

        if done:
            print(f"  {stage.name:<20} skipped   (already produced {stage.produces})")
            results.append(StageResult(stage.name, "skipped"))
            continue

        print(f"  {stage.name:<20} running   {stage.title}", flush=True)
        result = run_stage(stage, config, log_dir)
        results.append(result)

        if result.status == "failed":
            print(f"  {stage.name:<20} FAILED    {result.message}")
            break

        print(f"  {stage.name:<20} ok        {result.seconds:.1f}s")

    if not dry_run:
        _write_state(config, results)

    return results


def _write_state(config: Config, results: list[StageResult]) -> None:
    state = {
        "project": str(config.project),
        "work": str(config.work),
        "finished": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "stages": [
            {"name": r.name, "status": r.status, "seconds": round(r.seconds, 1)}
            for r in results
        ],
    }
    config.state_file.write_text(json.dumps(state, indent=2))
