"""The stage graph, the config that drives it, and the run-local staging."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from screen.config import ConfigError, load_config  # noqa: E402
from screen.project import load_project  # noqa: E402
from screen.runner import prepare  # noqa: E402
from screen.stages import build_stages, select  # noqa: E402

FIXTURES = Path(__file__).resolve().parent / "fixtures"
PROJECT = FIXTURES / "project"


@pytest.fixture
def config(tmp_path):
    """A config whose four 'repos' are empty directories.

    The graph can be built and inspected without any of the real pipelines
    installed; only running a stage needs them.
    """
    repos = {}
    for name in ("cobdock", "mividia", "boltz2", "consensus"):
        directory = tmp_path / name
        directory.mkdir()
        repos[name] = str(directory)

    # MIVIDIA is the one repo the runner copies from, so give it a Scripts/.
    (tmp_path / "mividia" / "Scripts").mkdir()
    (tmp_path / "mividia" / "Scripts" / "01_align_structures.py").write_text("# stub\n")

    path = tmp_path / "screen.yaml"
    path.write_text(yaml.safe_dump({
        "project": str(PROJECT),
        "work": str(tmp_path / "run"),
        "repos": repos,
        "envs": {"cobdock": "cobdock-env", "mividia": None,
                 "boltz2": "boltz2", "consensus": None},
    }))
    return load_config(path)


def test_config_resolves_paths(config):
    assert config.project == PROJECT.resolve()
    assert config.repos.mividia.is_dir()


def test_config_requires_all_four_repos(tmp_path):
    path = tmp_path / "screen.yaml"
    path.write_text(yaml.safe_dump({"project": str(PROJECT), "repos": {}}))
    with pytest.raises(ConfigError, match="repos"):
        load_config(path)


def test_config_rejects_a_missing_repo(tmp_path):
    path = tmp_path / "screen.yaml"
    path.write_text(yaml.safe_dump({
        "project": str(PROJECT),
        "repos": {"cobdock": str(tmp_path / "gone"), "mividia": str(tmp_path),
                  "boltz2": str(tmp_path), "consensus": str(tmp_path)},
    }))
    with pytest.raises(ConfigError, match="does not exist"):
        load_config(path)


def test_the_graph_runs_cobdock_before_mividia(config):
    names = [s.name for s in build_stages(config)]
    assert names.index("cobdock") < names.index("mividia-align")
    assert names.index("mividia-delta") < names.index("consensus-build")
    assert names.index("boltz2-collect") < names.index("consensus-build")


def test_boltz2_yaml_comes_after_its_msa(config):
    # make_yamls writes an absolute msa: path and skips any variant whose
    # .a3m is missing, so the MSA stage genuinely has to precede it.
    names = [s.name for s in build_stages(config)]
    assert names.index("boltz2-msa") < names.index("boltz2-yaml")


def test_every_output_lands_inside_the_run(config):
    # Nothing may be written into the four repositories: two screens must be
    # able to run against the same checkouts.
    for stage in build_stages(config):
        assert config.work in stage.produces.parents, stage.name


def test_expensive_stages_are_declared(config):
    stages = {s.name: s for s in build_stages(config)}
    assert stages["boltz2-predict"].gpu
    assert stages["boltz2-msa"].network
    assert not stages["consensus-build"].gpu


def test_mividia_stages_are_told_where_the_results_are(config):
    for stage in build_stages(config):
        if stage.name.startswith("mividia"):
            assert stage.extra_env["MIVIDIA_RESULTS"] == str(config.cobdock_results)


def test_select_narrows_the_graph(config):
    stages = build_stages(config)

    assert [s.name for s in select(stages, only=["cobdock"])] == ["cobdock"]

    ranged = [s.name for s in select(stages, start="boltz2-qc", end="boltz2-yaml")]
    assert ranged == ["boltz2-qc", "boltz2-msa", "boltz2-yaml"]


def test_select_rejects_an_unknown_stage(config):
    with pytest.raises(ValueError, match="not a stage"):
        select(build_stages(config), only=["nope"])


def test_select_rejects_a_backwards_range(config):
    with pytest.raises(ValueError, match="comes after"):
        select(build_stages(config), start="consensus-build", end="cobdock")


def test_prepare_isolates_mividia_from_its_repository(config):
    # MIVIDIA resolves Data/models, Analysis/ and Results/ from its own
    # __file__ with no override. Running it in place would read whatever is
    # in the checkout and write results back into it, so the runner stages a
    # private tree instead.
    genes = load_project(config.project)
    prepare(config, genes)

    assert (config.mividia_dir / "Scripts" / "01_align_structures.py").is_file()

    models = config.mividia_dir / "Data" / "models"
    assert models.is_symlink()
    assert models.resolve() == PROJECT.resolve()

    # The real repository is untouched.
    assert not (config.repos.mividia / "Analysis").exists()
    assert not (config.repos.mividia / "Data").exists()


def test_prepare_is_repeatable(config):
    genes = load_project(config.project)
    prepare(config, genes)
    prepare(config, genes)   # must not fail on the existing symlink or tree
    assert (config.mividia_dir / "Data" / "models").is_symlink()


def test_prepare_writes_the_cobdock_stage(config):
    genes = load_project(config.project)
    prepare(config, genes)
    assert (config.cobdock_dir / "cobdock_inputs.json").is_file()
    assert (config.cobdock_dir / "run_cobdock_stage.py").is_file()
