"""The merged output: provenance, the table, and the reports."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from screen.config import load_config  # noqa: E402
from screen.merge import merge, structure_provenance  # noqa: E402
from screen.project import load_project  # noqa: E402

FIXTURES = Path(__file__).resolve().parent / "fixtures"
PROJECT = FIXTURES / "project"


@pytest.fixture
def config(tmp_path):
    repos = {}
    for name in ("cobdock", "mividia", "boltz2", "consensus"):
        (tmp_path / name).mkdir()
        repos[name] = str(tmp_path / name)
    path = tmp_path / "screen.yaml"
    path.write_text(yaml.safe_dump({
        "project": str(PROJECT),
        "work": str(tmp_path / "run"),
        "repos": repos,
    }))
    return load_config(path)


@pytest.fixture
def genes():
    return load_project(PROJECT)


def write_consensus(config, rows):
    config.consensus_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(config.consensus_dir / "consensus.csv", index=False)


def test_provenance_records_the_wild_type_each_mutant_is_measured_against(genes):
    frame = structure_provenance(genes)

    # One row per variant, wild types included.
    assert len(frame) == 6
    assert frame["is_wild_type"].sum() == 2

    kras = frame[(frame["gene"] == "KRAS") & (frame["mutation"] == "KRAS-G7D")]
    assert kras.iloc[0]["residues"] == 10
    assert kras.iloc[0]["model_issue"] is None


def test_provenance_flags_a_bad_model(genes):
    frame = structure_provenance(genes)
    bad = frame[frame["mutation"] == "MYC-S8P"].iloc[0]
    assert "length 8 vs wild-type 10" in bad["model_issue"]


def test_merge_attaches_provenance_to_every_pair(config, genes):
    write_consensus(config, [
        {"gene": "KRAS", "mutation": "KRAS-G7D", "drug": "Trametinib",
         "agreement": "agree_tighter", "comparable": True,
         "delta_plants": -7.7, "delta_pred": -0.6},
        {"gene": "MYC", "mutation": "MYC-S8P", "drug": "Olaparib",
         "agreement": "disagree", "comparable": True,
         "delta_plants": -3.0, "delta_pred": 0.9},
    ])

    summary = merge(config, genes)
    assert summary["rows"] == 2

    merged = pd.read_csv(config.merged_dir / "screen_results.csv")
    row = merged[merged["mutation"] == "KRAS-G7D"].iloc[0]

    # The row can now be traced back to the file it came from -- which is the
    # one thing consensus.csv cannot carry.
    assert row["project"] == PROJECT.name
    assert row["variant_dir"] == "pG7D"
    assert Path(row["pdb"]).is_file()
    assert row["residues"] == 10


def test_merge_surfaces_bad_models_in_the_summary(config, genes):
    write_consensus(config, [
        {"gene": "MYC", "mutation": "MYC-S8P", "drug": "Olaparib",
         "agreement": "agree_tighter", "comparable": True,
         "delta_plants": -3.0, "delta_pred": -0.5},
    ])
    merge(config, genes)

    summary = (config.merged_dir / "summary.md").read_text()
    assert "Structures worth re-modelling" in summary
    assert "MYC-S8P" in summary


def test_merge_writes_a_report_per_gene(config, genes):
    write_consensus(config, [
        {"gene": "KRAS", "mutation": "KRAS-G7D", "drug": "Trametinib",
         "agreement": "disagree", "comparable": True,
         "delta_plants": -7.7, "delta_pred": 0.6},
    ])
    merge(config, genes)

    report = (config.merged_dir / "genes" / "KRAS.md").read_text()
    assert "KRAS" in report
    assert "Pairs to look at" in report
    assert "Trametinib" in report
    # MYC has no consensus rows, so it gets no report rather than an empty one.
    assert not (config.merged_dir / "genes" / "MYC.md").exists()


def test_merge_before_the_arms_finish_says_so(config, genes):
    summary = merge(config, genes)
    assert summary["rows"] == 0
    text = (config.merged_dir / "summary.md").read_text()
    assert "No consensus table yet" in text
    # Provenance is still useful on its own, and is written either way.
    assert (config.merged_dir / "structures.csv").is_file()


def test_summary_counts_the_input(config, genes):
    merge(config, genes)
    text = (config.merged_dir / "summary.md").read_text()
    assert "| genes | 2 |" in text
    # KRAS 3 variants x 2 ligands + MYC 3 x 1 = 9
    assert "| jobs per arm | 9 |" in text
