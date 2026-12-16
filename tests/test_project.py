"""Reading the primary input: PDB structures and SDF ligands."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from screen.project import (  # noqa: E402
    ProjectError,
    describe_difference,
    extract_sequence,
    load_gene,
    load_project,
)

FIXTURES = Path(__file__).resolve().parent / "fixtures"
PROJECT = FIXTURES / "project"


def test_project_loads_every_gene():
    genes = load_project(PROJECT)
    assert [g.name for g in genes] == ["KRAS", "MYC"]


def test_gene_separates_wild_type_from_mutants():
    gene = load_gene(PROJECT / "KRAS")
    assert gene.wild_type.is_wild_type
    assert {m.name for m in gene.mutants} == {"pG7D", "pA5V"}
    assert all(not m.is_wild_type for m in gene.mutants)


def test_ligands_are_shared_by_every_variant():
    gene = load_gene(PROJECT / "KRAS")
    assert {l.name for l in gene.ligands} == {"Trametinib", "Sorafenib"}
    # 3 variants (WT + 2 mutants) x 2 ligands
    assert gene.jobs == 6


def test_variant_key_strips_the_alphafold_prefix():
    gene = load_gene(PROJECT / "KRAS")
    mutant = next(m for m in gene.mutants if m.name == "pG7D")
    assert mutant.core == "G7D"
    assert mutant.key == "KRAS-G7D"


def test_wild_type_core_is_explicit():
    gene = load_gene(PROJECT / "KRAS")
    assert gene.wild_type.core == "WILD-TYPE"


def test_a_gene_without_a_wild_type_is_refused():
    # Both arms report a delta against the wild type. Screening a lone mutant
    # would burn the compute and produce nothing comparable, so this must
    # fail at read time rather than at the join, days later.
    with pytest.raises(ProjectError, match="no wild-type structure"):
        load_project(FIXTURES / "no_wildtype")


def test_missing_project_directory_is_refused(tmp_path):
    with pytest.raises(ProjectError, match="not found"):
        load_project(tmp_path / "nope")


def test_gene_filter(tmp_path):
    genes = load_project(PROJECT, ["KRAS"])
    assert [g.name for g in genes] == ["KRAS"]

    with pytest.raises(ProjectError, match="no such gene"):
        load_project(PROJECT, ["NOTAGENE"])


def test_sequence_comes_back_from_the_ca_atoms():
    # Predicted models carry no SEQRES, so the sequence has to be recovered
    # from coordinates -- this is the same read Boltz-2 does to build its YAML.
    sequence, chain = extract_sequence(PROJECT / "KRAS" / "wild-type" / "KRAS.pdb")
    assert sequence == "MKVLATGSAW"
    assert chain == "A"


def test_mutation_shows_up_in_the_sequence():
    wt, _ = extract_sequence(PROJECT / "KRAS" / "wild-type" / "KRAS.pdb")
    mut, _ = extract_sequence(PROJECT / "KRAS" / "pG7D" / "ranked_0.pdb")
    assert describe_difference(wt, mut) == ""   # clean single substitution
    assert wt[6] == "G" and mut[6] == "D"


def test_a_truncated_model_is_described_not_accepted_silently():
    wt, _ = extract_sequence(PROJECT / "MYC" / "wild-type" / "MYC.pdb")
    mut, _ = extract_sequence(PROJECT / "MYC" / "pS8P" / "ranked_0.pdb")
    assert "length 8 vs wild-type 10" in describe_difference(wt, mut)


def test_identical_sequence_is_reported():
    assert describe_difference("MKVL", "MKVL") == "identical to wild-type"


def test_several_substitutions_are_counted():
    message = describe_difference("MKVL", "MAVA")
    assert message.startswith("2 substitutions")


def test_variant_directory_without_a_pdb_is_refused(tmp_path):
    gene_dir = tmp_path / "TP53"
    (gene_dir / "wild-type").mkdir(parents=True)
    (gene_dir / "wild-type" / "TP53.pdb").write_text("ATOM      1  CA  ALA A   1  \n")
    (gene_dir / "pR175H").mkdir()
    (gene_dir / "Drug.sdf").write_text("x")

    with pytest.raises(ProjectError, match="no .pdb"):
        load_gene(gene_dir)


def test_gene_without_ligands_is_refused(tmp_path):
    gene_dir = tmp_path / "TP53"
    for sub in ("wild-type", "pR175H"):
        (gene_dir / sub).mkdir(parents=True)
        (gene_dir / sub / "x.pdb").write_text("ATOM      1  CA  ALA A   1  \n")

    with pytest.raises(ProjectError, match="no .sdf"):
        load_gene(gene_dir)
