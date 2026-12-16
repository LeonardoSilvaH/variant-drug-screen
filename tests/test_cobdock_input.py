"""The CoBDock adapter, and the key bug it fixes."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from screen.cobdock_input import (  # noqa: E402
    build_inputs,
    ligand_id,
    target_id,
    write_cobdock_stage,
)
from screen.project import load_project  # noqa: E402

FIXTURES = Path(__file__).resolve().parent / "fixtures"
PROJECT = FIXTURES / "project"


def test_the_wild_type_key_is_spelled_correctly():
    # The reference driver builds this id with
    #     mutation_name.replace("p", "")
    # which removes EVERY lowercase p, not a prefix:
    #     "wild-type".replace("p", "") -> "wild-tye"
    # That is where WILD-TYE in the existing results comes from. New runs
    # must not reproduce it.
    assert "wild-type".replace("p", "") == "wild-tye"      # the bug, pinned
    assert target_id("KRAS", "wild-type", True) == "KRAS.WILD-TYPE"


def test_the_fixed_key_is_still_found_by_every_consumer():
    # MIVIDIA and the consensus layer both locate the reference by searching
    # for the substring WILD rather than matching a name, so correcting the
    # typo cannot break them.
    assert "WILD" in target_id("KRAS", "wild-type", True).upper()


def test_mutant_ids_strip_only_the_prefix():
    assert target_id("KRAS", "pG12D", False) == "KRAS.G12D"
    # A proline mutation is where a blanket replace would lose a residue:
    # "pP74A".replace("p","") happens to work, but only by luck.
    assert target_id("MYC", "pP74A", False) == "MYC.P74A"
    assert target_id("MYC", "P74A", False) == "MYC.P74A"


def test_ligand_ids_are_namespaced_by_gene():
    # CoBDock's ligand namespace is flat; two genes screening the same drug
    # would otherwise overwrite each other.
    assert ligand_id("KRAS", "Trametinib") == "KRAS_Trametinib"
    assert ligand_id("MYC", "Trametinib") != ligand_id("KRAS", "Trametinib")


def test_inputs_cover_every_variant_and_ligand():
    genes = load_project(PROJECT)
    inputs = build_inputs(genes)

    # KRAS: 3 variants, MYC: 3 variants
    assert len(inputs["submitted_target_pdb_files"]) == 6
    # KRAS: 2 ligands, MYC: 1
    assert len(inputs["submitted_ligand_pdb_files"]) == 3
    assert set(inputs["ligands_to_targets"]) == set(inputs["submitted_ligand_pdb_files"])


def test_a_ligand_is_docked_against_its_own_gene_only():
    # A cross-gene pair would be wasted docking: every delta is within a gene.
    genes = load_project(PROJECT)
    inputs = build_inputs(genes)

    targets = inputs["ligands_to_targets"]["KRAS_Trametinib"]["targets"]
    assert sorted(targets) == ["KRAS.A5V", "KRAS.G7D", "KRAS.WILD-TYPE"]
    assert all(t.startswith("KRAS.") for t in targets)


def test_every_path_is_absolute_and_real():
    genes = load_project(PROJECT)
    inputs = build_inputs(genes)
    for mapping in ("submitted_target_pdb_files", "submitted_ligand_pdb_files"):
        for path in inputs[mapping].values():
            assert Path(path).is_absolute()
            assert Path(path).is_file()


def test_stage_writes_auditable_inputs_and_a_driver(tmp_path):
    genes = load_project(PROJECT)
    inputs_path, driver_path = write_cobdock_stage(
        genes, tmp_path / "01_cobdock", tmp_path / "out"
    )

    assert inputs_path.is_file() and driver_path.is_file()

    # The inputs are data, not baked into the script, so a finished run can
    # be audited -- the reference driver recomputes them from a hardcoded
    # path, which makes that impossible.
    saved = json.loads(inputs_path.read_text())
    assert saved["ligands_to_targets"]["MYC_Olaparib"]["targets"]

    driver = driver_path.read_text()
    assert "cobdock_inputs.json" in driver
    assert "execute_cobdock" in driver
    assert str((tmp_path / "out").resolve()) in driver


def test_driver_is_valid_python(tmp_path):
    genes = load_project(PROJECT)
    _, driver_path = write_cobdock_stage(genes, tmp_path / "s", tmp_path / "out")
    compile(driver_path.read_text(), str(driver_path), "exec")
