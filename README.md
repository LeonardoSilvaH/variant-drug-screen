# variant-drug-screen

One input — **PDB structures and SDF ligands** — driven through four
repositories, merged into one table.

```
project/<GENE>/wild-type/<GENE>.pdb
              /p<VARIANT>/ranked_0.pdb
              /<DRUG>.sdf
        │
        ├─► CoBDock          PDB target + SDF ligand → pockets + PLANTS poses
        │        │
        │        └─► MIVIDIA   (+ the same PDBs, to superimpose WT vs mutant)
        │                      → Δ PLANTS score, per matched pocket
        │
        └─► Boltz-2          the same PDB read as *sequence*,
                             the same SDF read as *SMILES*
                             → Δ predicted affinity
                                      │
                                      └─► consensus → agreement
                                                │
                                                └─► merge → one table
```

The two arms read **the same two files** and share nothing else. That is what
makes their agreement worth measuring: docking knows exactly where it docked
and mis-scores; a co-folding model has no pocket bookkeeping but is not bound
to a scoring function.

This repository **orchestrates and reimplements nothing.** Each stage shells
out to the repository that owns it:

| | repository |
|---|---|
| docking | [cobdock](https://github.com/manliu1225/CoBDock) |
| pocket-matched deltas | [MIVIDIA-project](https://github.com/LeonardoSilvaH/MIVIDIA-project) |
| co-folding affinity | [boltz2-mutation-screening](https://github.com/LeonardoSilvaH/boltz2-mutation-screening) |
| the join | [mividia-boltz2-consensus](https://github.com/LeonardoSilvaH/mividia-boltz2-consensus) |

## The input

One directory per gene:

```
<GENE>/<DRUG>.sdf            ligands, shared by every variant of the gene
<GENE>/wild-type/*.pdb       the reference structure
<GENE>/<VARIANT>/*.pdb       one modelled mutant per directory
```

**A gene needs its wild type.** Both arms report a delta against it — MIVIDIA
matches mutant pockets to wild-type pockets, Boltz-2 subtracts the wild-type
affinity. A lone mutant PDB is a structure to dock, not a result: there is
nothing to take a difference from. `load_project` refuses such a gene at read
time rather than after days of compute.

The same file is read two ways, and that is the whole trick: CoBDock is handed
the **PDB and SDF as files**, while Boltz-2 needs the **sequence** (recovered
from the PDB's Cα atoms, since predicted models carry no SEQRES) and a
**SMILES** (read from the SDF). No separate input format, no duplicated data.

## Setup

```bash
pip install -r requirements.txt
cp screen.example.yaml screen.yaml   # then edit the four repo paths
```

`screen.yaml` is the replacement for the absolute paths currently baked into
the reference drivers — `run_my_cobdock.py` hardcodes
`/hd/<user>/models/consolidated_projects`, which is why a run cannot be
reproduced anywhere else.

## Running it

**Check the input first.** Read-only, seconds, exits non-zero on anything that
would make the screen meaningless.

```bash
python scripts/validate_project.py --project path/to/project
```

**See the plan and what it will cost.**

```bash
python scripts/run_screen.py --config screen.yaml --dry-run
```

**Run it.**

```bash
python scripts/run_screen.py --config screen.yaml
```

Every stage declares the path it produces, and a stage whose output already
exists is skipped — so re-running the same command resumes. That matters:
a full screen spans a long CPU docking stage, a network MSA stage and
hundreds of GPU-hours, so it *will* be interrupted.

Narrow it with `--only <stage>`, `--from <stage>`, `--to <stage>`;
`--list-stages` prints them all.

## The stages

| stage | what | needs |
|---|---|---|
| `cobdock` | dock every ligand against every variant | cobdock-env, long |
| `mividia-check` | vet the CoBDock output before analysing it | |
| `mividia-align` | superimpose each mutant on its wild type | |
| `mividia-match` | match WT/mutant pockets by residue overlap | |
| `mividia-delta` | Δ PLANTS, matched pockets only | |
| `mividia-heatmaps`, `mividia-global` | MIVIDIA's own figures and stats | |
| `boltz2-qc` | is each mutant one clean substitution? | |
| `boltz2-msa` | one MSA per gene, patched per mutant | network |
| `boltz2-yaml` | PDB → sequence, SDF → SMILES, written as YAML | |
| `boltz2-predict` | co-fold and predict affinity | **GPU, hundreds of hours** |
| `boltz2-collect` | gather into results.csv / deltas.csv | |
| `consensus-build/-analyze/-figures` | join the two arms | |

Stages cannot share one environment — CoBDock pins an old AutoDock/MGLTools
stack, Boltz-2 pins a CUDA-matched torch — so each names its own in
`screen.yaml` and the runner shells out with `conda run`.

## Two things this repository has to work around

**MIVIDIA's paths are not configurable.** It resolves `Data/models`,
`Analysis/` and `Results/` from its own `__file__`, with no override — only
`MIVIDIA_RESULTS` is settable. Run in place it would read whatever happens to
be in the checkout and write results back into it, so two projects could not
be screened without clobbering each other.

So the runner stages a throwaway MIVIDIA tree inside the run: `Scripts/`
copied in, `Data/models` symlinked at the project. MIVIDIA's own path logic
then puts every output inside the run, and the repository is never touched.
If MIVIDIA ever grows a `MIVIDIA_MODELS` variable, this staging can go.

**The wild-type key was misspelled at the source.** The reference driver builds
CoBDock's target ids with:

```python
target_id = f"{protein_name}.{mutation_name.replace('p', '')}"
```

`str.replace` is not "strip the prefix" — it removes *every* lowercase `p`.
On a mutant it happens to work (`pG12D` → `G12D`); on the wild type:

```python
"wild-type".replace("p", "")   # -> 'wild-tye'
```

That is the origin of the `WILD-TYE` key in the existing results, which
MIVIDIA works around by searching for the substring `WILD`, and which the
consensus layer inherits. This repository strips the prefix properly, so new
runs produce `WILD-TYPE`. Every consumer looks for `WILD`, so the fix is
backwards-compatible — it just stops propagating a typo into the data.

## The merged output

In `<work>/05_merged/`:

| file | what |
|---|---|
| `screen_results.csv` | every pair, both arms, agreement, **plus provenance** |
| `structures.csv` | one row per variant: source PDB, length, model issues |
| `summary.md` | the run, the agreement breakdown, structures worth re-modelling |
| `genes/<GENE>.md` | per-gene detail, disagreements first |

The consensus layer already joins the two arms. What it cannot carry is
anything about the *run* — which project produced a row, which PDB a variant
came from, which wild type it was measured against. That provenance only
exists here, where the project directory and the stage graph are both in
view, and without it a six-month-old `consensus.csv` cannot be traced back to
its inputs.

Negative deltas mean the mutant binds more tightly, on both scales.

## Tests

```bash
python -m pytest tests -q
```

The fixtures are a tiny synthetic project — two genes, ten-residue proteins,
a three-atom ligand — so the graph, the adapters and the merge are all
exercised without any of the four pipelines installed. The tests that matter
most are the ones pinning the input contract: a gene without a wild type is
refused, and `"wild-type".replace("p","")` is asserted to be the bug it is.

## License

MIT — see [LICENSE](LICENSE).
