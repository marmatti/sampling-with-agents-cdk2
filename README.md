# Sampling the activation loop of CDK2

Can a generative model produce both arrangements of a kinase activation loop,
or does it answer once? This repository holds the code, the scored data and the
figures behind the CDK2 part of the hackathon write-up.

Cyclin-dependent kinase 2 switches between two arrangements of its activation
loop (residues 145–172). In one the loop is held down at both ends and the
C-helix is rotated in; in the other the loop is released and the C-helix swings
out. Both are well populated in the PDB, so the question above can be checked
against experiment rather than against intuition.

Three models were given the same 298-residue CDK2 sequence (UniProt P24941) and
the same set of cofactors:

| model | how it was run | structures per input |
|---|---|---|
| AlphaFold3 | AlphaFold Server, in the browser | 5 |
| Boltz2 | locally, 18 seeds × 25 diffusion samples | 450 |
| BioEmu2 | locally, equilibrium sampling | 450 |

BioEmu2 was also used as a propagator, which asks a different question: not
which arrangements it can produce, but whether it moves between them. Eight
chains of 1,000 steps at a lag time of 1 µs were run from a crystal start, so
each chain covers a nominal millisecond.

## Start here

The four notebooks are the documentation. Each explains a stage in prose and
calls the `workflow` package in a few lines:

1. `Workflow1_The_two_states_of_the_activation_loop.ipynb` — what is measured,
   the KinCore coordinates and cutoffs, and the crystal reference set.
2. `Workflow2_Generating_structures.ipynb` — what each model was asked for and
   how each run was launched.
3. `Workflow3_Scoring_and_states.ipynb` — every run on the two coordinates, the
   shares of each state, and the criteria table that explains them.
4. `Workflow4_Time_ordered_runs.ipynb` — the propagated runs and what they show.

Every notebook except the second produces its figures, and every one of them
runs from the data in this repository and needs no GPU. Notebook 2 builds and
prints the model inputs rather than launching runs.

```bash
pip install -r requirements.txt
jupyter lab Workflow1_The_two_states_of_the_activation_loop.ipynb
```

## Layout

```
workflow/     one class per file, with a module docstring that explains the step
data/         scoring tables: one CSV per run, plus the crystal reference
structures/   activation loops of each run, fitted into one frame, and the body
inputs/       model inputs: YAML per run, the alignments, the server job file
figures/      figures written by the notebooks
render/       the viewer script behind the ray-traced pictures of the loops
scripts/      the shell scripts that queued the runs on the GPUs
```

`workflow/WORKFLOW.md` explains how a structure becomes a point in a figure
and what each class is for; `workflow/__init__.py` lists them in order.

## The measuring stick

Each structure is reduced to the same geometry and labelled with the rules of
KinCore (Modi and Dunbrack; Faezov and Dunbrack). Two distances carry most of
the argument:

| coordinate | atoms | cutoff |
|---|---|---|
| C-helix | K33(Cβ)–E51(Cβ) | ≤ 10 Å |
| loop N-end hydrogen bond | L124–R150 backbone N–O | ≤ 3.6 Å |

Both inside the cutoff is **anchored**, both outside **unanchored**, anything
else is **neither** — almost always a formed hydrogen bond with the C-helix
still out. A third distance, V163(Cβ)–L148(Cα) ≤ 8 Å, reports whether the
C-terminal end of the loop is packed against the kinase as well.

## What is not in here

The generated ensembles themselves — 450 structures per run, and hundreds of
megabytes of trajectory frames — are too large for a repository. The scoring
tables in `data/` are what the figures are drawn from, and they were produced
from those ensembles with the code in `workflow/`. To rebuild them from the
structures, point the environment variable `CDK2_RUNS` at the folder that holds
`alphafold3/`, `boltz2/`, `bioemu2/` and `trajectories/`.

The ray-traced pictures of the loops that accompany the figures in the write-up
are made with a molecular viewer outside this package; `LoopExtractor` writes
the files they are drawn from.

One input references a crystal chain used as a structural template
(`inputs/cdk2_apo_template_6GUE.yaml`). The chain is PDB entry 6GUE, chain C;
put it in `inputs/templates/` to rerun that control.

## Running the models

The three models have incompatible dependencies and were each run in their own
environment; nothing in `workflow/` assumes they are installed, and the imports
happen inside the methods that need them.

* **Boltz2** — a GPU with 10 GB is enough with the alignment capped at 1,024
  sequences and the cuEquivariance kernels off. A 450-structure run takes about
  an hour; a complex with cyclin A takes several.
* **BioEmu2** — the `bioemu2-preview` checkpoint. The cyclin A complexes need
  `bf16-mixed` precision and a capped alignment to fit the same card.
* **AlphaFold3** — through the AlphaFold Server; `AlphaFoldServerJobs` writes the
  job file and unpacks the downloaded results.

Alignments were computed once with the ColabFold MMseqs2 server and are in
`inputs/`, so no run repeats that query.
