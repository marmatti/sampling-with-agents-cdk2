# The workflow

How a CDK2 structure becomes a point in a figure, and which class does each step.

```
input: one sequence and its cofactors            inputs/*.yaml, *.json, *.fasta, *_msa.csv
          |
          |  AlphaFoldServerJobs  |  Boltz2Runner  |  BioEmu2Sampler  |  BioEmu2Trajectory
          |  (a GPU, or the AlphaFold Server; never run by a notebook)
          v
generated structures                             $CDK2_RUNS/{alphafold3,boltz2,bioemu2,trajectories}/
          |                                      (hundreds of megabytes; not in this repository)
          |  StructureSet            reads a folder of models, an .xtc or a frames array
          |  KincoreFeatures.score   the distances, the dihedrals and the state of one structure
          v
one row per structure                            data/<run>.csv, data/crystals.csv
          |
          |  RunRegistry             which runs exist, and which have a table
          |  SummaryTables           the counts and shares quoted in the text
          |  SpreadAnalysis          how wide a run is, against the crystal chains
          |  TrajectoryAnalysis      the time-ordered runs: traces, states, correlation times
          |  StatePlots + PlotStyle  the figures
          v
figures and tables                               figures/*.png
```

The notebooks begin at the feature tables, which ship with the repository. They
need no GPU, no generated ensembles and no model installed, and they run in
seconds. Everything above that line is kept for the record and for rescoring,
and is never run by a notebook.

## Reading and scoring

| Module | Class | What it does |
|---|---|---|
| `paths.py` | `ProjectPaths` | Where the tables, structures, inputs and figures are, and where the generated ensembles are if this machine has them (`CDK2_RUNS`). |
| `kincore_features.py` | `KincoreFeatures` | The KinCore distances and dihedrals, the per-criterion labels, and the state of a structure. The two cutoffs live here. |
| `structure_sets.py` | `StructureSet` | One way to read any set of structures: a folder of model files, a trajectory with a topology, an array of frames, or the curated crystal chains. |
| `run_registry.py` | `RunRegistry` | The runs: key, model, input label, where the structures are, whether a table exists. |

## Saying what the numbers mean

| Module | Class | What it does |
|---|---|---|
| `summary_tables.py` | `SummaryTables` | States per run, the criteria table, and the per-coordinate numbers quoted in the text. |
| `spread_analysis.py` | `SpreadAnalysis` | The spread of each coordinate within one run, against the spread of the crystal chains: what separates a model that answered once from one that sampled. |
| `trajectory_analysis.py` | `TrajectoryAnalysis` | The time-ordered runs: traces, state shares, per-run summary and correlation times. |

## Drawing

| Module | Class | What it does |
|---|---|---|
| `plot_style.py` | `PlotStyle` | One style for every figure: the colours of the states, the cutoff lines, the crystal background, and saving. |
| `state_plots.py` | `StatePlots` | The crystal map, the grid of run panels, the state bars, and a single run on its own. |
| `loop_extractor.py` | `LoopExtractor` | The activation loops of a run, fitted into one frame, which is what `structures/` holds. |
| `loop_renderer.py` | `LoopRenderer` | The ray-traced pictures of those loops, through an external molecular viewer. No notebook calls it. |

## Generating

These need a GPU and the model's own environment; the three models have
incompatible dependencies, so each class imports what it needs inside its
methods and nothing is imported when the package is.

| Module | Class | What it does |
|---|---|---|
| `boltz2_runner.py` | `Boltz2Runner` | Writes an input and runs the Boltz2 CLI: seeds of diffusion samples, with or without cofactors, cyclin A or a structural template. |
| `bioemu2_sampler.py` | `BioEmu2Sampler` | Independent equilibrium samples of one input. |
| `bioemu2_trajectory.py` | `BioEmu2Trajectory` | Time-ordered runs from a crystal start, checkpointed so a stopped run resumes. |
| `alphafold_server.py` | `AlphaFoldServerJobs` | The job file for the AlphaFold Server, and unpacking what it returns. The server is used through a browser; nothing here submits it. |
| `start_structure.py` | `StartStructure` | The start structure of a propagated run: gaps rebuilt, cofactors placed, atoms in the order the sampler expects. |

`scripts/` holds the shell drivers that actually queued these runs on this
machine — which card, which caps, in which order, and what to wait for.

## Conventions

- CDK2 is **chain 0** of every file, and residues are numbered as in UniProt
  P24941, which matches chain A of 1FIN. Generated files start at residue 1 and
  are renumbered as they are read; crystal chains keep their PDB numbering.
- A run key is `<model>_<input>`, as in `bioemu2_cyclinA_pT160`, and its table is
  `data/<key>.csv`. `RunRegistry` is the only place that list is written down.
- A state comes from the two cutoffs and nothing else. No clustering is used
  anywhere in this repository, so a state is always reproducible from one row of
  a table.
- Colours are fixed in `PlotStyle`: red anchored, blue unanchored, black neither,
  light tints for the crystal chains. A figure never picks its own colours.

## Rescoring a run from the structures

With the generated ensembles on this machine and `CDK2_RUNS` pointing at them:

```python
from workflow import ProjectPaths, RunRegistry, KincoreFeatures

paths = ProjectPaths()
registry = RunRegistry(paths)
features = KincoreFeatures()

structures = registry.structures("bioemu2_apo")        # folder, .xtc or frames
structures.scored(features, paths.table("bioemu2_apo"))
```

and for the crystal reference, from the curated chains:

```python
from workflow import StructureSet

crystals = StructureSet.crystals(paths.structures / "crystals")
crystals.scored(features, paths.table("crystals"))     # keeps PDB numbering
```

Both write the same columns the shipped tables have, so a rescored run drops
straight into the notebooks.
