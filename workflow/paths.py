"""
Where the project keeps its files.

Every other class in this package takes its directories from one `ProjectPaths`
instance, so that a checkout of this repository works anywhere: the data, the
structures and the figures that the notebooks need live inside the repository
and are found relative to this file.

The large generated ensembles (the 450-structure runs of each model and the
time-ordered trajectories) are far too big for a repository and stay outside
it.  Point `runs` at them to regenerate the scoring tables from scratch, either
by passing `runs=` or by setting the environment variable CDK2_RUNS:

    export CDK2_RUNS=/path/to/runs450

Without it the notebooks still run end to end from the tables in `data/`.
"""

import os
from pathlib import Path


class ProjectPaths:
    """
    Directories of the project, resolved from the location of this file.

    Attributes
    ----------
    root : Path
        The repository root.
    data : Path
        Scoring tables, one CSV per run plus the crystal reference.
    structures : Path
        Activation loops of each run and the CDK2 body they are fitted on.
    figures : Path
        Figures written by the notebooks.
    inputs : Path
        Model input files (YAML for Boltz2 and BioEmu2, the alignments, the
        AlphaFold Server job description).
    runs : Path or None
        The generated ensembles, outside the repository.  None when they are
        not available on this machine.
    """

    def __init__(self, root=None, runs=None):
        self.root = Path(root) if root else Path(__file__).resolve().parent.parent
        self.data = self.root / "data"
        self.structures = self.root / "structures"
        self.figures = self.root / "figures"
        self.inputs = self.root / "inputs"
        self.images = self.root / "images"
        runs = runs or os.environ.get("CDK2_RUNS")
        self.runs = Path(runs) if runs and Path(runs).is_dir() else None

    def table(self, name):
        """Path of a scoring table in `data`, with or without the .csv suffix."""
        return self.data / (name if name.endswith(".csv") else f"{name}.csv")

    def need_runs(self, what="this step"):
        """Raise a clear error when a step needs the generated ensembles and they are absent."""
        if self.runs is None:
            raise FileNotFoundError(
                f"{what} needs the generated ensembles, which are not in this repository. "
                "Set CDK2_RUNS to the folder that holds them (it contains alphafold3/, boltz2/, "
                "bioemu2/ and trajectories/), or use the tables already in data/."
            )
        return self.runs

    def __repr__(self):
        return f"ProjectPaths(root={self.root}, runs={self.runs})"
