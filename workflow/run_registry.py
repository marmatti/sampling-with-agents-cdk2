"""
The runs compared in this project.

One row per (model, input): the three models were given the same 298-residue
CDK2 sequence (UniProt P24941) and the same set of inputs, so that the only
thing that changes between rows is the model or the cofactors it was given.

    AlphaFold3   run on the AlphaFold Server, 5 structures per job
    Boltz2       18 seeds x 25 diffusion samples = 450 structures per input
    BioEmu2      450 independent samples per input, plus time-ordered runs

`RunRegistry` is the single place that knows the key, the model, the label used
in figures, whether the model was given ATP and Mg, and where the structures
and the scoring table of each run live.  Everything downstream iterates over
it, so adding a run means adding one row here.
"""

from pathlib import Path

from .paths import ProjectPaths
from .structure_sets import StructureSet


class RunRegistry:
    """
    Registry of the model runs, and the glue to find them on disk.

    Parameters
    ----------
    paths : ProjectPaths, optional
        Defaults to a fresh `ProjectPaths()`.

    Examples
    --------
        reg = RunRegistry()
        reg.keys()                       # every run key
        reg.table("boltz2_apo")          # scores of one run, as arrays
        reg.scored()                     # the runs that have a table in data/
    """

    # key, model, label, LaTeX label, model was given ATP/Mg, folder under the
    # generated ensembles, number of structures expected
    RUNS = [
        ("alphafold3_apo", "AlphaFold3", "no cofactor", "no cofactor", False, "alphafold3/apo", 5),
        ("alphafold3_all_cofactors", "AlphaFold3", "all four cofactors", "all four cofactors", True, "alphafold3/all_cofactors", 5),
        ("boltz2_apo", "Boltz2", "no cofactor", "no cofactor", False, "boltz2/apo_450", 450),
        ("boltz2_ATP", "Boltz2", "ATP", "ATP", True, "boltz2/ATP_450", 450),
        ("boltz2_Mg", "Boltz2", "Mg", r"Mg\textsuperscript{2+}", True, "boltz2/Mg_450", 450),
        ("boltz2_ATP_Mg", "Boltz2", "ATP, Mg", r"ATP, Mg\textsuperscript{2+}", True, "boltz2/ATP_Mg_450", 450),
        ("boltz2_pT160", "Boltz2", "pT160", "pT160", False, "boltz2/pT160_450", 450),
        ("boltz2_pT160_ATP_Mg", "Boltz2", "pT160, ATP, Mg", r"pT160, ATP, Mg\textsuperscript{2+}", True, "boltz2/pT160_ATP_Mg_450", 450),
        ("boltz2_cyclinA", "Boltz2", "cyclin A", "cyclin A", False, "boltz2/cyclinA_450", 450),
        ("boltz2_cyclinA_pT160", "Boltz2", "cyclin A, pT160", "cyclin A, pT160", False, "boltz2/cyclinA_pT160_450", 450),
        ("bioemu2_apo", "BioEmu2", "no cofactor", "no cofactor", False, "bioemu2/apo_450", 450),
        ("bioemu2_ATP", "BioEmu2", "ATP", "ATP", True, "bioemu2/ATP_450", 450),
        ("bioemu2_Mg", "BioEmu2", "Mg", r"Mg\textsuperscript{2+}", True, "bioemu2/Mg_450", 450),
        ("bioemu2_ATP_Mg", "BioEmu2", "ATP, Mg", r"ATP, Mg\textsuperscript{2+}", True, "bioemu2/ATP_Mg_450", 450),
        ("bioemu2_pT160", "BioEmu2", "pT160", "pT160", False, "bioemu2/pT160_450", 450),
        ("bioemu2_pT160_ATP_Mg", "BioEmu2", "pT160, ATP, Mg", r"pT160, ATP, Mg\textsuperscript{2+}", True, "bioemu2/pT160_ATP_Mg_450", 450),
        ("bioemu2_cyclinA", "BioEmu2", "cyclin A", "cyclin A", False, "bioemu2/cyclinA_450", 450),
        ("bioemu2_cyclinA_pT160", "BioEmu2", "cyclin A, pT160", "cyclin A, pT160", False, "bioemu2/cyclinA_pT160_450", 450),
        ("bioemu2_all_cofactors", "BioEmu2", "all four cofactors", "all four cofactors", True, "bioemu2/all_cofactors_450", 450),
    ]
    FIELDS = ("key", "model", "label", "tex", "has_ligand", "folder", "expected")

    def __init__(self, paths=None):
        self.paths = paths or ProjectPaths()
        self.rows = [dict(zip(self.FIELDS, r)) for r in self.RUNS]

    # ------------------------------------------------------------- the table
    def keys(self):
        """Keys of every registered run, in figure order."""
        return [r["key"] for r in self.rows]

    def get(self, key):
        """One row of the registry."""
        for r in self.rows:
            if r["key"] == key:
                return r
        raise KeyError(f"unknown run: {key}")

    def by_model(self, model):
        """Rows of one model, e.g. 'BioEmu2'."""
        return [r for r in self.rows if r["model"] == model]

    # -------------------------------------------------------------- on disk
    def has_table(self, key):
        """True when the scoring table of this run is in the repository."""
        return self.paths.table(key).exists()

    def scored(self):
        """Rows whose scoring table exists, which is what the figures need."""
        return [r for r in self.rows if self.has_table(r["key"])]

    def table(self, key):
        """Scores of one run as a dict of arrays."""
        from .kincore_features import KincoreFeatures
        return KincoreFeatures.read_csv(self.paths.table(key))

    def crystals(self):
        """Scores of the crystal reference set."""
        from .kincore_features import KincoreFeatures
        return KincoreFeatures.read_csv(self.paths.table("crystals"))

    def structures(self, key):
        """
        A `StructureSet` for the generated structures of a run.

        Needs the generated ensembles outside the repository (CDK2_RUNS).
        BioEmu2 runs are one .xtc with a topology; the other two models are
        folders of model files.
        """
        row = self.get(key)
        runs = self.paths.need_runs(f"the structures of {key}")
        folder = runs / row["folder"]
        xtc = folder / "samples.xtc"
        if xtc.exists():
            return StructureSet(xtc, top=folder / "top.pdb")
        if not folder.is_dir():
            raise FileNotFoundError(f"{folder} is not on this machine")
        return StructureSet(folder)

    def loops(self, key):
        """Path of the activation loops of a run, as shipped in structures/."""
        return self.paths.structures / f"loops_{key}.xtc"

    def __len__(self):
        return len(self.rows)

    def __iter__(self):
        return iter(self.rows)
