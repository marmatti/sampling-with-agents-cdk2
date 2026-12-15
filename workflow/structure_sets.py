"""
Reading the structure sets that have to be scored.

Four kinds of set appear in this project and they arrive in four different
shapes on disk:

    crystal chains      one PDB file per chain, PDB numbering kept
    AlphaFold3          *_model_*.cif downloaded from the AlphaFold Server
    Boltz2              *_model_*.pdb, one folder per seed
    BioEmu2             a single samples.xtc with its top.pdb, or, while a run
                        is still going, a folder of partial .npy batches

`StructureSet` hides those differences: whatever the source, it yields
(name, mdtraj trajectory) pairs that `KincoreFeatures` can score directly.
Names are kept informative, because the Boltz2 runs repeat sample numbers
across seeds and the seed has to stay in the name to keep them apart.
"""

import glob
import warnings
from pathlib import Path

import numpy as np
import mdtraj as md

warnings.filterwarnings("ignore")


class StructureSet:
    """
    An iterable set of structures to score.

    Parameters
    ----------
    source : str or Path
        A folder of model files, an .xtc file, or a folder of .npy batches.
    top : str or Path, optional
        Topology, needed for .xtc and .npy sources.
    kind : str, optional
        'models', 'xtc', 'npy' or 'crystals'.  Guessed from `source` when not
        given.

    Examples
    --------
        for name, t in StructureSet("runs450/boltz2/apo_450"):
            ...
        StructureSet(xtc, top=top).scored(KincoreFeatures(), "data/bioemu2_apo.csv")
    """

    def __init__(self, source, top=None, kind=None):
        self.source = str(source)
        self.top = str(top) if top else None
        self.kind = kind or self._guess()

    def _guess(self):
        if self.source.endswith(".xtc"):
            return "xtc"
        if glob.glob(self.source + "/*.npy"):
            return "npy"
        return "models"

    # ------------------------------------------------------------- iteration
    def model_files(self):
        """Every generated structure file under the source folder, sorted."""
        return sorted(glob.glob(self.source + "/**/*_model_*.pdb", recursive=True)
                      + glob.glob(self.source + "/**/*_model_*.cif", recursive=True))

    def __iter__(self):
        if self.kind == "xtc":
            yield "frame", md.load(self.source, top=self.top)
        elif self.kind == "npy":
            xyz = np.concatenate([np.load(f) for f in sorted(glob.glob(self.source + "/*.npy"))]) / 10
            yield "frame", md.Trajectory(xyz, md.load(self.top).top)
        else:
            for p in self.model_files():
                # Boltz2 writes one folder per seed and restarts the sample
                # numbering inside each, so the seed goes into the name.
                name = Path(p).stem + ("_" + Path(p).parts[-5] if "seed_" in p else "")
                yield name, md.load(p)

    def __len__(self):
        if self.kind == "models":
            return len(self.model_files())
        return sum(t.n_frames for _, t in self)

    def first(self):
        """The first structure of the set, as a one-frame trajectory."""
        if self.kind == "xtc":
            return md.load_frame(self.source, 0, top=self.top)
        if self.kind == "npy":
            xyz = np.load(sorted(glob.glob(self.source + "/*.npy"))[0])[:1] / 10
            return md.Trajectory(xyz, md.load(self.top).top)
        return md.load(self.model_files()[0])

    def scored(self, features, out, renumber=True):
        """Score the whole set with a `KincoreFeatures` and write it to `out`."""
        return features.write_csv(out, self, renumber=renumber)

    # -------------------------------------------------------------- crystals
    @classmethod
    def crystals(cls, folder, names=None):
        """
        A set of crystal chains: one PDB per chain, numbering left alone.

        `folder` holds files called e.g. 1FIN_A.pdb.  `names` restricts the set
        to a list of chain names; without it every PDB in the folder is used.
        Score these with renumber=False.
        """
        folder = Path(folder)
        if names is None:
            files = sorted(folder.glob("[0-9]*.pdb"))
        else:
            files = [folder / (n.replace("_reconstructed", "") + ".pdb") for n in sorted(set(names))]
        s = cls.__new__(cls)
        s.source = str(folder)
        s.top = None
        s.kind = "crystals"
        s._files = [f for f in files if f.exists()]
        s.__class__ = _CrystalSet
        return s


class _CrystalSet(StructureSet):
    """A `StructureSet` of individual crystal chain files (see StructureSet.crystals)."""

    def __iter__(self):
        for f in self._files:
            yield f.stem, md.load(str(f))

    def __len__(self):
        return len(self._files)

    def first(self):
        return md.load(str(self._files[0]))

    def scored(self, features, out, renumber=False):
        return features.write_csv(out, self, renumber=renumber)
