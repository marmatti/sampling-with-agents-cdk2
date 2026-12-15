"""
Generating structures with BioEmu2.

BioEmu2 is not a structure predictor but an emulator of the equilibrium
distribution, so one call returns many structures that are meant to be samples
from that distribution rather than repeated attempts at a single answer.  That
is exactly the property under test here: whether the samples of one input
spread over both arrangements of the activation loop, or settle on one.

Each run asks for 450 independent samples of one input, matching the number of
diffusion samples taken from Boltz2.  Inputs are BioEmu2 system YAML files with
the same 298-residue CDK2 sequence; the variants add ATP, Mg, a phosphorylated
Thr160 (TPO) and cyclin A in the same combinations used for the other models.

Two options exist only to fit a 10 GB GPU and are recorded in the metadata of
every run, since they change the input the model actually sees:

    msa_rows    cap on the depth of the alignment, query row kept first
    precision   bf16-mixed halves the memory the embedding needs, which is what
                makes the cyclin A complexes run at all

Completed batches are written to a `partial` folder, so a run that is stopped
can be restarted with the same call and continues where it left off.
"""

import json
import shutil
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")


class BioEmu2Sampler:
    """
    Sample an equilibrium ensemble of one input with BioEmu2.

    Parameters
    ----------
    model : str
        Checkpoint name, 'bioemu2-preview' as used throughout.
    msa_rows : int, optional
        Cap on alignment depth.
    precision : str, optional
        e.g. 'bf16-mixed'.

    Examples
    --------
        s = BioEmu2Sampler(msa_rows=512, precision="bf16-mixed")
        s.sample("inputs/bioemu2_cyclinA.yaml", "runs/bioemu2/cyclinA_450",
                 n=450, batch_size=5, seed=0)

    Needs the bioemu2 package and a GPU; the import happens inside the method
    so that the rest of this package can be used without either.
    """

    def __init__(self, model="bioemu2-preview", msa_rows=None, precision=None):
        self.model = model
        self.msa_rows = msa_rows
        self.precision = precision

    def sample(self, system_yaml, outdir, n=450, batch_size=5, seed=0, keep_partial=False):
        """
        Draw `n` samples and write them as top.pdb plus samples.xtc.

        Also writes sampling_meta.json with the settings, the wall-clock time
        and the physicality check of the ensemble, which is what later tells us
        whether a surprising result came from a broken structure.
        """
        from bioemu2 import EmuSession, System, load_model, check_physicality

        system_yaml = Path(system_yaml)
        outdir = Path(outdir)
        outdir.mkdir(parents=True, exist_ok=True)
        system = System.from_yaml(system_yaml)

        kw = {}
        if self.msa_rows:
            from bioemu2 import get_msa
            kw["msa"] = get_msa(system)[: int(self.msa_rows)]
        model_kw = {"precision": self.precision} if self.precision else {}
        emu = EmuSession(system, model=load_model(self.model, **model_kw),
                         mode="equilibrium", **kw)

        t0 = time.time()
        traj = emu.sample(num_samples=n, batch_size=batch_size, sampler="edm", seed=seed,
                          progress=False, partial_dir=outdir / "partial")
        seconds = time.time() - t0

        traj[0].save_pdb(str(outdir / "top.pdb"))
        traj.save_xtc(str(outdir / "samples.xtc"))
        report = check_physicality(traj, system=system)
        meta = dict(system=system_yaml.name, model=self.model,
                    precision=self.precision or "default",
                    msa_rows=self.msa_rows or "all", seed=seed, n=traj.n_frames,
                    batch_size=batch_size, seconds=round(seconds, 1),
                    physicality=str(report)[:600])
        json.dump(meta, open(outdir / "sampling_meta.json", "w"), indent=1)
        if not keep_partial:
            shutil.rmtree(outdir / "partial", ignore_errors=True)
        return meta

    @staticmethod
    def write_system(path, ligands=(), phospho=False, cyclin=False):
        """
        Write a BioEmu2 system YAML for CDK2 with the given cofactors.

        The sequences are the same ones Boltz2 is given, so the two models are
        asked about the same molecule.
        """
        from .boltz2_runner import Boltz2Runner
        path = Path(path)
        lines = ["entities:", "  - entity_type: protein", "    asym_ids: [A]",
                 f"    sequence: {Boltz2Runner.CDK2}"]
        if phospho:
            lines += ["    mods:", "      - res_id: 160", "        ccd_code: TPO"]
        else:
            lines.append("    mods: []")
        chain = ord("B")
        if cyclin:
            lines += ["  - entity_type: protein", f"    asym_ids: [{chr(chain)}]",
                      f"    sequence: {Boltz2Runner.CYCLIN_A}", "    mods: []"]
            chain += 1
        for ccd in ligands:
            lines += ["  - entity_type: ligand", f"    ccd_code: {ccd}",
                      f"    asym_ids: [{chr(chain)}]"]
            chain += 1
        lines.append("bonds: []")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("\n".join(lines) + "\n")
        return path

    @staticmethod
    def read_meta(outdir):
        """The sampling metadata of a finished run."""
        return json.load(open(Path(outdir) / "sampling_meta.json"))
