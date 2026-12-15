"""
The AlphaFold3 arm of the comparison.

AlphaFold3 was not run locally.  Its jobs were submitted through the AlphaFold
Server, which accepts a JSON job description, runs the model on Google's
infrastructure and returns a ZIP of predicted structures.  That has two
consequences the comparison has to live with:

    five structures per job.  The server returns five models, where the other
    two arms give 450, so every statement about the spread of AlphaFold3 rests
    on five points and is reported as such.

    templates are the server's choice.  The server uses its own template search,
    which for CDK2 finds crystal chains in both arrangements of the loop; the
    local Boltz2 runs were given no templates at all unless one was supplied on
    purpose.  That difference is the most likely reason the two predictors
    answer differently, and it is why a template control run exists.

This class writes the job file and reads the downloaded results back into the
layout the rest of the pipeline expects: one folder per job holding the
*_model_*.cif files, which `StructureSet` can then score like any other set.
"""

import json
import shutil
import zipfile
from pathlib import Path


class AlphaFoldServerJobs:
    """
    Build AlphaFold Server job descriptions and unpack what comes back.

    Examples
    --------
        jobs = AlphaFoldServerJobs()
        jobs.add("CDK2_apo")
        jobs.add("CDK2_pT160_cyclinA_ATP_Mg", phospho=True, cyclin=True,
                 ligands=["ATP", "MG"])
        jobs.write("inputs/alphafold_server_jobs.json")
        jobs.unpack("downloads/fold_cdk2_apo.zip", "runs/alphafold3/apo")

    Submitting and downloading are done by hand in the browser: the server has
    no public API, and its terms are a matter for whoever holds the account.
    """

    def __init__(self):
        self.jobs = []

    def add(self, name, phospho=False, cyclin=False, ligands=(), seeds=()):
        """
        Add one job: CDK2, optionally phosphorylated on Thr160, optionally with
        cyclin A, and any ligands as their own entities.
        """
        from .boltz2_runner import Boltz2Runner
        sequences = []
        chain = {"sequence": Boltz2Runner.CDK2, "count": 1}
        if phospho:
            chain["modifications"] = [{"ptmType": "CCD_TPO", "ptmPosition": 160}]
        sequences.append({"proteinChain": chain})
        if cyclin:
            sequences.append({"proteinChain": {"sequence": Boltz2Runner.CYCLIN_A, "count": 1}})
        for ccd in ligands:
            sequences.append({"ligand": {"ligand": f"CCD_{ccd}", "count": 1}})
        self.jobs.append({"name": name, "modelSeeds": list(seeds), "sequences": sequences,
                          "dialect": "alphafoldserver", "version": 1})
        return self.jobs[-1]

    def write(self, path):
        """Write the job file to upload to the server."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.jobs, indent=1) + "\n")
        return path

    @staticmethod
    def unpack(zip_path, outdir):
        """
        Unpack a downloaded result ZIP into `outdir`.

        The server names its files model_0.cif and so on; they are renamed to
        the *_model_*.cif pattern the rest of the pipeline looks for, and
        everything else in the archive (the confidence JSONs and the job
        summary) is kept beside them.
        """
        outdir = Path(outdir)
        outdir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zip_path) as z:
            z.extractall(outdir)
        n = 0
        for f in sorted(outdir.rglob("*.cif")):
            if "_model_" in f.name:
                n += 1
                continue
            stem = f.stem
            new = f.with_name(f"{stem}_model_{n}.cif" if "model" not in stem
                              else stem.replace("model", "_model_") + ".cif")
            shutil.move(str(f), str(new))
            n += 1
        return n

    @staticmethod
    def count(folder):
        """How many structures a downloaded job holds."""
        return len(list(Path(folder).rglob("*_model_*.cif")))
