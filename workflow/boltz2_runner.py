"""
Generating structures with Boltz2.

Boltz2 is a structure predictor with a diffusion head, so asking it for many
diffusion samples is the natural way to ask it for an ensemble.  Each run here
is 18 seeds of 25 diffusion samples, which gives 450 structures per input and
matches the number taken from BioEmu2, so that the two models are compared on
equal numbers.

Two settings deserve explanation, because both were forced by the hardware and
both change what the model sees:

    --max_msa_seqs 1024   the alignment is capped so the pair representation
                          fits in 10 GB of GPU memory
    --no_kernels          the cuEquivariance kernels are off, since they are
                          not available in this installation

Inputs are written as Boltz YAML.  The protein chain always carries the same
298-residue CDK2 sequence and the alignment computed once from the ColabFold
MMseqs2 server; what changes between runs is which cofactors are present, and
whether Thr160 is phosphorylated, which is expressed as the modified residue
TPO.  A complex with cyclin A adds a second protein chain with its own
alignment.  One control run also supplies a crystal chain as a structural
template, to test whether a template moves the model off the single answer it
otherwise gives.

Running a seed again is cheap to skip: a seed whose folder already holds its 25
structures is left alone, so an interrupted run resumes by rerunning it.
"""

import subprocess
from pathlib import Path


class Boltz2Runner:
    """
    Write Boltz2 inputs and run them seed by seed.

    Parameters
    ----------
    boltz : str
        The boltz executable.
    msa : str or Path
        The CDK2 alignment CSV used for chain A of every input.
    seeds, samples : int
        18 x 25 by default, so 450 structures per run.
    max_msa_seqs, parallel_samples : int
        Memory settings; lower `parallel_samples` for a two-chain complex.

    Examples
    --------
        r = Boltz2Runner(msa="inputs/cdk2_colabfold_msa.csv")
        r.write_input("inputs/cdk2_ATP_Mg.yaml", ligands=["ATP", "MG"])
        r.run("inputs/cdk2_ATP_Mg.yaml", "runs/boltz2/ATP_Mg_450")
    """

    CDK2 = ("MENFQKVEKIGEGTYGVVYKARNKLTGEVVALKKIRLDTETEGVPSTAIREISLLKELNHPNIVKLLDVIHTENKLYLVFE"
            "FLHQDLKKFMDASALTGIPLPLIKSYLFQLLQGLAFCHSHRVLHRDLKPQNLLINTEGAIKLADFGLARAFGVPVRTYTHE"
            "VVTLWYRAPEILLGCKYYSTAVDIWSLGCIFAEMVTRRALFPGDSEIDQLFRIFRTLGTPDEVVWPGVTSMPDYKPSFPKW"
            "ARQDFSKVVPPLDEDGRSLLSQMLHYDPNKRISAKAALAHPFFQDVTKPVPHLRL")
    CYCLIN_A = ("VPDYHEDIHTYLREMEVKCKPKVGYMKKQPDITNSMRAILVDWLVEVGEEYKLQNETLHLAVNYIDRFLSSMSVLRGK"
                "LQLVGTAAMLLASKFEEIYPPEVAEFVYITDDTYTKKQVLRMEHLVLKVLTFDLAAPTVNQFLTQYFLHQQPANCKVE"
                "SLAMFLGELSLIDADPYLKYLPSVIAGAAFHLALYTVTGQSWPESLIRKTGYTLESLKPCLMDLHQTYLKAPQHAQQS"
                "IREKYKNSKYHGVSLLNPPETLNL")

    def __init__(self, boltz="boltz", msa=None, cyclin_msa=None, seeds=18, samples=25,
                 max_msa_seqs=1024, parallel_samples=5, no_kernels=True):
        self.boltz = str(boltz)
        self.msa = str(msa) if msa else None
        self.cyclin_msa = str(cyclin_msa) if cyclin_msa else None
        self.seeds = seeds
        self.samples = samples
        self.max_msa_seqs = max_msa_seqs
        self.parallel_samples = parallel_samples
        self.no_kernels = no_kernels

    # ---------------------------------------------------------------- input
    def write_input(self, path, ligands=(), phospho=False, cyclin=False, template=None,
                    template_chain="A"):
        """
        Write one Boltz YAML input.

        Parameters
        ----------
        ligands : sequence of str
            CCD codes to add as their own chains, e.g. ("ATP", "MG").
        phospho : bool
            Phosphorylate Thr160, as the modified residue TPO.
        cyclin : bool
            Add cyclin A as a second protein chain.
        template : str or Path, optional
            A crystal chain to supply as a structural template.
        """
        path = Path(path)
        lines = ["version: 1", "sequences:", "  - protein:", "      id: A",
                 f"      sequence: {self.CDK2}"]
        if self.msa:
            lines.append(f"      msa: {self.msa}")
        if phospho:
            lines += ["      modifications:", "        - position: 160", "          ccd: TPO"]
        chain = ord("B")
        if cyclin:
            lines += ["  - protein:", f"      id: {chr(chain)}",
                      f"      sequence: {self.CYCLIN_A}",
                      f"      msa: {self.cyclin_msa or 'empty'}"]
            chain += 1
        for ccd in ligands:
            lines += ["  - ligand:", f"      id: {chr(chain)}", f"      ccd: {ccd}"]
            chain += 1
        if template:
            lines += ["templates:", f"  - pdb: {template}", f"    chain_id: {template_chain}"]
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("\n".join(lines) + "\n")
        return path

    # ------------------------------------------------------------------ run
    def seed_folder(self, outdir, seed):
        """Where the structures of one seed go."""
        return Path(outdir) / f"seed_{seed:02d}"

    def count(self, outdir):
        """How many structures a run has produced so far."""
        return len(list(Path(outdir).glob("**/*_model_*.pdb")))

    def command(self, yaml_input, outdir, seed):
        """The command line for one seed, as a list."""
        cmd = [self.boltz, "predict", str(yaml_input),
               "--out_dir", str(self.seed_folder(outdir, seed)),
               "--max_msa_seqs", str(self.max_msa_seqs),
               "--diffusion_samples", str(self.samples),
               "--max_parallel_samples", str(self.parallel_samples),
               "--seed", str(seed), "--output_format", "pdb", "--override"]
        if self.no_kernels:
            cmd.insert(3, "--no_kernels")
        return cmd

    def run(self, yaml_input, outdir, gpu=None, log=None, seeds=None):
        """
        Run every seed that is not already complete.

        Returns the number of structures in the run afterwards.  `gpu` sets
        CUDA_VISIBLE_DEVICES for the child process; `log` appends the output of
        every seed to one file.
        """
        import os
        outdir = Path(outdir)
        outdir.mkdir(parents=True, exist_ok=True)
        env = dict(os.environ)
        if gpu is not None:
            env["CUDA_VISIBLE_DEVICES"] = str(gpu)
        for seed in (seeds if seeds is not None else range(self.seeds)):
            folder = self.seed_folder(outdir, seed)
            if len(list(folder.glob("**/*_model_*.pdb"))) >= self.samples:
                continue
            if log:
                with open(log, "a") as fh:
                    subprocess.run(self.command(yaml_input, outdir, seed), env=env,
                                   stdout=fh, stderr=fh, check=False)
            else:
                subprocess.run(self.command(yaml_input, outdir, seed), env=env, check=False)
        return self.count(outdir)
