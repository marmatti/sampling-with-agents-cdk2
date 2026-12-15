"""
Using BioEmu2 as a propagator.

The sampling runs ask the model for independent structures.  This one asks it a
different question: given a structure, what does the molecule look like a fixed
lag time later?  Chaining that call makes a time-ordered run, and several chains
started from the same structure explore in parallel.

    structure_0 --(1 us)--> structure_1 --(1 us)--> structure_2 --> ...

Eight chains of 1,000 steps at a lag time of 1 us were run from each starting
structure, so each chain covers a nominal millisecond.  The step number is
added to the seed, so no two steps and no two chains share a seed.

Two practical points are built in because they decide whether such a run
survives a day on a shared machine:

    checkpoints   the coordinates of every chain are saved every ten steps, so
                  rerunning the same call resumes from the last checkpoint
                  instead of starting again
    atom order    the starting structure must already be in the atom order of
                  the system, which `StartStructure` is for

What comes out is frames.npy with every chain and step, one .xtc per chain, and
a metadata file recording the lag time, the seed and the starting structure.
`TrajectoryAnalysis` reads those back.
"""

import json
import time
import warnings
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore")


class BioEmu2Trajectory:
    """
    Propagate CDK2 forward in time with BioEmu2, with checkpoints.

    Parameters
    ----------
    system_yaml : str or Path
        The same system file used for sampling, so the propagated molecule has
        the same cofactors.
    model : str
        Checkpoint name.

    Examples
    --------
        t = BioEmu2Trajectory("inputs/bioemu2_ATP_Mg.yaml")
        t.propagate("structures/x0_1HCK_A_ATP_Mg.pdb",
                    "runs/trajectories/ATP_Mg_1HCK_1us_x1000",
                    n_chains=4, lag_time_ns=1000, n_steps=1000, seed=0)

    Needs the bioemu2 package and a GPU.
    """

    def __init__(self, system_yaml, model="bioemu2-preview", checkpoint_every=10):
        self.system_yaml = Path(system_yaml)
        self.model = model
        self.checkpoint_every = checkpoint_every

    def propagate(self, start_pdb, outdir, n_chains=8, lag_time_ns=1000.0, n_steps=1000,
                  seed=0, report=print):
        """
        Run `n_chains` chains of `n_steps` steps and write the results.

        Resumes from outdir/frames.npy when that file is already there, which
        makes the call safe to repeat after an interruption.
        """
        import mdtraj as md
        from bioemu2 import EmuSession, System, load_model

        outdir = Path(outdir)
        outdir.mkdir(parents=True, exist_ok=True)
        system = System.from_yaml(self.system_yaml)
        x0 = md.load(str(start_pdb))[[0] * n_chains]
        if not (outdir / "top.pdb").exists():
            x0.save_pdb(str(outdir / "top.pdb"))

        checkpoint = outdir / "frames.npy"
        frames = list(np.load(checkpoint)) if checkpoint.exists() else [x0.xyz.copy()]
        emu = EmuSession(system, model=load_model(self.model), mode="equilibrium")
        current = md.Trajectory(frames[-1], x0.top)

        t0 = time.time()
        start = len(frames) - 1
        for step in range(start, n_steps):
            current = emu.propagate(current, lag_time_ns=lag_time_ns, batch_size=n_chains,
                                    seed=seed + step, progress=False)
            frames.append(current.xyz.copy())
            done = step + 1
            if done % self.checkpoint_every == 0 or done == n_steps:
                tmp = outdir / "frames_tmp.npy"
                np.save(tmp, np.array(frames))
                tmp.replace(checkpoint)
                rate = (time.time() - t0) / (done - start)
                report(f"step {done}/{n_steps}  {rate:.1f} s/step  "
                       f"about {rate * (n_steps - done) / 3600:.1f} h left")

        arr = np.array(frames)
        for i in range(n_chains):
            t = md.Trajectory(arr[:, i], x0.top,
                              time=np.arange(arr.shape[0]) * lag_time_ns * 1000.0)
            t.save_xtc(str(outdir / f"traj_{i:02d}.xtc"))
        meta = dict(system=str(self.system_yaml), x0=str(start_pdb), n_traj=n_chains,
                    lag_time_ns=lag_time_ns, n_steps=n_steps,
                    total_time_us=lag_time_ns * n_steps / 1000, seed=seed,
                    seconds_this_session=round(time.time() - t0, 1))
        json.dump(meta, open(outdir / "trajectory_meta.json", "w"), indent=1)
        return meta
