"""
The time-ordered runs.

Sampling independent structures tells you which arrangements a model can
produce, but not whether it can move between them.  For that the model is used
as a propagator instead: starting from one crystal structure, each step asks
for a structure a fixed lag time later, and the output of one step is the input
of the next.  Eight such chains were run in parallel, 1,000 steps of 1 us each,
so every chain covers a millisecond of nominal time and the eight together
cover eight.

Two starting points were used, chosen from opposite corners of the crystal map:

    1FIN chain A    anchored, with cyclin A removed and no cofactors
    1HCK chain A    unanchored, with its own ATP and Mg, the loop residues
                    37-40 that the crystal lacks rebuilt by homology

This class reads the coordinate checkpoint of such a run, measures the three
KinCore coordinates along every chain, says which state each frame is in, and
draws the figure of the traces.  It also reports the integrated autocorrelation
time of each coordinate, which is the honest way to say how much of that
nominal millisecond is independent sampling: a trace that wanders slowly has
far fewer effective samples than it has frames.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import mdtraj as md

from .kincore_features import KincoreFeatures
from .paths import ProjectPaths
from .plot_style import PlotStyle


class TrajectoryAnalysis:
    """
    Coordinates, states and figures along a set of time-ordered runs.

    Parameters
    ----------
    folder : str or Path
        A trajectory folder holding frames.npy, top.pdb and, once the run has
        finished, trajectory_meta.json.
    style : PlotStyle, optional

    Examples
    --------
        traj = TrajectoryAnalysis(paths.runs / "trajectories/apo_1FIN_1us_x1000")
        traj.summary()
        traj.figure(title="8 runs from 1FIN, no cofactor, lag time 1 us")
    """

    COORDS = ("d_chelix", "d_nt", "d_ape10")
    LABELS = ("Chelix distance (Å)", "Loop N-end H-bond (Å)", "Loop C-end V163–L148 (Å)")

    def __init__(self, folder, style=None, paths=None, lag_time_ns=None):
        self.folder = Path(folder)
        self.paths = paths or ProjectPaths()
        self.S = style or PlotStyle()
        self.plt = self.S.plt
        meta_file = self.folder / "trajectory_meta.json"
        self.meta = json.load(open(meta_file)) if meta_file.exists() else {}
        self.finished = bool(self.meta)
        self.lag_time_ns = lag_time_ns or self.meta.get("lag_time_ns", 1000.0)
        self._coords = None

    # ----------------------------------------------------------- from a table
    @classmethod
    def from_table(cls, csv_path, lag_time_ns=1000.0, style=None, paths=None,
                   columns=("chelix_A", "ntloop_A", "ctloop_A"), chain="traj"):
        """
        Build the analysis from a table of coordinates instead of the frames.

        The frames of a 1,000-step run of eight chains are hundreds of
        megabytes, too large to keep in a repository, so the coordinates
        measured from them are stored as a table and the figure is drawn from
        that.  The table has one row per (chain, step).
        """
        import pandas as pd

        df = pd.read_csv(csv_path)
        chains = sorted(df[chain].unique())
        C = np.array([df[df[chain] == c][list(columns)].to_numpy() for c in chains])
        self = cls.__new__(cls)
        self.folder = Path(csv_path)
        self.paths = paths or ProjectPaths()
        self.S = style or PlotStyle()
        self.plt = self.S.plt
        self.meta = {"lag_time_ns": lag_time_ns, "source": str(csv_path)}
        self.finished = True
        self.lag_time_ns = lag_time_ns
        self._coords = C
        return self

    # --------------------------------------------------------------- frames
    def frames(self):
        """The checkpointed coordinates as (steps, chains, atoms, 3) in nanometres."""
        f = self.folder / "frames.npy"
        if not f.exists():
            raise FileNotFoundError(f"no frames.npy in {self.folder}")
        return np.load(f)

    def coordinates(self):
        """
        The three coordinates along every chain, as (chains, steps, 3) in angstrom.

        Measured with the same `KincoreFeatures` used for the independent
        structures, so the numbers are directly comparable.
        """
        if self._coords is None:
            arr = self.frames()
            top = md.load(str(self.folder / "top.pdb")).top
            K = KincoreFeatures()
            per_chain = []
            for i in range(arr.shape[1]):
                f = K.features(md.Trajectory(arr[:, i], top))
                per_chain.append(np.stack([f[c] for c in self.COORDS], axis=1))
            self._coords = np.array(per_chain)
        return self._coords

    def time_axis(self, unit=None):
        """Time of each step, and the unit it is in ('us' or 'ms')."""
        n = self.coordinates().shape[1]
        total_ns = self.lag_time_ns * (n - 1)
        unit = unit or ("us" if total_ns < 5e4 else "ms")
        scale = 1e-3 if unit == "us" else 1e-6
        return np.arange(n) * self.lag_time_ns * scale, unit

    # --------------------------------------------------------------- states
    def states(self):
        """'anchored', 'unanchored' or 'neither' for every frame, as (chains, steps)."""
        C = self.coordinates()
        anchored = (C[..., 0] <= self.S.CHELIX_CUT) & (C[..., 1] <= self.S.NT_CUT)
        unanchored = (C[..., 0] > self.S.CHELIX_CUT) & (C[..., 1] > self.S.NT_CUT)
        out = np.full(C.shape[:2], "neither", dtype=object)
        out[anchored] = "anchored"
        out[unanchored] = "unanchored"
        return out

    def summary(self, out=None):
        """
        One row per chain: frames in each state, how often the state changes,
        and the state it ends in.  The last row is all chains together.
        """
        C = self.coordinates()
        st = self.states()
        all_three = ((C[..., 0] <= self.S.CHELIX_CUT) & (C[..., 1] <= self.S.NT_CUT)
                     & (C[..., 2] <= KincoreFeatures.CT_CUT))
        rows = []
        for i in range(C.shape[0]):
            s = st[i, 1:]
            rows.append(dict(chain=i, frames=len(s),
                             anchored=int((s == "anchored").sum()),
                             neither=int((s == "neither").sum()),
                             unanchored=int((s == "unanchored").sum()),
                             all_three_in=int(all_three[i, 1:].sum()),
                             state_changes=int((s[1:] != s[:-1]).sum()),
                             final_state=st[i, -1]))
        s = st[:, 1:]
        rows.append(dict(chain="all", frames=s.size,
                         anchored=int((s == "anchored").sum()),
                         neither=int((s == "neither").sum()),
                         unanchored=int((s == "unanchored").sum()),
                         all_three_in=int(all_three[:, 1:].sum()),
                         state_changes=int((s[:, 1:] != s[:, :-1]).sum()),
                         final_state=""))
        df = pd.DataFrame(rows)
        if out:
            df.to_csv(self.paths.data / out, index=False)
        return df

    def autocorrelation_times(self, max_lag=200):
        """
        Integrated autocorrelation time of each coordinate, in steps, per chain.

        Multiply by the lag time to read it as physical time.  A value close to
        the number of steps means the chain has barely decorrelated, however
        long the nominal time is.
        """
        C = self.coordinates()
        out = {}
        for j, name in enumerate(("chelix", "loop_N_end", "loop_C_end")):
            taus = []
            for i in range(C.shape[0]):
                x = C[i, :, j] - C[i, :, j].mean()
                ac = np.correlate(x, x, "full")[len(x) - 1:] / (x.var() * np.arange(len(x), 0, -1))
                z = np.where(ac < 0)[0]
                taus.append(1 + 2 * ac[1:(z[0] if len(z) else max_lag)].sum())
            out[name] = np.round(taus, 1)
        return pd.DataFrame(out, index=[f"chain {i}" for i in range(C.shape[0])])

    # --------------------------------------------------------------- figure
    def state_bar(self, ax, fontsize=6, numbers=True):
        """One horizontal bar with the share of frames in each state."""
        st = self.states().ravel()
        counts = {k: int((st == k).sum()) for k in ("anchored", "neither", "unanchored")}
        n = sum(counts.values())
        x0 = 0.0
        for key, col in (("anchored", self.S.ANCHORED), ("neither", self.S.NEITHER),
                         ("unanchored", self.S.UNANCHORED)):
            if not counts[key]:
                continue
            w = 100 * counts[key] / n
            ax.barh(0, w, left=x0, height=1.0, color=col, edgecolor="white", linewidth=0.6)
            if numbers and w >= 12.5:
                ax.text(x0 + w / 2, 0, str(counts[key]), ha="center", va="center",
                        fontsize=fontsize, color="white")
            x0 += w
        ax.set_xlim(0, 100)
        ax.set_ylim(-0.5, 0.5)
        ax.set_axis_off()
        return counts, n

    def figure(self, title=None, save="fig_traj"):
        """
        The figure of the runs: a bar of the states, then the two coordinates
        against time, every chain in grey and their mean in black.
        """
        S = self.S
        C = self.coordinates()
        t, unit = self.time_axis()
        fig = self.plt.figure(figsize=(S.COL_W, 3.6), constrained_layout=True)
        gs = fig.add_gridspec(3, 1, height_ratios=[0.085, 1, 1])
        axb = fig.add_subplot(gs[0])
        a1 = fig.add_subplot(gs[1])
        a2 = fig.add_subplot(gs[2], sharex=a1)
        counts, n = self.state_bar(axb)
        if title is None:
            title = (f"{C.shape[0]} runs, lag time "
                     f"{self.lag_time_ns:g} ns")
        axb.set_title(title + ("" if self.finished else " (in progress)"), fontsize=6.8)
        S.panel_letter(axb, 0)
        axb.set_xlim(0, 100 / 0.66)
        axb.text(102.5, 0, f"n = {n} frames", ha="left", va="center", fontsize=6, color=S.INK)
        for k, (ax, y, cut, lab) in enumerate(zip((a1, a2), (C[..., 0], C[..., 1]),
                                                 (S.CHELIX_CUT, S.NT_CUT), self.LABELS[:2])):
            for row in y:
                ax.plot(t, row, c=S.NEITHER, lw=0.4, alpha=0.3)
            ax.plot(t, y.mean(0), c=S.INK, lw=1.2)
            ax.axhline(cut, ls=(0, (4, 3)), c=S.MUTED, lw=0.6)
            ax.set_ylabel(lab)
            S.panel_letter(ax, k + 1)
        a1.tick_params(labelbottom=True)
        unit_label = "µs" if unit == "us" else "ms"
        a2.set_xlabel(f"Time ({unit_label})")
        a1.set_ylim(6.5, 22.0)
        a2.set_ylim(2.0, 12.5)
        hs = [self.plt.Rectangle((0, 0), 1, 1, fc=col, ec="white", label=lab)
              for key, lab, col in (("anchored", "anchored", S.ANCHORED),
                                    ("neither", "neither state", S.NEITHER),
                                    ("unanchored", "unanchored", S.UNANCHORED)) if counts[key]]
        axb.legend(handles=hs, loc="upper center", bbox_to_anchor=(0.33, -0.25), ncol=3,
                   frameon=False, handlelength=1.0, handleheight=0.8, columnspacing=0.9,
                   handletextpad=0.4, fontsize=6, borderaxespad=0)
        hl = [self.plt.Line2D([], [], c=S.NEITHER, lw=0.5, alpha=0.4, label="single runs"),
              self.plt.Line2D([], [], c=S.INK, lw=1.2, label="mean")]
        a1.legend(handles=hl, loc="upper center", bbox_to_anchor=(0.6, 1.0), ncol=2,
                  frameon=False, handlelength=1.4, columnspacing=1.2, handletextpad=0.4,
                  fontsize=6, borderaxespad=0.2)
        return S.save(fig, save, self.paths.figures if save else None)

    def scores_to_csv(self, out):
        """Write the coordinates of every frame, one row per (chain, step)."""
        C = self.coordinates()
        t, unit = self.time_axis()
        st = self.states()
        rows = []
        for i in range(C.shape[0]):
            for s in range(C.shape[1]):
                rows.append(dict(chain=i, step=s, time=t[s], time_unit=unit,
                                 chelix=round(float(C[i, s, 0]), 3),
                                 loop_N_end=round(float(C[i, s, 1]), 3),
                                 loop_C_end=round(float(C[i, s, 2]), 3),
                                 state=st[i, s]))
        df = pd.DataFrame(rows)
        df.to_csv(Path(out), index=False)
        return df
