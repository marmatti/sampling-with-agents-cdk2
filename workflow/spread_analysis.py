"""
How much a model moves within one input.

The grid of panels shows where each run lands.  This asks a sharper question
about the same tables: how wide is a run?  If 450 structures of one input sit in
a band a few tenths of an angstrom across, then the model answered once and the
other 449 structures are that answer repeated; asking for more samples will not
produce a second arrangement.  If they spread over several angstrom, the model
is doing something closer to sampling.

The measure is the standard deviation of each KinCore coordinate over the
structures of a run, and the reference is the same number computed over the
crystal chains, which is what the spread of a real structural ensemble looks
like.  The comparison is blunt on purpose: it does not care where a run sits,
only how wide it is.

It is also the number that decides how a run may be quoted.  A mean plus or
minus a standard deviation suggests a distribution; where the standard deviation
is a fraction of an angstrom across hundreds of structures, that notation
flatters the model, and the honest statement is that it returned one structure.
"""

import numpy as np
import pandas as pd

from .paths import ProjectPaths
from .plot_style import PlotStyle
from .run_registry import RunRegistry


class SpreadAnalysis:
    """
    Spread of each KinCore coordinate within every run.

    Parameters
    ----------
    registry : RunRegistry, optional
    style : PlotStyle, optional

    Examples
    --------
        spread = SpreadAnalysis(style=PlotStyle(interactive=True))
        table = spread.table()
        spread.by_model(table)
        spread.plot(table)
    """

    COORDS = {"d_chelix": "Chelix K33–E51",
              "d_nt": "Loop N-end L124–R150",
              "d_ape10": "Loop C-end V163–L148"}
    MODEL_COLOURS = {"AlphaFold3": "#7A7A7A", "Boltz2": "#D4662E", "BioEmu2": "#2FB673"}

    def __init__(self, registry=None, style=None, paths=None):
        self.paths = paths or (registry.paths if registry else ProjectPaths())
        self.registry = registry or RunRegistry(self.paths)
        self.S = style or PlotStyle()

    def table(self, keys=None, include_crystals=True, out=None):
        """
        One row per run: the standard deviation and median of each coordinate.

        The crystal chains are added as a last row, labelled 'PDB', unless
        `include_crystals` is False.
        """
        sets = [(r["key"], r["model"], r["label"], self.registry.table(r["key"]))
                for r in self.registry
                if (keys is None or r["key"] in keys) and self.registry.has_table(r["key"])]
        if include_crystals and self.paths.table("crystals").exists():
            sets.append(("crystals", "PDB", "crystal chains", self.registry.crystals()))
        rows = []
        for key, model, label, d in sets:
            row = dict(run=key, model=model, input=label, n=len(d["d_chelix"]))
            for col, name in self.COORDS.items():
                v = np.asarray(d[col], float)
                row[f"sd {name}"] = round(float(np.nanstd(v, ddof=1)), 2)
                row[f"median {name}"] = round(float(np.nanmedian(v)), 2)
            rows.append(row)
        df = pd.DataFrame(rows)
        if out:
            df.to_csv(self.paths.data / out, index=False)
        return df

    def by_model(self, table):
        """The range of the per-run spread, for each model."""
        cols = [c for c in table if c.startswith("sd ")]
        g = table[table.model != "PDB"].groupby("model", sort=False)[cols]
        return pd.concat({"min": g.min(), "max": g.max()}, axis=1).round(2)

    def plot(self, table, save="fig_spread"):
        """
        One dot per run and coordinate, grouped by model, on a logarithmic axis.

        The dashed line is the spread of the crystal chains, so a model can be
        read against the experimental ensemble at a glance.
        """
        S = self.S
        cols = [c for c in table if c.startswith("sd ")]
        models = [m for m in ("AlphaFold3", "Boltz2", "BioEmu2") if m in set(table.model)]
        fig, axes = S.plt.subplots(1, len(cols), figsize=(S.TEXT_W, 2.3), sharey=True,
                                   constrained_layout=True)
        rng = np.random.default_rng(0)
        for ax, col in zip(np.atleast_1d(axes), cols):
            for i, m in enumerate(models):
                v = table.loc[table.model == m, col].to_numpy()
                ax.scatter(i + rng.uniform(-0.12, 0.12, len(v)), v, s=14,
                           c=self.MODEL_COLOURS.get(m, S.INK), edgecolors="white",
                           linewidths=0.3, zorder=3)
            if (table.model == "PDB").any():
                ref = float(table.loc[table.model == "PDB", col].iloc[0])
                ax.axhline(ref, ls=(0, (4, 3)), c=S.MUTED, lw=0.6)
                ax.text(len(models) - 0.5, ref * 1.08, "crystals", ha="right", va="bottom",
                        fontsize=6, color=S.MUTED)
            ax.set_yscale("log")
            ax.set_xticks(range(len(models)))
            ax.set_xticklabels(models)
            ax.set_xlim(-0.5, len(models) - 0.5)
            ax.set_title(col.replace("sd ", ""), fontsize=7)
        np.atleast_1d(axes)[0].set_ylabel("spread within a run (Å)")
        return S.save(fig, save, self.paths.figures if save else None)
