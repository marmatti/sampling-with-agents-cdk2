"""
The numbers quoted in the text.

Everything the write-up says about how many structures fall where is produced
here, from the same scoring tables the figures use, so that the prose and the
figures cannot drift apart.  Three tables are built:

    states      how many structures of each run are anchored, unanchored or in
                neither state, and the share of each
    criteria    the share of structures of each run that meet each individual
                KinCore criterion: C-helix in, salt bridge formed, loop N-end
                hydrogen bond, loop C-end in, Asp145 rotamer, and the full
                "Active" definition that requires all of them at once
    coordinates how many structures meet the two coordinates, the third
                coordinate at the C-terminal end of the loop, and all three

The criteria table is the one that explains the figures: a model can place the
C-helix correctly in almost every structure and still never produce an active
arrangement, because "Active" requires several things to be right together.

Each method returns a pandas DataFrame, and can write it as CSV.
"""

import numpy as np
import pandas as pd

from .paths import ProjectPaths
from .plot_style import PlotStyle
from .run_registry import RunRegistry


class SummaryTables:
    """
    Counts and percentages per run, from the scoring tables.

    Examples
    --------
        tables = SummaryTables()
        tables.states()
        tables.criteria(percent=True)
        tables.coordinates()
    """

    CRITERIA = [("chelix_in", "Chelix in"), ("saltbridge_in", "Salt bridge"),
                ("nt_in", "Loop N-end"), ("ct_in", "Loop C-end"),
                ("asp_rot_in", "Asp145 rotamer"), ("active", "Active")]

    def __init__(self, registry=None, paths=None):
        self.paths = paths or (registry.paths if registry else ProjectPaths())
        self.registry = registry or RunRegistry(self.paths)
        self.S = PlotStyle()

    def _rows(self, keys=None):
        for r in self.registry:
            if keys is not None and r["key"] not in keys:
                continue
            if self.registry.has_table(r["key"]):
                yield r, self.registry.table(r["key"])

    # ---------------------------------------------------------------- states
    def states(self, keys=None, out=None, include_crystals=True):
        """One row per run: the counts in each state and their share."""
        rows = []
        for r, d in self._rows(keys):
            reg = self.S.regions(d)
            rows.append(dict(run=r["key"], model=r["model"], input=r["label"], n=reg["n"],
                             anchored=reg["anchored"], neither=reg["neither"],
                             unanchored=reg["unanchored"],
                             anchored_pct=round(100 * reg["anchored"] / reg["n"], 1),
                             unanchored_pct=round(100 * reg["unanchored"] / reg["n"], 1)))
        if include_crystals and self.paths.table("crystals").exists():
            c = self.registry.crystals()
            reg = self.S.regions(c)
            rows.append(dict(run="crystals", model="Crystal chains", input="(PDB)", n=reg["n"],
                             anchored=reg["anchored"], neither=reg["neither"],
                             unanchored=reg["unanchored"],
                             anchored_pct=round(100 * reg["anchored"] / reg["n"], 1),
                             unanchored_pct=round(100 * reg["unanchored"] / reg["n"], 1)))
        df = pd.DataFrame(rows)
        if out:
            df.to_csv(self.paths.data / out, index=False)
        return df

    # -------------------------------------------------------------- criteria
    def criteria(self, keys=None, out=None, percent=True, include_crystals=True):
        """
        Share (or count) of structures meeting each KinCore criterion, per run.

        This is the table printed in the paper section.
        """
        rows = []
        sets = list(self._rows(keys))
        if include_crystals and self.paths.table("crystals").exists():
            sets.append(({"key": "crystals", "model": "Crystal chains", "label": "(PDB)"},
                         self.registry.crystals()))
        for r, d in sets:
            row = dict(model=r["model"], input=r["label"], n=len(d["name"]))
            for col, label in self.CRITERIA:
                v = np.nanmean(d[col]) if col in d else np.nan
                row[label] = round(100 * v, 0) if percent else int(np.nansum(d[col]))
            rows.append(row)
        df = pd.DataFrame(rows)
        if out:
            df.to_csv(self.paths.data / out, index=False)
        return df

    # ----------------------------------------------------------- coordinates
    def coordinates(self, keys=None, out=None, include_crystals=True):
        """
        Counts on the two coordinates, on the third one, and on all three.

        The third coordinate is V163(CB)-L148(CA) at the C-terminal end of the
        loop, inside at 8 A or less; it is the one a reader of the draft asked
        for, and it is what separates a loop that is anchored at both ends from
        one anchored only at the N-terminal end.
        """
        rows = []
        sets = list(self._rows(keys))
        if include_crystals and self.paths.table("crystals").exists():
            sets.append(({"key": "crystals", "model": "Crystal chains", "label": "(PDB)"},
                         self.registry.crystals()))
        for r, d in sets:
            ch = np.asarray(d["d_chelix"], float) <= PlotStyle.CHELIX_CUT
            nt = np.asarray(d["d_nt"], float) <= PlotStyle.NT_CUT
            ct = np.asarray(d["d_ape10"], float) <= 8.0
            rows.append(dict(set=f"{r['model']}, {r['label']}", n=len(ch),
                             two_coordinates_in=int((ch & nt).sum()),
                             loop_C_end_in=int(ct.sum()),
                             all_three_in=int((ch & nt & ct).sum())))
        df = pd.DataFrame(rows)
        if out:
            df.to_csv(self.paths.data / out, index=False)
        return df

    # ------------------------------------------------------------- one line
    def describe(self, key):
        """A one-line summary of a run, for printing in a notebook."""
        d = self.registry.table(key)
        reg = self.S.regions(d)
        x = np.asarray(d["d_chelix"], float)
        return (f"{key}: {reg['n']} structures, "
                f"{reg['anchored']} anchored, {reg['unanchored']} unanchored, "
                f"{reg['neither']} neither; Chelix distance "
                f"{np.nanmean(x):.2f} +/- {np.nanstd(x):.2f} A")
