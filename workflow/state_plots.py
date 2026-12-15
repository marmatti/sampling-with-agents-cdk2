"""
The data figures of the project.

Three figures carry the argument, and all three are built from the scoring
tables in `data/`, so they can be redrawn without a GPU and without the
generated ensembles:

1. The crystal map.  Every scored crystal chain of CDK2 on the two
   coordinates.  It shows that the two states are genuinely populated in the
   PDB and it fixes the target the models are judged against.

2. The grid of runs.  One panel per (model, input), the generated structures
   on the same two axes, with the crystal chains as a light background.  Read
   across the grid, it shows which model moves when the input changes and
   which one answers the same thing every time.

3. The bar chart of states.  The share of structures in each state, one row
   per run, grouped by model.  This is the compressed version of the grid and
   the one that makes the comparison between models immediate.

A fourth figure, the trajectory figure, belongs to the time-ordered runs and
lives in `TrajectoryAnalysis`, because it needs the frames rather than the
tables.

The ray-traced pictures of the activation loops that accompany the grid in the
paper are made separately with a molecular viewer; they are not produced here.
"""

import numpy as np

from .paths import ProjectPaths
from .plot_style import PlotStyle
from .run_registry import RunRegistry


class StatePlots:
    """
    Draw the data figures from the scoring tables.

    Parameters
    ----------
    registry : RunRegistry, optional
    style : PlotStyle, optional
        Pass `PlotStyle(interactive=True)` in a notebook so the figures appear
        under the cell.

    Examples
    --------
        plots = StatePlots(style=PlotStyle(interactive=True))
        plots.crystal_map()
        plots.run_grid()
        plots.state_bars()
    """

    def __init__(self, registry=None, style=None, paths=None):
        self.paths = paths or (registry.paths if registry else ProjectPaths())
        self.registry = registry or RunRegistry(self.paths)
        self.S = style or PlotStyle()
        self.plt = self.S.plt

    # ------------------------------------------------------------ figure 1
    def crystal_map(self, save="fig_crystals", highlight=(("1FIN_A", "1FIN", 1.3, 0.9),
                                                          ("1HCK_A", "1HCK", -2.6, -1.3))):
        """
        The crystal chains on the two coordinates, with a few chains named.

        The two chains highlighted by default are the ones used later as
        starting structures for the time-ordered runs: 1FIN chain A, anchored,
        and 1HCK chain A, unanchored.
        """
        S = self.S
        c = self.registry.crystals()
        fig, ax = S.figure(width="column", height=2.85)
        S.coord_axes(ax)
        S.crystals(ax, c, s=9, label=True)
        fig.legend(loc="outside upper center", ncol=2, fontsize=6.3, handletextpad=0.3,
                   columnspacing=1.2, labelspacing=0.35, markerscale=1.3)
        names = list(c["name"])
        for name, lab, dx, dy in highlight:
            if name not in names:
                continue
            i = names.index(name)
            x, y = c["d_chelix"][i], c["d_nt"][i]
            ax.scatter([x], [y], s=30, facecolors="none", edgecolors=S.INK, lw=0.7, zorder=5)
            ax.annotate(lab, (x, y), xytext=(x + dx, y + dy), fontsize=6.5,
                        arrowprops=dict(arrowstyle="-", lw=0.5, color=S.INK, shrinkA=0, shrinkB=3))
        ax.text(9.9, 12.3, "Chelix in", ha="right", va="top", fontsize=6, color=S.MUTED)
        ax.text(19.4, 3.5, "H-bond formed", ha="right", va="top", fontsize=6, color=S.MUTED)
        return S.save(fig, save, self.paths.figures if save else None)

    # ------------------------------------------------------------ figure 2
    def run_grid(self, keys=None, ncol=4, save="fig_runs"):
        """
        One panel per run: its structures on the two coordinates.

        Only runs whose scoring table is present are drawn, so the grid grows
        as runs are added.  The crystal chains are drawn behind every panel as
        light tints, which is what makes the panels comparable.
        """
        S = self.S
        c = self.registry.crystals()
        rows = [r for r in self.registry if (keys is None or r["key"] in keys)
                and self.registry.has_table(r["key"])]
        if not rows:
            raise FileNotFoundError("no scoring tables found in " + str(self.paths.data))
        nrow = int(np.ceil(len(rows) / ncol))
        side = (S.TEXT_W - 0.6) / ncol
        fig, axes = self.plt.subplots(nrow, ncol, figsize=(S.TEXT_W, nrow * (side + 0.30) + 0.45),
                                      sharex=True, sharey=True, constrained_layout=True,
                                      squeeze=False)
        counts = []
        for k, r in enumerate(rows):
            ax = axes[k // ncol][k % ncol]
            d = self.registry.table(r["key"])
            S.coord_axes(ax, xlabel=False, ylabel=False)
            S.crystals(ax, c, s=3, background=True)
            S.generated(ax, d)
            ax.set_box_aspect(1)
            ax.set_title(f"{r['model']}, {r['label']}", fontsize=7)
            S.panel_letter(ax, k)
            reg = S.regions(d)
            S.note(ax, f"n = {reg['n']}")
            counts.append(dict(run=r["key"], model=r["model"], input=r["label"], **reg))
        for k in range(len(rows), nrow * ncol):
            axes[k // ncol][k % ncol].set_axis_off()
        fig.supxlabel(S.XLAB, fontsize=7)
        fig.supylabel(S.YLAB, fontsize=7)
        S.state_legend(fig, crystal_table=c)
        self.counts = counts
        return S.save(fig, save, self.paths.figures if save else None)

    # ------------------------------------------------------------ figure 3
    def state_bars(self, keys=None, save="fig_states"):
        """
        Share of structures in each state, one row per run, grouped by model.

        The number at the right of each row is the number of structures the
        row is based on, which differs between the models by design: five from
        the AlphaFold Server against 450 from each of the other two.
        """
        S = self.S
        rows = [r for r in self.registry if (keys is None or r["key"] in keys)
                and self.registry.has_table(r["key"])]
        groups, data = [], []
        for r in rows:
            reg = S.regions(self.registry.table(r["key"]))
            data.append((r["model"], r["label"], reg))
            if r["model"] not in groups:
                groups.append(r["model"])
        y, pos, heads, last = 0.0, [], [], None
        for model, _, _ in data:
            if model != last:
                y += 1.5 if last else 1.0
                heads.append((y - 1.0, model))
                last = model
            pos.append(y)
            y += 1.0
        height = 0.155 * y + 0.93
        left = 0.475
        fig, ax = self.plt.subplots(figsize=(S.COL_W, height))
        fig.subplots_adjust(left=left, right=0.895, top=1 - 0.50 / height, bottom=0.33 / height)
        tr = ax.get_yaxis_transform()
        cats = [("anchored", "anchored", S.ANCHORED),
                ("neither", "neither state", S.NEITHER),
                ("unanchored", "unanchored", S.UNANCHORED)]
        for yy, (_, label, reg) in zip(pos, data):
            x0 = 0.0
            for key, _, col in cats:
                v = reg[key]
                if not v:
                    continue
                w = 100 * v / reg["n"]
                ax.barh(yy, w, left=x0, height=0.7, color=col, edgecolor="white", linewidth=0.6)
                if w >= 11:
                    ax.text(x0 + w / 2, yy, str(v), ha="center", va="center",
                            fontsize=5.8, color="white")
                x0 += w
            ax.text(-0.03, yy, label, transform=tr, ha="right", va="center", fontsize=6.3)
            ax.text(1.03, yy, str(reg["n"]), transform=tr, ha="left", va="center", fontsize=6.3)
        for yy, head in heads:
            ax.text(-left / (0.895 - left) + 0.02, yy, head, transform=tr, ha="left",
                    va="center", fontsize=6.5, fontweight="bold")
        ax.text(1.03, heads[0][0], "n", transform=tr, ha="left", va="center",
                fontsize=6.5, style="italic")
        ax.set_ylim(y - 0.45, -0.6)
        ax.set_xlim(0, 100)
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
        ax.set_xticks([0, 25, 50, 75, 100])
        ax.set_xlabel("Share of structures (%)")
        fig.legend(handles=[self.plt.Rectangle((0, 0), 1, 1, facecolor=col, edgecolor="white")
                            for _, _, col in cats],
                   labels=[lab for _, lab, _ in cats], loc="upper left",
                   bbox_to_anchor=(0.0, 1.0), ncol=2, handlelength=1.0, handleheight=0.8,
                   columnspacing=0.8, labelspacing=0.3, fontsize=5.7)
        return S.save(fig, save, self.paths.figures if save else None)

    # ------------------------------------------------------------- one run
    def one_run(self, key, save=None):
        """A single panel for one run, useful while a new run is being checked."""
        S = self.S
        fig, ax = S.figure(width="column", height=2.85)
        S.coord_axes(ax)
        S.crystals(ax, self.registry.crystals(), s=3, background=True)
        d = self.registry.table(key)
        S.generated(ax, d)
        row = self.registry.get(key)
        ax.set_title(f"{row['model']}, {row['label']}", fontsize=7)
        S.note(ax, f"n = {S.regions(d)['n']}")
        return S.save(fig, save or f"fig_{key}", self.paths.figures if save else None)
