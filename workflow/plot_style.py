"""
One plotting style for every figure in the project.

The figures were drawn for a two-column paper, so the sizes here are in inches
and match that layout: 3.33 in for a single column and 6.9 in for a figure that
spans the page.  Keeping the style in one place is what makes the panels
comparable at a glance, and it keeps the colour of a state the same everywhere
it appears, in the scatter plots, in the bars and in the ray-traced loops.

Colours carry meaning and are not decoration:

    red     anchored     both coordinates inside their cutoff
    blue    unanchored   both outside
    black   neither      the mixed cases, almost always a formed hydrogen bond
                         with the C-helix still out
    grey    the crystal chains, drawn behind the generated structures

The two coordinates on the axes are always the same: the C-helix distance
K33(CB)-E51(CB) on x, and the hydrogen bond L124-R150 that anchors the
N-terminal end of the loop on y, both in angstrom, with the KinCore cutoffs
drawn as dashed lines.
"""

import numpy as np
import matplotlib
import matplotlib.colors as mcolors

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


class PlotStyle:
    """
    Figure sizes, colours, axes and the two scatter layers used in every panel.

    Examples
    --------
        S = PlotStyle()
        fig, ax = S.figure(width="column", height=2.85)
        S.coord_axes(ax)
        S.crystals(ax, crystal_table, label=True)
        S.generated(ax, run_table)
        S.save(fig, "fig_crystals", paths.figures)

    In a notebook, call `PlotStyle(interactive=True)` so that the figures are
    drawn inline instead of only being written to file.
    """

    COL_W = 3.33
    TEXT_W = 6.9

    ANCHORED = "#C9283E"
    UNANCHORED = "#257DE0"
    NEITHER = "#111111"
    HYBRID = "#E8B33A"
    XTAL = "#9A9A9A"
    INK = "#222222"
    MUTED = "#666666"
    GRID = "#E3E3E3"

    CHELIX_CUT = 10.0
    NT_CUT = 3.6

    XLAB = "Chelix distance K33(Cβ)–E51(Cβ) (Å)"
    YLAB = "Loop N-end H-bond L124–R150 (Å)"

    RC = {
        "font.family": ["Nimbus Sans", "Arial", "DejaVu Sans"],
        "font.size": 7, "axes.labelsize": 7, "axes.titlesize": 7.5,
        "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 6.5,
        "axes.linewidth": 0.6, "axes.edgecolor": INK, "axes.labelcolor": INK,
        "text.color": INK, "xtick.color": INK, "ytick.color": INK,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "axes.spines.top": False, "axes.spines.right": False,
        "legend.frameon": False, "savefig.dpi": 600, "pdf.fonttype": 42,
        "mathtext.default": "regular", "axes.titleweight": "bold",
        "axes.titlelocation": "left", "axes.titlepad": 3,
    }

    def __init__(self, interactive=False):
        if interactive:
            self._use_inline_backend()
        plt.rcParams.update(self.RC)
        self.interactive = interactive
        self.plt = plt

    @staticmethod
    def _use_inline_backend():
        """Switch to the inline backend when running inside a notebook kernel."""
        try:
            from IPython import get_ipython
            ip = get_ipython()
        except ImportError:
            ip = None
        if ip is not None:
            ip.run_line_magic("matplotlib", "inline")
        else:
            matplotlib.use("module://matplotlib_inline.backend_inline", force=True)

    # ------------------------------------------------------------- the axes
    def figure(self, width="column", height=2.85, **kw):
        """A single-axes figure of the paper's column or page width."""
        w = self.COL_W if width == "column" else self.TEXT_W if width == "page" else width
        return plt.subplots(figsize=(w, height), constrained_layout=True, **kw)

    def coord_axes(self, ax, xlabel=True, ylabel=True):
        """The two KinCore coordinates on the axes, with the cutoffs as dashed lines."""
        ax.axvline(self.CHELIX_CUT, ls=(0, (4, 3)), c=self.MUTED, lw=0.6, zorder=1)
        ax.axhline(self.NT_CUT, ls=(0, (4, 3)), c=self.MUTED, lw=0.6, zorder=1)
        ax.set_xlim(6.5, 19.5)
        ax.set_ylim(2.0, 12.5)
        ax.set_xticks([8, 12, 16])
        ax.set_yticks([3, 6, 9, 12])
        if xlabel:
            ax.set_xlabel(self.XLAB)
        if ylabel:
            ax.set_ylabel(self.YLAB)

    # ------------------------------------------------------------ the states
    def state_masks(self, d):
        """
        Generated structures split by the two cutoffs, in drawing order.

        Returns a list of (key, label, colour, mask).  'neither' comes first so
        that the two states are drawn on top of it.
        """
        x = np.asarray(d["d_chelix"], float)
        y = np.asarray(d["d_nt"], float)
        anchored = (y <= self.NT_CUT) & (x <= self.CHELIX_CUT)
        unanchored = (y > self.NT_CUT) & (x > self.CHELIX_CUT)
        return [("black", "neither state", self.NEITHER, ~anchored & ~unanchored),
                ("red", "anchored", self.ANCHORED, anchored),
                ("blue", "unanchored", self.UNANCHORED, unanchored)]

    def regions(self, d):
        """Counts in the three populated regions of the (Chelix, loop N-end) plane."""
        x, y = np.asarray(d["d_chelix"], float), np.asarray(d["d_nt"], float)
        return dict(n=len(x),
                    anchored=int(((x <= self.CHELIX_CUT) & (y <= self.NT_CUT)).sum()),
                    unanchored=int(((x > self.CHELIX_CUT) & (y > self.NT_CUT)).sum()),
                    neither=int((~((x <= self.CHELIX_CUT) & (y <= self.NT_CUT))
                                 & ~((x > self.CHELIX_CUT) & (y > self.NT_CUT))).sum()),
                    hbond_formed_chelix_out=int(((x > self.CHELIX_CUT) & (y <= self.NT_CUT)).sum()))

    @staticmethod
    def tint(col, f=0.55):
        """A lighter version of a colour: the same hue mixed with white."""
        r = np.array(mcolors.to_rgb(col))
        return mcolors.to_hex(1 - (1 - r) * (1 - f))

    # ------------------------------------------------------------ the layers
    def crystals(self, ax, c, x="d_chelix", y="d_nt", s=5, label=False, background=False):
        """
        The crystal chains, each in the colour of its state.

        A chain in neither state is not drawn, because the crystal set is the
        reference for the two states and the mixed cases are rare.  With
        `background=True` the points are drawn as light tints, to sit behind
        the generated structures.
        """
        X = np.asarray(c["d_chelix"], float)
        Y = np.asarray(c["d_nt"], float)
        px, py = np.asarray(c[x], float), np.asarray(c[y], float)
        for m, col, lab in ((( X <= self.CHELIX_CUT) & (Y <= self.NT_CUT), self.ANCHORED, "anchored"),
                            ((X > self.CHELIX_CUT) & (Y > self.NT_CUT), self.UNANCHORED, "unanchored")):
            ax.scatter(px[m], py[m], s=s, c=self.tint(col) if background else col, lw=0,
                       alpha=1 if background else 0.8, zorder=2, rasterized=True,
                       label=f"{lab} ({int(m.sum())} chains)" if label else None)

    def generated(self, ax, d, x="d_chelix", y="d_nt"):
        """The generated structures of one run, coloured by state."""
        few = len(d[x]) <= 10
        kw = dict(s=26 if few else 6, edgecolors="white",
                  linewidths=0.5 if few else 0.2, alpha=1 if few else 0.85,
                  zorder=4, rasterized=not few)
        for _, _, col, m in self.state_masks(d):
            if m.any():
                ax.scatter(np.asarray(d[x], float)[m], np.asarray(d[y], float)[m], c=col, **kw)

    def panel_letter(self, ax, k):
        """Bold panel letter outside the top left corner of an axes."""
        ax.text(-0.06, 1.05, "abcdefghijklmnopqrst"[k], transform=ax.transAxes,
                fontsize=8.5, fontweight="bold", ha="right", va="bottom")

    def note(self, ax, text):
        """A small right-aligned note inside the top right corner, e.g. 'n = 450'."""
        ax.text(0.97, 0.97, text, transform=ax.transAxes, ha="right", va="top",
                fontsize=6, color=self.INK, linespacing=1.25)

    def state_legend(self, fig, crystal_table=None, **kw):
        """A legend of the three states, and of the crystal chains when given."""
        h = [plt.Line2D([], [], ls="", marker="o", ms=3.5, c=c, label=f"generated, {lab}")
             for c, lab in ((self.ANCHORED, "anchored"), (self.UNANCHORED, "unanchored"),
                            (self.NEITHER, "neither state"))]
        if crystal_table is not None:
            r = self.regions(crystal_table)
            h = [plt.Line2D([], [], ls="", marker="o", ms=3, c=self.tint(self.ANCHORED),
                            label=f"crystal chains, anchored ({r['anchored']})"),
                 plt.Line2D([], [], ls="", marker="o", ms=3, c=self.tint(self.UNANCHORED),
                            label=f"crystal chains, unanchored ({r['unanchored']})")] + h
        return fig.legend(handles=h, **({"loc": "outside upper center", "ncol": 3,
                                         "columnspacing": 1.6, "handletextpad": 0.4,
                                         "labelspacing": 0.4} | kw))

    # -------------------------------------------------------------- output
    def save(self, fig, name, outdir=None):
        """Write a figure as PDF and PNG, and show it when running interactively."""
        if outdir is not None:
            outdir = __import__("pathlib").Path(outdir)
            outdir.mkdir(parents=True, exist_ok=True)
            fig.savefig(outdir / f"{name}.pdf")
            fig.savefig(outdir / f"{name}.png", dpi=300)
        if self.interactive:
            try:
                from IPython.display import display
                display(fig)
            except ImportError:
                plt.show()
        plt.close(fig)
        return fig
