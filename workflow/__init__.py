"""
Workflow of the CDK2 activation-loop study.

One class per file, in the order the pipeline uses them:

    paths                ProjectPaths           where everything lives
    kincore_features     KincoreFeatures        the geometry and the state labels
    structure_sets       StructureSet           reading a set of structures
    run_registry         RunRegistry            which runs exist, and where
    boltz2_runner        Boltz2Runner           generating structures with Boltz2
    bioemu2_sampler      BioEmu2Sampler         sampling with BioEmu2
    bioemu2_trajectory   BioEmu2Trajectory      propagating with BioEmu2
    alphafold_server     AlphaFoldServerJobs    the AlphaFold Server jobs
    start_structure      StartStructure         the start of a propagated run
    loop_extractor       LoopExtractor          loops in a common frame
    plot_style           PlotStyle              one style for every figure
    state_plots          StatePlots             the data figures
    summary_tables       SummaryTables          the numbers quoted in the text
    spread_analysis      SpreadAnalysis         how wide each run is
    trajectory_analysis  TrajectoryAnalysis     the time-ordered runs

Importing this package needs no more than numpy, pandas, mdtraj and
matplotlib.  The classes that drive the models themselves import what they need
inside their methods, so neither Boltz2 nor BioEmu2 has to be installed to read
the tables and redraw the figures.
"""

from .paths import ProjectPaths
from .kincore_features import KincoreFeatures
from .structure_sets import StructureSet
from .run_registry import RunRegistry
from .boltz2_runner import Boltz2Runner
from .bioemu2_sampler import BioEmu2Sampler
from .bioemu2_trajectory import BioEmu2Trajectory
from .alphafold_server import AlphaFoldServerJobs
from .start_structure import StartStructure
from .loop_extractor import LoopExtractor
from .loop_renderer import LoopRenderer
from .plot_style import PlotStyle
from .state_plots import StatePlots
from .summary_tables import SummaryTables
from .spread_analysis import SpreadAnalysis
from .trajectory_analysis import TrajectoryAnalysis

__all__ = [
    "ProjectPaths", "KincoreFeatures", "StructureSet", "RunRegistry",
    "Boltz2Runner", "BioEmu2Sampler", "BioEmu2Trajectory", "AlphaFoldServerJobs",
    "StartStructure", "LoopExtractor", "LoopRenderer", "PlotStyle", "StatePlots",
    "SummaryTables", "SpreadAnalysis", "TrajectoryAnalysis",
]
