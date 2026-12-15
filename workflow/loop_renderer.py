"""
The ray-traced pictures of the loops.

Beside each panel of the comparison figure sits a picture of the activation
loops themselves: one copy of the kinase body, with every generated loop of
that run drawn over it in the colour of its state.  The scatter plot says where
the structures fall on two numbers; the picture says what that looks like, and
the two together are harder to argue with than either alone.

The pictures are made with a molecular viewer and a ray tracer rather than with
matplotlib, because the loops have to be drawn as tubes in a consistent camera
and with the same lighting as the other kinase figures of the wider project.
Nothing in the notebooks calls this class: a full-quality panel takes several
minutes of CPU, and the scientific content is already in the data figures.

The inputs are what `LoopExtractor` writes:

    the body            one crystal chain, placed once
    one loops file      per state, so the colours can be assigned per file
    the ligands         optional, placed from the first structure of the run

Draft mode renders at half the resolution with fewer antialiasing samples and
default lighting, which takes seconds instead of minutes and is enough to check
a camera before committing to a full render.
"""

import os
import re
import subprocess
from pathlib import Path


class LoopRenderer:
    """
    Render one panel: the kinase body plus the loops of a run, by state.

    Parameters
    ----------
    vmd, tachyon : str
        The viewer and the ray tracer.
    scene_script : str or Path
        render/render_loops.tcl, which sets the camera, materials and colours.
    resolution : tuple
        Canvas of the reference session; doubled for a full render.

    Examples
    --------
        r = LoopRenderer(scene_script="render/render_loops.tcl")
        r.render(body="structures/cdk2_body_1FIN_A.pdb",
                 loops={"red": "structures/loops_red.pdb",
                        "blue": "structures/loops_blue.pdb"},
                 out="figures/panels/boltz2_apo.png", draft=True)
    """

    COLOUR_ID = {"black": 16, "red": 1, "blue": 10}
    RESOLUTION = (669, 834)
    LIGHTING = ["-fullshade", "-add_skylight", "0.9", "-rescale_lights", "0.3"]

    def __init__(self, vmd="vmd", tachyon="tachyon", scene_script="render/render_loops.tcl",
                 resolution=None):
        self.vmd = str(vmd)
        self.tachyon = str(tachyon)
        self.scene_script = str(scene_script)
        self.resolution = resolution or self.RESOLUTION

    def render(self, body, loops, out, ligands=None, centre=None, draft=False, workdir=None):
        """
        Build the scene with the viewer, ray-trace it, and write a PNG.

        `loops` maps a state key ('black', 'red', 'blue') to a file of loops in
        that state; 'black' is drawn first so the two states sit on top of it.
        """
        from PIL import Image

        out = Path(out)
        out.parent.mkdir(parents=True, exist_ok=True)
        work = Path(workdir or out.parent)
        work.mkdir(parents=True, exist_ok=True)
        scene = work / (out.stem + ".scene")
        scale = 1 if draft else 2

        args = [str(body), str(scene),
                " ".join(f"{v:.4f}" for v in (centre or self.centre(body))),
                str(ligands) if ligands else "none"]
        for key in ("black", "red", "blue"):
            if key in loops and loops[key]:
                args += [str(loops[key]), str(self.COLOUR_ID[key])]

        with open(str(scene) + ".vmd.log", "w") as log:
            subprocess.run([self.vmd, "-dispdev", "text", "-eofexit", "-e",
                            self.scene_script, "-args"] + args,
                           stdout=log, stderr=log, check=True)

        text = scene.read_text()
        if not re.search(r"^\s*Resolution \d+ \d+", text, re.M):
            raise RuntimeError(f"{scene} has no Resolution line; the viewer step failed")
        scene.write_text(re.sub(r"^(\s*)Resolution \d+ \d+",
                                rf"\g<1>Resolution {self.resolution[0] * scale} "
                                f"{self.resolution[1] * scale}", text, count=1, flags=re.M))

        cmd = [self.tachyon, "-aasamples", "4" if draft else "12", str(scene),
               "-format", "TARGA", "-o", str(scene) + ".tga"]
        if not draft:
            cmd += self.LIGHTING
        with open(str(scene) + ".tachyon.log", "w") as log:
            subprocess.run(cmd, stdout=log, stderr=log, check=True)

        Image.open(str(scene) + ".tga").convert("RGB").save(out)
        os.remove(scene)
        os.remove(str(scene) + ".tga")
        return out

    @staticmethod
    def centre(body):
        """
        Camera centre that puts the middle of the kinase in the middle of the
        picture, in the coordinates of the body file.
        """
        import numpy as np
        import mdtraj as md

        rot = np.array([[0.770522, 0.51967, 0.369085],
                        [-0.518706, 0.847744, -0.11075],
                        [-0.370444, -0.10611, 0.922765]])
        old_centre = np.array([95.4828, 98.4609, 123.107])
        b = md.load(str(body))
        y = (b.xyz[0] * 10) @ rot.T
        mid = np.array([(y[:, 0].min() + y[:, 0].max()) / 2,
                        (y[:, 1].min() + y[:, 1].max()) / 2,
                        (rot @ old_centre)[2]])
        return rot.T @ mid

    @staticmethod
    def split_by_state(loops_file, table, out_prefix, style=None):
        """
        Write one loops file per state, in the frame order of a scoring table.

        Returns a dict of state key to path, ready to pass to `render`.
        """
        import numpy as np
        import mdtraj as md

        from .plot_style import PlotStyle

        S = style or PlotStyle()
        t = md.load(str(loops_file)) if str(loops_file).endswith(".pdb") else None
        if t is None:
            top = Path(loops_file).with_name("loops_topology.pdb")
            t = md.load(str(loops_file), top=str(top))
        if t.n_frames != len(table["d_chelix"]):
            raise ValueError(f"{loops_file} has {t.n_frames} frames, "
                             f"the table has {len(table['d_chelix'])} rows")
        out = {}
        for key, _, _, mask in S.state_masks(table):
            if not mask.any():
                continue
            path = Path(f"{out_prefix}_{key}.pdb")
            t[np.where(mask)[0]].save_pdb(str(path))
            out[key] = path
        return out
