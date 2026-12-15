"""
KinCore geometry of the CDK2 activation loop.

This is the measuring stick of the whole project: every structure, whether it
comes from a crystal, from a structure predictor or from a generative model, is
reduced to the same set of distances and dihedral angles and then labelled with
the same rules.  Numbering is that of human CDK2 (UniProt P24941) and the
protein is always chain 0 of the file.

Distances (angstrom)
    d_chelix       K33(CB)-E51(CB); the C-helix is "in" at 10 A or less
    d_saltbridge   K33(NZ)-E51(OE1/OE2); formed at 3.6 A or less
    d1, d2         the two KinCore DFG distances, E55(CA)/K33(CA) to F146(CZ)
    d_nt           L124-R150 backbone N-O; the hydrogen bond that anchors the
                   N-terminal end of the activation loop, formed at 3.6 A or less
    d_ape9..12     contacts of the C-terminal end of the loop; d_ape10 is
                   V163(CB)-L148(CA), the third coordinate used in the paper,
                   "in" at 8 A or less

Dihedrals (degrees)
    phi/psi of A144, D145, F146, H125, R126 and of the APE residues P167, V166,
    T165, plus the chi1 of D145, F146 and T165.

Labels follow KinCore (Modi and Dunbrack; Faezov and Dunbrack): the spatial DFG
label, the nearest dihedral cluster, the HRD and Asp rotamer states, the two
ends of the loop, and the combined "Active" state.

The two coordinates the figures are built on are `d_chelix` and `d_nt`.  A
structure is *anchored* when both are inside their cutoff and *unanchored* when
both are outside; anything else is in neither state.
"""

import csv
import glob
import warnings
from pathlib import Path

import numpy as np
import mdtraj as md

warnings.filterwarnings("ignore")


class KincoreFeatures:
    """
    Measure KinCore distances, dihedrals and state labels on CDK2 structures.

    The class holds no state beyond the definitions, so one instance can score
    any number of structure sets:

        K = KincoreFeatures()
        f = K.features(traj)          # dict name -> array over frames
        L = K.labels(f)               # dict name -> array over frames
        K.write_csv("boltz2_apo.csv", traj)
    """

    CHELIX_CUT = 10.0
    NT_CUT = 3.6
    CT_CUT = 8.0

    DIST = {
        "d_chelix": [(33, "CB", 51, "CB")],
        "d_saltbridge": [(33, "NZ", 51, "OE1"), (33, "NZ", 51, "OE2")],
        "d1": [(55, "CA", 146, "CZ")],
        "d2": [(33, "CA", 146, "CZ")],
        "d_nt": [(124, "N", 150, "O"), (124, "O", 150, "N")],
        "d_asp_lys": [(145, "CA", 33, "CA")],
        "d_phe_his": [(146, "CZ", 125, "CA")],
        "d_arg_glu": [(150, "CA", 51, "CA")],
        "d_ape_arg": [(170, "CA", 150, "CA")],
        "d_ape9": [(164, "CA", 126, "O")],
        "d_ape10": [(163, "CB", 148, "CA")],
        "d_ape11": [(162, "CB", 148, "CA")],
        "d_ape12": [(161, "CB", 148, "CA")],
    }

    # DFG dihedral cluster centres of KinCore, grouped by the F146 chi1 rotamer
    CLUSTERS = {
        "minus": {
            "BLAminus": (-128.64, 178.67, 61.15, 81.21, -96.89, 20.53),
            "ABAminus": (-111.82, -7.64, -141.55, 148.01, -127.79, 23.32),
            "BLBminus": (-134.79, 175.48, 60.44, 65.35, -79.44, 145.34),
        },
        "plus": {
            "BLAplus": (-119.24, 167.71, 58.94, 34.08, -89.42, -8.54),
            "BLBplus": (-125.28, 172.53, 59.98, 32.92, -85.51, 145.28),
        },
        "trans": {"BLBtrans": (-106.16, 157.24, 69.37, 21.33, -61.73, 134.56)},
    }
    INTER = {"BABtrans": (-80.20, 128.22, -117.47, 23.76, -85.16, 133.21)}
    OUT = {"BBAminus": (-138.56, -176.12, -144.35, 103.66, -82.59, -9.03)}
    CLUSTER_CUT = 0.45

    def __init__(self):
        self.DIH = {}
        for name, r in (("xdfg", 144), ("asp", 145), ("phe", 146), ("his", 125),
                        ("arg", 126), ("ape6", 167), ("ape7", 166), ("ape8", 165)):
            self.DIH[f"{name}_phi"] = self._phi(r)
            self.DIH[f"{name}_psi"] = self._psi(r)
        self.DIH["phe_chi1"] = self._chi1(146)
        self.DIH["asp_chi1"] = self._chi1(145)
        self.DIH["ape8_chi1"] = [(165, "N"), (165, "CA"), (165, "CB"), (165, "OG1")]

    # ---------------------------------------------------------------- helpers
    @staticmethod
    def _phi(i):
        return [(i - 1, "C"), (i, "N"), (i, "CA"), (i, "C")]

    @staticmethod
    def _psi(i):
        return [(i, "N"), (i, "CA"), (i, "C"), (i + 1, "N")]

    @staticmethod
    def _chi1(i):
        return [(i, "N"), (i, "CA"), (i, "CB"), (i, "CG")]

    @staticmethod
    def dihedral(p):
        """Dihedral angle in degrees for an (n, 4, 3) array of atom positions."""
        b0, b1, b2 = p[:, 0] - p[:, 1], p[:, 2] - p[:, 1], p[:, 3] - p[:, 2]
        b1n = b1 / np.linalg.norm(b1, axis=1, keepdims=True)
        v = b0 - (b0 * b1n).sum(1, keepdims=True) * b1n
        w = b2 - (b2 * b1n).sum(1, keepdims=True) * b1n
        return np.degrees(np.arctan2((np.cross(b1n, v) * w).sum(1), (v * w).sum(1)))

    # --------------------------------------------------------------- features
    def features(self, traj, renumber=True):
        """
        Distances and dihedrals for every frame of `traj`.

        Returns a dict of arrays, NaN where the atoms are missing, or None when
        the file is not CDK2 in the expected numbering.  `renumber=True` shifts
        the numbering so that the first residue is residue 1, which is what
        generated structures need; crystal files keep their PDB numbering.
        """
        res = list(traj.top.chain(0).residues)
        off = 1 - res[0].resSeq if renumber else 0
        a = {(at.residue.resSeq + off, at.name): at.index
             for at in traj.top.chain(0).atoms if not at.residue.is_water}
        x = traj.xyz * 10
        nan = np.full(traj.n_frames, np.nan)
        f = {}
        for name, pairs in self.DIST.items():
            ds = [np.linalg.norm(x[:, a[(i, n1)]] - x[:, a[(j, n2)]], axis=1)
                  for i, n1, j, n2 in pairs if (i, n1) in a and (j, n2) in a]
            f[name] = np.min(ds, axis=0) if len(ds) == len(pairs) else nan
        for name, q in self.DIH.items():
            f[name] = self.dihedral(x[:, [a[k] for k in q]]) if all(k in a for k in q) else nan
        ok = all(traj.top.atom(a[(n, "CA")]).residue.name == nm
                 for n, nm in ((33, "LYS"), (51, "GLU"), (124, "LEU"), (150, "ARG"))
                 if (n, "CA") in a)
        return f if ok else None

    # ----------------------------------------------------------------- labels
    def labels(self, f):
        """KinCore labels from a feature dict, as arrays over the same frames."""
        n = len(f["d_chelix"])
        L = {}
        with np.errstate(invalid="ignore"):
            L["chelix_in"] = f["d_chelix"] <= self.CHELIX_CUT
            L["saltbridge_in"] = f["d_saltbridge"] <= 3.6
            L["nt_in"] = f["d_nt"] <= self.NT_CUT

            def rng(v, lo, hi):
                return (v >= lo) & (v <= hi)

            def helix(name):
                return rng(f[name + "_phi"], -180, 0) & rng(f[name + "_psi"], -100, 50)

            L["ct_in"] = (helix("ape6") & helix("ape7")
                          & rng(f["ape8_phi"], -180, 0)
                          & (rng(f["ape8_psi"], 50, 180) | rng(f["ape8_psi"], -180, -140))
                          & rng(f["ape8_chi1"] % 360, 240, 360)
                          & (f["d_ape9"] <= 6) & (f["d_ape10"] <= self.CT_CUT)
                          & rng(f["d_ape11"], 8, 14) & rng(f["d_ape12"], 7, 14))
            L["hrd_in"] = helix("his") & rng(f["arg_phi"], 0, 180) & rng(f["arg_psi"], -50, 100)
            c = f["asp_chi1"] % 360
            L["asp_rot_in"] = (c >= 120) & (c <= 240)

            sp = np.array(["Unassigned"] * n, dtype=object)
            sp[(f["d1"] <= 11) & (f["d2"] >= 11)] = "DFGin"
            sp[(f["d1"] > 11) & (f["d2"] <= 14)] = "DFGout"
            sp[(f["d1"] <= 11) & (f["d2"] <= 11)] = "DFGinter"

        dl = np.array(["Unassigned"] * n, dtype=object)
        ang = np.stack([f[k] for k in ("xdfg_phi", "xdfg_psi", "asp_phi",
                                       "asp_psi", "phe_phi", "phe_psi")], 1)
        c = f["phe_chi1"] % 360
        for i in range(n):
            if sp[i] == "Unassigned" or np.isnan(ang[i]).any() or np.isnan(c[i]):
                continue
            rot = "minus" if c[i] > 240 else "plus" if c[i] <= 120 else "trans"
            if sp[i] == "DFGin":
                cand = self.CLUSTERS[rot]
            elif sp[i] == "DFGinter" and rot == "trans":
                cand = self.INTER
            elif sp[i] == "DFGout" and rot == "minus":
                cand = self.OUT
            else:
                cand = {}
            best = 999
            for name, cen in cand.items():
                d = (2 / 6) * (1 - np.cos(np.radians(ang[i] - np.array(cen)))).sum()
                if d <= best:
                    best = d
                    if d <= self.CLUSTER_CUT:
                        dl[i] = name
        L["spatial"] = sp
        L["dihedral"] = dl
        L["active"] = ((sp == "DFGin") & (dl == "BLAminus") & L["chelix_in"]
                       & L["saltbridge_in"] & L["hrd_in"] & L["asp_rot_in"]
                       & L["nt_in"] & L["ct_in"])
        return L

    # ------------------------------------------------------------ convenience
    def state(self, f):
        """
        'anchored', 'unanchored' or 'neither' per frame, from the two coordinates.
        """
        x = np.asarray(f["d_chelix"], float)
        y = np.asarray(f["d_nt"], float)
        out = np.array(["neither"] * len(x), dtype=object)
        out[(x <= self.CHELIX_CUT) & (y <= self.NT_CUT)] = "anchored"
        out[(x > self.CHELIX_CUT) & (y > self.NT_CUT)] = "unanchored"
        return out

    def score(self, traj, renumber=True):
        """Features and labels together, as one dict; None if the file is not scorable."""
        f = self.features(traj, renumber=renumber)
        if f is None:
            return None
        return dict(f, **self.labels(f))

    def write_csv(self, out, named_trajs, renumber=True):
        """
        Score an iterable of (name, trajectory) and write one row per structure.

        Returns (rows written, names skipped).
        """
        rows, cols, skipped = [], None, []
        for name, traj in named_trajs:
            f = self.features(traj, renumber=renumber)
            if f is None:
                skipped.append(name)
                continue
            L = self.labels(f)
            cols = list(f) + list(L)
            for i in range(traj.n_frames):
                rows.append([name if traj.n_frames == 1 else f"{name}{i}"]
                            + [round(float(f[k][i]), 3) for k in f]
                            + [L[k][i] if L[k].dtype == object else int(L[k][i]) for k in L])
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        with open(out, "w") as fh:
            w = csv.writer(fh)
            w.writerow(["name"] + (cols or []))
            w.writerows(rows)
        return len(rows), skipped

    @staticmethod
    def read_csv(path):
        """Read a scoring table back as a dict of arrays (strings kept for labels)."""
        rows = list(csv.DictReader(open(path)))
        text = ("name", "spatial", "dihedral")
        return {k: np.array([r[k] for r in rows]) if k in text
                else np.array([float(r[k]) for r in rows]) for k in rows[0]}
