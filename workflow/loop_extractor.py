"""
Putting the activation loops of a run into one frame.

The figures that show the loops themselves need every generated loop of a run
drawn in the same frame of reference, on top of one copy of the rest of the
kinase.  That means two fitting steps:

    body    one crystal chain, 1FIN chain A, is placed once and kept as the
            body that every panel shows.  It is fitted onto the reference
            structure of the viewer session by sequence-aligned CA atoms, with
            badly matching pairs dropped iteratively, so the orientation
            matches the other kinase figures of the wider project.

    loops   every generated structure is fitted onto that body over six CA
            atoms only: the DFG motif (145-147) and the APE motif (170-172),
            the two ends that hold the activation loop.  Fitting on the ends
            and not on the loop is the point: it leaves the loop free to
            differ, which is what the figure is about.

The backbone of residues 145-172 of each structure is then written as one
multi-model file per run.  Ligands are placed separately, by fitting the first
structure of the run on the body over the kinase core and carrying its ATP and
Mg across.

The files written here are the input of the ray-traced pictures, which are made
with a molecular viewer outside this package.
"""

import glob
import warnings
from pathlib import Path

import numpy as np
import mdtraj as md

warnings.filterwarnings("ignore")


class LoopExtractor:
    """
    Fit generated structures on a common body and extract their loops.

    Parameters
    ----------
    body : str or Path
        The placed CDK2 body, structures/cdk2_body_1FIN_A.pdb.
    loop : tuple
        First and last residue of the activation loop, (145, 172).
    motif : sequence of int
        The residues fitted on, the DFG and APE CA atoms.

    Examples
    --------
        ex = LoopExtractor(paths.structures / "cdk2_body_1FIN_A.pdb")
        ex.loops(StructureSet(folder), paths.structures / "loops_boltz2_apo.xtc")
    """

    MOTIF = (145, 146, 147, 170, 171, 172)
    LOOP = (145, 172)
    BACKBONE = ("N", "CA", "C", "O")

    def __init__(self, body, loop=None, motif=None):
        self.body_path = Path(body)
        self.body = md.load(str(self.body_path))
        self.LOOP = loop or self.LOOP
        self.MOTIF = motif or self.MOTIF

    # --------------------------------------------------------------- maths
    @staticmethod
    def kabsch(P, Q):
        """Rotation R and translation t with P @ R.T + t close to Q (both N x 3)."""
        pc, qc = P.mean(0), Q.mean(0)
        H = (P - pc).T @ (Q - qc)
        U, _, Vt = np.linalg.svd(H)
        d = np.sign(np.linalg.det(Vt.T @ U.T))
        R = Vt.T @ np.diag([1, 1, d]) @ U.T
        return R, qc - pc @ R.T

    @staticmethod
    def heavy_chain0(t):
        """Chain 0 without hydrogens, which is CDK2 in every file used here."""
        return t.atom_slice([a.index for a in t.top.chain(0).atoms if a.element.symbol != "H"])

    def _reference(self):
        return self.body.xyz[0][[next(a.index for a in self.body.top.atoms
                                      if a.residue.resSeq == n and a.name == "CA")
                                 for n in self.MOTIF]] * 10

    # --------------------------------------------------------------- loops
    def loops(self, structures, out, topology=None):
        """
        Write the fitted loop backbones of a whole run.

        `structures` is a `StructureSet`.  `out` ending in .xtc writes a
        compact trajectory plus a one-frame topology PDB (what this repository
        ships); ending in .pdb writes one multi-model PDB.
        """
        ref = self._reference()
        frames = []
        sub = None
        for _, traj in structures:
            t = self.heavy_chain0(traj)
            off = 1 - next(t.top.residues).resSeq
            mi = [next(a.index for a in t.top.atoms
                       if a.residue.resSeq + off == n and a.name == "CA") for n in self.MOTIF]
            li = [a.index for a in t.top.atoms
                  if self.LOOP[0] <= a.residue.resSeq + off <= self.LOOP[1]
                  and a.name in self.BACKBONE]
            for x in t.xyz * 10:
                R, tr = self.kabsch(x[mi], ref)
                frames.append(x[li] @ R.T + tr)
            if sub is None:
                sub = t.atom_slice(li)
                for r in sub.top.residues:
                    r.resSeq += off
                for i, a in enumerate(sub.top.atoms):
                    a.serial = i + 1
        if sub is None:
            raise ValueError("no structures to extract loops from")
        out = Path(out)
        out.parent.mkdir(parents=True, exist_ok=True)
        result = md.Trajectory(np.array(frames) / 10, sub.top)
        if out.suffix == ".xtc":
            result.save_xtc(str(out))
            top = Path(topology) if topology else out.with_name("loops_topology.pdb")
            if not top.exists():
                result[0].save_pdb(str(top))
        else:
            result.save_pdb(str(out))
        return result.n_frames, result.n_atoms

    # ------------------------------------------------------------- ligands
    def ligand(self, structures, out, names=("ATP", "MG")):
        """
        Place the cofactors of the first structure of a run onto the body.

        The fit uses the kinase core, every CA outside the activation loop, so
        the ligand lands where the model put it relative to the fold.
        """
        t = structures.first()
        off = 1 - next(t.top.chain(0).residues).resSeq
        core = [n for n in range(5, 295) if not self.LOOP[0] <= n <= self.LOOP[1]]
        ca_t = {a.residue.resSeq + off: a.index for a in t.top.chain(0).atoms if a.name == "CA"}
        ca_b = {a.residue.resSeq: a.index for a in self.body.top.atoms if a.name == "CA"}
        have = [n for n in core if n in ca_t and n in ca_b]
        R, tr = self.kabsch(t.xyz[0][[ca_t[n] for n in have]] * 10,
                            self.body.xyz[0][[ca_b[n] for n in have]] * 10)
        li = [a.index for a in t.top.atoms
              if not a.residue.is_protein and a.element.symbol != "H"
              and (a.residue.name in names or a.residue.chain.index > 0)]
        if not li:
            return None
        lig = t.atom_slice(li)
        lig.xyz = ((lig.xyz[0] * 10) @ R.T + tr)[None] / 10
        for i, a in enumerate(lig.top.atoms):
            a.serial = i + 1
        out = Path(out)
        out.parent.mkdir(parents=True, exist_ok=True)
        lig.save_pdb(str(out))
        return lig.n_atoms

    # ---------------------------------------------------------------- body
    @staticmethod
    def place_body(crystal, reference, out, cutoff=3.0, rounds=20):
        """
        Fit one crystal chain onto a reference orientation and save it.

        This is a one-off step: it produced the body file this class is then
        constructed with.  Pairs further apart than `cutoff` angstrom are
        dropped and the fit repeated, so a few divergent loops do not pull the
        whole orientation.
        """
        from Bio.Align import PairwiseAligner, substitution_matrices

        ref = md.load(str(reference))
        ref = ref.atom_slice(ref.top.select("protein"))
        cdk = md.load(str(crystal))
        cdk = cdk.atom_slice(cdk.top.select("protein and not element H"))
        al = PairwiseAligner()
        al.substitution_matrix = substitution_matrices.load("BLOSUM62")
        al.open_gap_score = -10
        al.extend_gap_score = -0.5
        a = al.align(cdk.top.to_fasta()[0], ref.top.to_fasta()[0])[0]
        ca_c = [r.atom("CA").index for r in cdk.top.residues]
        ca_r = [r.atom("CA").index for r in ref.top.residues]
        pairs = [(ca_c[i], ca_r[j]) for (s1, e1), (s2, e2) in zip(*a.aligned)
                 for i, j in zip(range(s1, e1), range(s2, e2))]
        P = cdk.xyz[0][[p[0] for p in pairs]] * 10
        Q = ref.xyz[0][[p[1] for p in pairs]] * 10
        keep = np.ones(len(pairs), bool)
        for _ in range(rounds):
            R, t = LoopExtractor.kabsch(P[keep], Q[keep])
            d = np.linalg.norm(P @ R.T + t - Q, axis=1)
            new = d < cutoff
            if (new == keep).all():
                break
            keep = new
        cdk.xyz = ((cdk.xyz[0] * 10) @ R.T + t)[None] / 10
        out = Path(out)
        out.parent.mkdir(parents=True, exist_ok=True)
        cdk.save_pdb(str(out))
        return dict(pairs=len(pairs), kept=int(keep.sum()),
                    rmsd=round(float(np.sqrt((d[keep] ** 2).mean())), 2))
