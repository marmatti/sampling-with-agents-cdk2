"""
Building the starting structure of a time-ordered run.

A propagated run needs one structure to start from, and that structure has to
satisfy two conditions that no crystal file satisfies on its own:

    complete.  The model expects the full 298-residue sequence.  Crystal chains
    have gaps: 1HCK chain A, the unanchored starting point, is missing
    residues 37-40.  Those residues are rebuilt by homology with the crystal
    itself as the only template, so that nothing but the gap is new.  The
    rebuild is checked by the bond lengths across the two junctions, which
    should be about 1.33 angstrom; a rigid insert from another crystal fails
    that check badly and was not used.

    in the right atom order.  The model indexes atoms by position, so the file
    has to be reordered to match the system definition, cofactors included.
    That is what `map_cif_atom_order` does, and it needs every atom present.

The cofactors are taken from the crystal and kept in their crystallographic
positions: for 1HCK that is ATP as its own chain and the magnesium ion as
another, matching the chain layout of the system file.

The result is one PDB, scored like any other structure before use, so that the
state the run starts in is on record.
"""

from pathlib import Path


class StartStructure:
    """
    Assemble and order the starting structure of a propagated run.

    Parameters
    ----------
    system_yaml : str or Path
        The BioEmu2 system the structure has to match.

    Examples
    --------
        s = StartStructure("inputs/bioemu2_ATP_Mg.yaml")
        s.assemble(protein="1HCK_A_modeller_res37-40.pdb", crystal="1HCK_A.pdb",
                   out="structures/x0_1HCK_A_ATP_Mg.pdb")

    Needs the bioemu2 package for the atom-order step; the homology rebuild
    needs MODELLER and is done by `rebuild_gaps`.
    """

    def __init__(self, system_yaml):
        self.system_yaml = Path(system_yaml)

    # ------------------------------------------------------------- rebuild
    @staticmethod
    def rebuild_gaps(template_pdb, sequence, out, alignment=None, chain="A"):
        """
        Rebuild the residues a crystal chain is missing, by homology.

        The crystal is the only template, so every residue that is present
        keeps its crystallographic coordinates and only the gap is modelled.
        Writes the model to `out` and returns its path.
        """
        from modeller import Environ, Model
        from modeller.automodel import AutoModel

        out = Path(out)
        out.parent.mkdir(parents=True, exist_ok=True)
        env = Environ()
        env.io.atom_files_directory = [str(Path(template_pdb).parent)]
        code = Path(template_pdb).stem
        m = Model(env, file=str(template_pdb))
        template_seq = "".join(r.code for r in m.residues)
        align_file = Path(alignment) if alignment else out.with_suffix(".pir")
        align_file.write_text(
            f">P1;{code}\nstructureX:{code}:FIRST:{chain}:LAST:{chain}::::\n{template_seq}*\n"
            f">P1;target\nsequence:target:::::::0.00: 0.00\n{sequence}*\n")
        env.io.hetatm = False
        a = AutoModel(env, alnfile=str(align_file), knowns=code, sequence="target")
        a.starting_model = a.ending_model = 1
        a.make()
        built = Path(a.outputs[0]["name"])
        built.replace(out)
        return out

    # ------------------------------------------------------------ assemble
    def assemble(self, protein, crystal, out, ligand_chains=(("ATP", "B"), ("MG", "C")),
                 protein_chain="A"):
        """
        Put the protein and the crystal cofactors together, in system order.

        `protein` is the complete chain (rebuilt if the crystal had gaps);
        `crystal` is the crystal file the cofactors come from.
        """
        from bioemu2 import System
        from bioemu2.trajectory_io import map_cif_atom_order

        out = Path(out)
        out.parent.mkdir(parents=True, exist_ok=True)
        lines = [l[:21] + protein_chain + l[22:] for l in open(protein) if l.startswith("ATOM")]
        het = [l for l in open(crystal) if l.startswith("HETATM")]
        for name, chain in ligand_chains:
            lines += [l[:21] + chain + l[22:] for l in het if l[17:20].strip() == name]
        unordered = out.with_name(out.stem + "_unordered.pdb")
        unordered.write_text("".join(
            [l for l in lines if l[21] == protein_chain]) + "TER\n"
            + "".join([l for l in lines if l[21] != protein_chain]) + "END\n")
        t = map_cif_atom_order(System.from_yaml(self.system_yaml), str(unordered))
        unordered.unlink()
        t.save_pdb(str(out))
        return dict(path=out, atoms=t.n_atoms, residues=t.n_residues)

    # --------------------------------------------------------------- check
    @staticmethod
    def junction_bonds(pdb, residues):
        """
        Peptide bond lengths across the junctions of a rebuilt stretch.

        Give the first and last rebuilt residue numbers; the two C-N distances
        on either side should be about 1.33 angstrom.
        """
        import numpy as np
        import mdtraj as md

        t = md.load(str(pdb))
        idx = {(a.residue.resSeq, a.name): a.index for a in t.top.atoms}
        out = {}
        for n in (residues[0] - 1, residues[-1]):
            c, nn = idx.get((n, "C")), idx.get((n + 1, "N"))
            if c is not None and nn is not None:
                out[f"{n}C-{n + 1}N"] = round(
                    float(np.linalg.norm(t.xyz[0, c] - t.xyz[0, nn]) * 10), 2)
        return out
