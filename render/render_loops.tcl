# Tachyon scene of CDK2 with the activation loops of one run, with the camera rotation, zoom, materials and
# colours of the kinase loop figures of the wider project.
# The picture is re-centred on CDK2 (translation only): CENTER is given in the coordinates of the body PDB.
# Loops are coloured by the state of each generated structure (KinCore cutoffs): red (1) anchored, blue (10) unanchored, black (16) neither.
# usage: vmd -dispdev text -eofexit -e render_loops.tcl -args BODY.pdb SCENE "CX CY CZ" LIGANDS.pdb|none  LOOPS.pdb COLOURID [LOOPS.pdb COLOURID ...]
set body [lindex $argv 0]; set scene [lindex $argv 1]; set center [lindex $argv 2]; set ligands [lindex $argv 3]
display projection Orthographic
display height 6.0
display distance -2.0
display nearclip set 0.001
display farclip set 10.0
display depthcue off
display shadows off
display ambientocclusion off
axes location off
color Display Background white
color change rgb 23 1.0 1.0 1.0
color change rgb 1 0.788 0.157 0.243
color change rgb 10 0.145 0.490 0.878
color change rgb 16 0.07 0.07 0.07
color change rgb 3 0.83 0.4 0.18
material change opacity Transparent 0.3
# body: CDK2 without its own activation loop, white transparent cartoon (the body of the BRAF figure)
mol new $body type pdb waitfor all
mol delrep 0 top
mol representation NewCartoon 0.300000 10.000000 4.100000 0
mol color ColorID 23
mol selection {protein and not (resid 145 to 172)}
mol material Transparent
mol addrep top
# loops: every structure of the run at once, as tubes (the loops of the BRAF figure), one file and colour per state
foreach {loops cid} [lrange $argv 4 end] {
  mol new $loops type pdb waitfor all
  mol delrep 0 top
  mol representation Tube 0.300000 12.000000
  mol color ColorID $cid
  mol selection {all}
  mol material AOChalky
  mol addrep top
  mol drawframes top 0 "0:[expr {[molinfo top get numframes] - 1}]"
}
if {$ligands ne "none"} {
  # ATP and Mg of a generated structure, in the body colour and material so that only the loops are highlighted
  mol new $ligands type pdb waitfor all
  mol delrep 0 top
  mol representation Licorice 0.150000 12.000000 12.000000
  mol color ColorID 23
  mol selection {not resname MG}
  mol material Transparent
  mol addrep top
  mol representation VDW 0.500000 16.000000
  mol color ColorID 23
  mol selection {resname MG}
  mol material Transparent
  mol addrep top
}
lassign $center cx cy cz
set target_view [list \
  [list [list 1 0 0 [expr {-$cx}]] [list 0 1 0 [expr {-$cy}]] [list 0 0 1 [expr {-$cz}]] {0 0 0 1}] \
  {{0.770522 0.51967 0.369085 0} {-0.518706 0.847744 -0.11075 0} {-0.370444 -0.10611 0.922765 0} {0 0 0 1}} \
  {{0.0393631 0 0 0} {0 0.0393631 0 0} {0 0 0.0393631 0} {0 0 0 1}} \
  {{1 0 0 0} {0 1 0 0} {0 0 1 0} {0 0 0 1}}]
foreach m [molinfo list] { molinfo $m set {center_matrix rotate_matrix scale_matrix global_matrix} $target_view }
display update
render Tachyon $scene
quit
