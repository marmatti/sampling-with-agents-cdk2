#!/bin/bash
# Regenerate, on this machine, the hackathon conditions needed to replot every figure from one dataset.
# usage: queue_regeneration.sh GPU_INDEX [short|complex|all]     (default: all)
# Every job is skipped if its output already exists, so the script can be rerun or split over two GPUs:
#   queue_regeneration.sh 0 short   and   queue_regeneration.sh 1 complex
# N structures: 450 for CDK2-only inputs; complexes with cyclin A use N_COMPLEX (default 96; raise it if the timing allows).
set -u
GPU=$1; WHAT=${2:-all}; N_COMPLEX=${N_COMPLEX:-96}; BATCH_COMPLEX=${BATCH_COMPLEX:-5}
cd "${CDK2_RUNS:?set CDK2_RUNS to the folder that holds alphafold3/ boltz2/ bioemu2/ trajectories/}"
# BIOEMU_PYTHON: the python of the environment that provides bioemu2.
BIOEMU_PYTHON=${BIOEMU_PYTHON:?set BIOEMU_PYTHON to the python of the bioemu2 environment}
export CUDA_VISIBLE_DEVICES=$GPU
BPY=$BIOEMU_PYTHON
bioemu() {  # name n batch
  [ -f bioemu2/$1_$2/samples.xtc ] && { echo "skip bioemu2 $1"; return; }
  $BPY code/sample_bioemu2.py input/bioemu2_$1.yaml bioemu2/$1_$2 $2 $3 0 > logs/bioemu2_$1_$2.log 2>&1; echo "bioemu2 $1: exit $? at $(date +%T)"
}
boltz() {   # name yaml : 18 seeds x 25 = 450
  for s in $(seq 0 17); do
    out=boltz2/$1_450/seed_$(printf %02d $s)
    [ "$(find $out -name '*_model_*.pdb' 2>/dev/null | wc -l)" -ge 25 ] && continue
    "${BOLTZ:-boltz}" predict $2 --out_dir $out --no_kernels --max_msa_seqs 1024 \
      --diffusion_samples 25 --max_parallel_samples 5 --seed $s --output_format pdb --override >> logs/boltz2_$1_450.log 2>&1
  done; echo "boltz2 $1: $(find boltz2/$1_450 -name '*_model_*.pdb' | wc -l) structures at $(date +%T)"
}
if [ $WHAT != complex ]; then
  bioemu pT160 450 10
  bioemu ATP_Mg 450 10
  boltz pT160 input/cdk2_pT160.yaml
  # Removed 2026-12-13: the 1.5 us (8 x 15 x 100 ns) trajectories are not rerun; the results from the hackathon are used.
  # (was: traj_bioemu2.py trajectories/x0_1FIN_A.pdb trajectories/apo_1FIN_100ns_x15 8 100 15 0)
fi
if [ $WHAT != short ]; then
  bioemu cyclinA $N_COMPLEX $BATCH_COMPLEX
  bioemu cyclinA_pT160 $N_COMPLEX $BATCH_COMPLEX
  bioemu all_cofactors $N_COMPLEX $BATCH_COMPLEX
fi
echo "queue $WHAT on GPU $GPU finished at $(date +%T)"
