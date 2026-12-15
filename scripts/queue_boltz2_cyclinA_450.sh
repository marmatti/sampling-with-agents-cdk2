#!/bin/bash
# Boltz2 with cyclin A: CDK2 + cyclin A, and CDK2 pT160 + cyclin A, 450 structures each (18 seeds x 25 diffusion samples),
# to match bioemu2/cyclinA_450 and bioemu2/cyclinA_pT160_450.  Same Boltz2 settings as the other 450 runs
# (alignment capped at 1,024 rows, cuEquivariance kernels off), but fewer samples in parallel: the complex is 555 residues
# on a 10 GB GPU, so each seed is tried with 2 parallel samples and retried with 1 if it does not give 25 structures.
#
# usage: queue_boltz2_cyclinA_450.sh GPU_INDEX CONDITION [WAIT_PID ...]
#   CONDITION is cyclinA or cyclinA_pT160; WAIT_PIDs are waited for (not killed) before the first seed starts.
# A seed that already has its 25 structures is skipped, so rerunning this script resumes an interrupted run.
set -u
GPU=$1; COND=$2; shift 2
cd "${CDK2_RUNS:?set CDK2_RUNS to the folder that holds alphafold3/ boltz2/ bioemu2/ trajectories/}"
for p in "$@"; do tail --pid=$p -f /dev/null; done
BOLTZ="${BOLTZ:-boltz}"
LOG=logs/boltz2_${COND}_450.log
echo "boltz2 $COND on GPU $GPU: start $(date +%F_%T)" >> $LOG
for s in $(seq 0 17); do
  out=boltz2/${COND}_450/seed_$(printf %02d $s)
  n() { find $out -name '*_model_*.pdb' 2>/dev/null | wc -l; }
  for par in 2 1; do
    [ "$(n)" -ge 25 ] && break
    CUDA_VISIBLE_DEVICES=$GPU $BOLTZ predict input/cdk2_${COND}.yaml --out_dir $out --no_kernels \
      --max_msa_seqs 1024 --diffusion_samples 25 --max_parallel_samples $par --seed $s --output_format pdb --override >> $LOG 2>&1
    echo "seed $s (parallel $par): $(n) structures at $(date +%T)" >> $LOG
  done
done
echo "boltz2 $COND: $(find boltz2/${COND}_450 -name '*_model_*.pdb' | wc -l) structures at $(date +%F_%T)" >> $LOG
