#!/bin/bash
# GPU 1, after the running BioEmu2 ATP + Mg job (PID given as $1): Boltz2 pT160 (18 seeds x 25), then the
# 1 ms trajectories (8 x 1000 steps x 1 us) from 1FIN chain A.
# The 1.5 us (8 x 15 x 100 ns) trajectories are NOT rerun (decided 2026-12-13): the hackathon results are used.
cd "${CDK2_RUNS:?set CDK2_RUNS to the folder that holds alphafold3/ boltz2/ bioemu2/ trajectories/}"
# BIOEMU_PYTHON: the python of the environment that provides bioemu2.
BIOEMU_PYTHON=${BIOEMU_PYTHON:?set BIOEMU_PYTHON to the python of the bioemu2 environment}
export CUDA_VISIBLE_DEVICES=1
[ -n "${1:-}" ] && tail --pid=$1 -f /dev/null
echo "bioemu2 ATP_Mg: $(ls bioemu2/ATP_Mg_450) at $(date +%T)"
for s in $(seq 0 17); do
  out=boltz2/pT160_450/seed_$(printf %02d $s)
  [ "$(find $out -name '*_model_*.pdb' 2>/dev/null | wc -l)" -ge 25 ] && continue
  "${BOLTZ:-boltz}" predict input/cdk2_pT160.yaml --out_dir $out --no_kernels --max_msa_seqs 1024 \
    --diffusion_samples 25 --max_parallel_samples 5 --seed $s --output_format pdb --override >> logs/boltz2_pT160_450.log 2>&1
done; echo "boltz2 pT160: $(find boltz2/pT160_450 -name '*_model_*.pdb' | wc -l) structures at $(date +%T)"
$BIOEMU_PYTHON code/traj_bioemu2.py trajectories/x0_1FIN_A.pdb trajectories/apo_1FIN_1us_x1000 8 1000 1000 0 > logs/traj_1us_x1000.log 2>&1
echo "1 ms trajectories: exit $? at $(date +%F_%T)"
