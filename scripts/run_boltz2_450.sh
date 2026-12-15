#!/bin/bash
# 450 apo CDK2 structures with Boltz2: 18 seeds x 25 diffusion samples.
# Alignment capped at 1,024 sequences and cuEquivariance kernels off, so it fits a 10 GB GPU.
cd "${CDK2_RUNS:?set CDK2_RUNS to the folder that holds alphafold3/ boltz2/ bioemu2/ trajectories/}"
for s in $(seq 0 17); do
  out=boltz2/apo_450/seed_$(printf %02d $s)
  [ "$(find $out -name '*_model_*.pdb' 2>/dev/null | wc -l)" -ge 25 ] && continue
  "${BOLTZ:-boltz}" predict input/cdk2_apo.yaml --out_dir $out --no_kernels \
    --max_msa_seqs 1024 --diffusion_samples 25 --max_parallel_samples 5 --seed $s --output_format pdb --override
  echo "seed $s done: $(find $out -name '*_model_*.pdb' | wc -l) structures at $(date +%T)"
done
