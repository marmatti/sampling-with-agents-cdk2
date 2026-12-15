#!/bin/bash
# GPU 0: the cyclin A complexes. They only fit a 10 GB card with the alignment capped at 512 rows
# and half-precision (bf16-mixed) trunk embedding; batch size 5.
cd "${CDK2_RUNS:?set CDK2_RUNS to the folder that holds alphafold3/ boltz2/ bioemu2/ trajectories/}"
# BIOEMU_PYTHON: the python of the environment that provides bioemu2.
BIOEMU_PYTHON=${BIOEMU_PYTHON:?set BIOEMU_PYTHON to the python of the bioemu2 environment}
export CUDA_VISIBLE_DEVICES=0 BIOEMU_MSA_ROWS=512 BIOEMU_PRECISION=bf16-mixed
run() {  # name n
  [ -f bioemu2/$1_$2/samples.xtc ] && { echo "skip $1"; return; }
  $BIOEMU_PYTHON code/sample_bioemu2.py input/bioemu2_$1.yaml bioemu2/$1_$2 $2 5 0 > logs/bioemu2_$1_$2.log 2>&1; echo "bioemu2 $1 $2: exit $? at $(date +%T)"
}
run cyclinA 96
run cyclinA_pT160 96
run all_cofactors 450
echo "GPU 0 queue finished at $(date +%F_%T)"
