#!/bin/bash
# BioEmu2 with one ligand only: CDK2 + ATP, and CDK2 + Mg (450 structures each, same settings as the ATP + Mg run).
# usage: queue_single_ligand.sh GPU_INDEX      Each job is skipped if its samples.xtc exists; an interrupted job resumes.
set -u
GPU=$1
cd "${CDK2_RUNS:?set CDK2_RUNS to the folder that holds alphafold3/ boltz2/ bioemu2/ trajectories/}"
# BIOEMU_PYTHON: the python of the environment that provides bioemu2.
BIOEMU_PYTHON=${BIOEMU_PYTHON:?set BIOEMU_PYTHON to the python of the bioemu2 environment}
export CUDA_VISIBLE_DEVICES=$GPU
BPY=$BIOEMU_PYTHON
for name in ATP Mg; do
  [ -f bioemu2/${name}_450/samples.xtc ] && { echo "skip bioemu2 $name"; continue; }
  $BPY code/sample_bioemu2.py input/bioemu2_$name.yaml bioemu2/${name}_450 450 10 0 > logs/bioemu2_${name}_450.log 2>&1; echo "bioemu2 $name: exit $? at $(date +%T)"
done
echo "single-ligand queue on GPU $GPU finished at $(date +%T)"
