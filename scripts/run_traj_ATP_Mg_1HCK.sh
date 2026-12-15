#!/bin/bash
# 1 ms BioEmu2 trajectories with ATP and Mg2+ from 1HCK chain A (unanchored): 2 x 4 runs x 1000 steps x 1 us, one job per GPU,
# seeds 0 and 5000 (step i uses seed + i, so the two jobs never share a seed). Started detached (setsid nohup) on 2026-12-15, so the runs survive a closed terminal.
# Rerunning this script resumes both jobs from their last checkpoint (every 10 steps).
cd "${CDK2_RUNS:?set CDK2_RUNS to the folder that holds alphafold3/ boltz2/ bioemu2/ trajectories/}"
# BIOEMU_PYTHON: the python of the environment that provides bioemu2.
BIOEMU_PYTHON=${BIOEMU_PYTHON:?set BIOEMU_PYTHON to the python of the bioemu2 environment}
for g in 0 1; do
  half=$([ $g = 0 ] && echo a || echo b); seed=$([ $g = 0 ] && echo 0 || echo 5000)
  CUDA_VISIBLE_DEVICES=$g setsid nohup $BIOEMU_PYTHON code/traj_bioemu2_sys.py input/bioemu2_ATP_Mg.yaml trajectories/x0_1HCK_A_ATP_Mg.pdb \
    trajectories/ATP_Mg_1HCK_1us_x1000_$half 4 1000 1000 $seed > logs/traj_ATP_Mg_1HCK_$half.log 2>&1 < /dev/null &
  echo "GPU $g: job $half started, pid $!"
done
