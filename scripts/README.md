# Launch scripts

The shell scripts that actually produced the runs, kept as they were used, with
the machine-specific paths replaced by environment variables:

    CDK2_RUNS       the folder holding alphafold3/ boltz2/ bioemu2/ trajectories/
    BOLTZ           the boltz executable
    BIOEMU_PYTHON   the python of the environment that provides bioemu2
    BIOEMU_ENV      that environment's env.sh, where one is used

Each script skips work that is already finished — a Boltz2 seed whose folder
holds its 25 structures, a BioEmu2 run with a `samples.xtc`, a trajectory with a
checkpoint — so rerunning one resumes rather than starting again. Several wait
on a process id before they begin, which is how two GPUs were kept busy without
two jobs ever landing on the same card.

| script | what it runs |
|---|---|
| `run_boltz2_450.sh` | Boltz2, apo CDK2, 18 seeds × 25 samples |
| `queue_single_ligand.sh` | BioEmu2 with ATP only, then Mg only |
| `queue_boltz2_cyclinA_450.sh` | Boltz2 with cyclin A, with and without pT160 |
| `queue_regeneration.sh` | the rerun of the inputs first sampled at hackathon size |
| `run_gpu0_queue.sh`, `run_gpu1_queue.sh` | the two per-GPU queues |
| `run_traj_ATP_Mg_1HCK.sh` | the time-ordered runs from 1HCK with ATP and Mg |

The same steps are available as classes in `workflow/` (`Boltz2Runner`,
`BioEmu2Sampler`, `BioEmu2Trajectory`), which is what the notebooks use; these
scripts are the record of how the runs were actually queued.
