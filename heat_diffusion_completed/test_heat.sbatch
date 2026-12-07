#!/bin/bash
#SBATCH --job-name=heat-test
#SBATCH --partition=el8
#SBATCH --nodes=1
#SBATCH --ntasks=4
#SBATCH --cpus-per-task=1
#SBATCH --gres=gpu:6
#SBATCH --mem=32G
#SBATCH --time=00:15:00
#SBATCH --output=heat-test-%j.log
set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
source ./load_modules.sh
nvidia-smi -L
mkdir -p "$HOME/scratch/heat_project"
for ranks in 1 2 4; do
    for mode in cpu gpu; do
        [[ "$mode" == cpu && "$ranks" == 1 ]] && runmode=serial || runmode="$mode"
        echo "TEST $runmode $ranks ranks"
        mpirun --map-by ppr:4:node --bind-to core -np "$ranks" ./heat_diffusion "$runmode" 128 192 30 "$HOME/scratch/heat_project/test-${SLURM_JOB_ID}-${mode}-${ranks}.bin" --check
    done
done
echo 'All 6 correctness tests finished.'
