#!/bin/bash
#SBATCH --job-name=heat-scale
#SBATCH --partition=el8
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=1
#SBATCH --gres=gpu:6
#SBATCH --mem=64G
#SBATCH --time=00:30:00
#SBATCH --output=heat-scale-%j.log
set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
source ./load_modules.sh
mkdir -p "$HOME/scratch/heat_project"
CSV="heat-results-${SLURM_JOB_ID}.csv"
echo 'Study,Storage,Nodes,Mode,Ranks,Rows,Cols,Steps,LoopSeconds,ComputeSeconds,MPISeconds,GPUHaloSeconds,GPUSetupSeconds,GPUDownloadSeconds,WriteSeconds,ReadSeconds,WriteMiBs,ReadMiBs,Sum,L2Squared,WeightedSum,SerialMaxError,Result' > "$CSV"
case "$SLURM_JOB_NUM_NODES" in
    1) list=(1 2 4) ;;
    2) list=(8) ;;
    4) list=(16) ;;
    *) echo 'Unsupported node count'; exit 1 ;;
esac
for study in strong weak; do
    for ranks in "${list[@]}"; do
        rows=8192
        [[ "$study" == weak ]] && rows=$((1024*ranks))
        for mode in cpu gpu; do
            [[ "$mode" == cpu && "$ranks" == 1 ]] && runmode=serial || runmode="$mode"
            file="$HOME/scratch/heat_project/scale-${SLURM_JOB_ID}-${study}-${mode}-${ranks}.bin"
            echo "RUN $study $runmode $ranks ranks $rows x 4096"
            # Do not remove an unexpected existing file: the program opens exclusively.
            output=$(mpirun --map-by ppr:4:node --bind-to core -np "$ranks" ./heat_diffusion "$runmode" "$rows" 4096 100 "$file" 2>&1) || { echo "$output"; exit 1; }
            echo "$output"
            echo "$output" | grep -q '^SUCCESS$'
            echo "$output" | awk -v study="$study" -v nodes="$SLURM_JOB_NUM_NODES" '/^RESULT,/ {sub(/^RESULT,/, ""); print study ",ParallelDisk," nodes "," $0}' >> "$CSV"
        done
    done
done
echo "All scaling runs finished. $CSV"
