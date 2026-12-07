#!/bin/bash
#SBATCH --job-name=heat-nvme
#SBATCH --partition=el8
#SBATCH --nodes=1
#SBATCH --ntasks=4
#SBATCH --cpus-per-task=1
#SBATCH --gres=gpu:6,nvme
#SBATCH --mem=64G
#SBATCH --time=00:20:00
#SBATCH --output=heat-nvme-%j.log
set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
source ./load_modules.sh
srun -n 1 true
NVME="/mnt/nvme/uid_${SLURM_JOB_UID:-$(id -u)}/job_${SLURM_JOB_ID}"
ls -ld "$NVME"
CSV="heat-nvme-${SLURM_JOB_ID}.csv"
echo 'Study,Storage,Nodes,Mode,Ranks,Rows,Cols,Steps,LoopSeconds,ComputeSeconds,MPISeconds,GPUHaloSeconds,GPUSetupSeconds,GPUDownloadSeconds,WriteSeconds,ReadSeconds,WriteMiBs,ReadMiBs,Sum,L2Squared,WeightedSum,SerialMaxError,Result' > "$CSV"
for ranks in 1 2 4; do
    echo "NVME comparison $ranks ranks"
    output=$(mpirun --map-by ppr:4:node --bind-to core -np "$ranks" ./heat_diffusion gpu 8192 4096 100 "$NVME/heat-${SLURM_JOB_ID}-${ranks}.bin" 2>&1) || { echo "$output"; exit 1; }
    echo "$output"
    echo "$output" | grep -q '^SUCCESS$'
    echo "$output" | awk '/^RESULT,/ {sub(/^RESULT,/, ""); print "strong,NVMe,1," $0}' >> "$CSV"
done
echo "NVMe comparison finished. $CSV"
