# 2D Heat Diffusion

Parallel 2D heat diffusion using MPI, CUDA, and MPI I/O on the AiMOS supercomputer. The project compares sequential CPU, MPI CPU, and MPI with CUDA implementations through strong and weak scaling experiments.

## Build

On the AiMOS frontend:

```bash
source ./load_modules.sh
make
```

## Correctness Testing

```bash
sbatch -p dcs-2024 --gres=gpu:4 --mem=4G --time=00:05:00 test_heat.sbatch
```

The script runs six configurations and compares the results against a serial CPU reference.

## Scaling Experiments

```bash
sbatch -p dcs-2024 -N 1 -n 4 --gres=gpu:4 --mem=8G --time=00:15:00 run_scaling.sbatch

sbatch -p dcs-2024 -N 2 -n 8 --gres=gpu:4 --mem=8G --time=00:15:00 run_scaling.sbatch

sbatch -p dcs-2024 -N 4 -n 16 --gres=gpu:4 --mem=8G --time=00:15:00 run_scaling.sbatch
```

## NVMe Experiments

```bash
sbatch -p dcs-2024 --gres=gpu:4,nvme --mem=8G --time=00:05:00 run_nvme.sbatch
```

## Results Verification

```bash
python3 verify_results.py heat-results-*.csv
```

All six correctness tests and 23 performance experiments completed successfully on AiMOS.
