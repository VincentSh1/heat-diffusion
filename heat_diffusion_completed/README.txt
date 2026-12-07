2D HEAT DIFFUSION WITH MPI, CUDA AND MPI I/O
AiMOS / POWER9 / NVIDIA V100

Algorithm
---------
The grid uses fixed zero outer boundaries and two asymmetric regions initially
set to 100 and 50. Each iteration computes a five-point explicit diffusion step
with coefficient alpha = 1/8:
  next[y,x] = 0.5*current[y,x] + 0.125*(north+south+west+east).
Row decomposition assigns equal contiguous row strips to ranks. Each strip has
one ghost row on each side. MPI_Irecv and MPI_Isend exchange boundary rows with
neighbors, followed by MPI_Waitall. All updates read the old grid and write the
new grid (double buffering). The MPI+CUDA mode uses one GPU per node-local rank,
keeps both grids resident on the GPU, and copies just the boundary rows between
host/device each iteration for MPI. It synchronizes each kernel before the next
iteration. No CUDA-aware MPI or overlap is assumed. Serial mode is the same CPU
algorithm with one MPI process, no inter-rank messages, and MPI initialization
outside the measured computation.

Build (on dcsfen01)
-------------------
  source ./load_modules.sh
  make
Alternative without CUDA: make cpu (produces heat_diffusion_cpu).
The compiler wrapper is mpixlc; CUDA is compiled separately by nvcc for sm_70.
Do not run production jobs on the frontend.

Test (from frontend, in the project directory)
----------------------------------------------
  sbatch test_heat.sbatch
  squeue -u $USER
  cat heat-test-JOBID.log
Expect 6 SUCCESS lines: serial/CPU and GPU with 1, 2 and 4 ranks. Each small run
compares every output cell with a serial CPU reference, requiring max absolute
error <= 1e-4, and checks an MPI I/O write/read round trip. GPU_MAPPING lines
show the node and selected GPU; ranks on the same node should use distinct IDs.

Example program syntax (inside a proper allocation)
  mpirun -np 4 ./heat_diffusion gpu 128 192 30 /path/to/new.bin --check
  ./heat_diffusion serial 128 192 30 - --check
Modes: serial (1 rank), cpu (MPI), gpu (MPI+CUDA).
Arguments: rows cols iterations checkpoint_path|- [--check].
Rows must be divisible by the rank count. The --check flag is intended for small
cases only (<=16M cells). '-' skips I/O. Otherwise the output path must not exist;
the file is created exclusively and deleted after a verified read-back. If a job
fails before cleanup, inspect and remove only its own checkpoint file.

Scaling (only after the small tests pass)
-----------------------------------------
  sbatch -N 1 -n 4 run_scaling.sbatch
  sbatch -N 2 -n 8 run_scaling.sbatch
  sbatch -N 4 -n 16 run_scaling.sbatch
Run jobs from this project directory. The scripts use el8 and reserve all 6 GPUs
per node, use 4 MPI ranks per node for multi-node jobs, and do not oversubscribe.
One-node runs use 1, 2, and 4 ranks; two-node runs use 8; four-node runs use 16.
Strong scaling: 8192 x 4096 grid, 100 iterations, all rank counts.
Weak scaling: 1024 rows per rank x 4096 columns, 100 iterations.
Both CPU and hybrid modes use the exact same grid, initialization, and steps.
Rank 1 CPU (serial) is the sequential baseline. Each study contains 10 runs,
for 20 total scaling records, with I/O measurements in every run.

Each batch writes its own heat-results-JOBID.csv and log. Expected CSV lines:
  1-node: 13 (12 measurements + header)
  2-node:  5 (4 measurements + header)
  4-node:  5 (4 measurements + header)
  python3 verify_results.py heat-results-*.csv
If rerunning, pass only one CSV per node count to avoid duplicate records.
Checks numerical diagnostics (sum, sum of squares, weighted sum) against CPU
and serial results. These diagnostics are not proof of cellwise equality;
small correctness jobs perform the full cellwise comparison.

Optional NVMe comparison (local single-node storage only)
---------------------------------------------------------
  sbatch run_nvme.sbatch
Three hybrid strong-scaling configurations (1, 2, 4 ranks) repeat on NVMe.
The same single-file checkpoint cannot be shared across nodes using node-local
NVMe, so all multi-node runs use shared scratch instead. NVMe results are stored
in heat-nvme-JOBID.csv (4 lines including header).

Measurements and report
------------------------
LoopSeconds = elapsed simulation-loop time on the slowest rank, excluding
allocation/initialization, GPU setup/download, final diagnostics and I/O.
ComputeSeconds, MPISeconds, GPUHaloSeconds = components on that same slowest
rank, including synchronous GPU launches, MPI waits, and GPU halo copies.
These phases can be added on the same rank; timer/control overhead is residual.
GPUSetupSeconds and GPUDownloadSeconds are separate maximum elapsed times.
WriteSeconds and ReadSeconds = slowest rank times for MPI I/O, including open
and close, plus set-size and sync for writes. Data transfer rate is total grid
MiB / elapsed seconds. Read immediately follows write, so reads may be cached;
do not claim physical disk bandwidth. The POWER9 timebase runs at 512 MHz.
For serial-vs-parallel compute speedup use the serial strong-scaling LoopSeconds
as the baseline. Weak scaling efficiency = T(1)/T(p) for each mode. For CPU vs
GPU comparisons also show overhead and GPU setup/final download separately;
do not confuse loop-only timing with end-to-end wall time.
Checkpoint layout is contiguous rows, native floats, using collective
MPI_File_write_at_all/read_at_all. I/O is outside the simulation-loop time.

Local testing status
--------------------
Portable CPU stencil tests passed for simulated 1, 2, 4, 8 and 16 ranks plus a
one-row-per-rank case, using an independent double-precision reference update.
  cc -O3 tests/test_cpu.c -o /tmp/test_heat_cpu -lm && /tmp/test_heat_cpu
MPI C syntax was checked against a local declaration shim, not a real MPI
installation. CUDA compilation, MPI communication, MPI I/O, GPU mapping,
performance and POWER9 timing must still be verified on AiMOS.
