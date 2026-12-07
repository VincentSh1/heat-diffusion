MPI_CC = mpixlc
NVCC = nvcc
CFLAGS = -O3
CUDA_HOME ?= $(shell dirname $$(dirname $$(command -v $(NVCC))))
CUDA_LIB_DIR ?= $(CUDA_HOME)/lib64

.PHONY: all clean cpu
all: heat_diffusion

heat_mpi.o: heat_mpi.c heat_cpu.h heat_gpu.h clockcycle.h
	$(MPI_CC) $(CFLAGS) -c $< -o $@

heat_gpu.o: heat_gpu.cu heat_gpu.h
	$(NVCC) -O3 -arch=sm_70 -c $< -o $@

heat_diffusion: heat_mpi.o heat_gpu.o
	$(MPI_CC) $(CFLAGS) $^ -o $@ -L$(CUDA_LIB_DIR) -lcudart -lstdc++ -lm

cpu: heat_diffusion_cpu
heat_diffusion_cpu: heat_mpi.c heat_cpu.h heat_gpu.h clockcycle.h
	$(MPI_CC) $(CFLAGS) -DNO_CUDA heat_mpi.c -o $@ -lm

clean:
	rm -f heat_mpi.o heat_gpu.o heat_diffusion heat_diffusion_cpu
