#include <cuda_runtime.h>
#include <stdint.h>
#include <stddef.h>
#include "heat_gpu.h"
static float *a=0,*b=0;
static int nrows=0,ncols=0;
static cudaError_t last_error=cudaSuccess;
#define CUDA(call) do { last_error=(call); if(last_error!=cudaSuccess) return 1; } while(0)
extern "C" const char *gpu_error(void) { return cudaGetErrorString(last_error); }

__global__ void stencil(const float *a,float *b,int n,int cols,int64_t first,int64_t rows) {
    size_t count=(size_t)n*cols;
    size_t step=(size_t)blockDim.x*gridDim.x;
    for(size_t j=(size_t)blockIdx.x*blockDim.x+threadIdx.x;j<count;j+=step) {
        int y=(int)(j/cols),x=(int)(j%cols);
        size_t i=j+cols;
        int64_t gy=first+y;
        if(gy==0 || gy==rows-1 || x==0 || x==cols-1) b[i]=0.0f;
        else b[i]=0.5f*a[i]+0.125f*(a[i-cols]+a[i+cols]+a[i-1]+a[i+1]);
    }
}
extern "C" int gpu_init(int device,int n,int cols,const float *host) {
    int count=0;
    CUDA(cudaGetDeviceCount(&count));
    if(device<0 || device>=count) { last_error=cudaErrorInvalidDevice; return 1; }
    CUDA(cudaSetDevice(device));
    nrows=n; ncols=cols;
    size_t bytes=((size_t)n+2)*cols*sizeof(float);
    CUDA(cudaMalloc((void**)&a,bytes));
    CUDA(cudaMalloc((void**)&b,bytes));
    CUDA(cudaMemcpy(a,host,bytes,cudaMemcpyHostToDevice));
    CUDA(cudaMemset(b,0,bytes));
    CUDA(cudaDeviceSynchronize());
    return 0;
}
extern "C" int gpu_edges(float *first,float *last) {
    size_t bytes=(size_t)ncols*sizeof(float);
    CUDA(cudaMemcpy(first,a+ncols,bytes,cudaMemcpyDeviceToHost));
    CUDA(cudaMemcpy(last,a+(size_t)nrows*ncols,bytes,cudaMemcpyDeviceToHost));
    return 0;
}
extern "C" int gpu_ghosts(const float *top,const float *bottom) {
    size_t bytes=(size_t)ncols*sizeof(float);
    CUDA(cudaMemcpy(a,top,bytes,cudaMemcpyHostToDevice));
    CUDA(cudaMemcpy(a+((size_t)nrows+1)*ncols,bottom,bytes,cudaMemcpyHostToDevice));
    return 0;
}
extern "C" int gpu_step(int64_t first,int64_t rows) {
    size_t count=(size_t)nrows*ncols;
    size_t blocks=(count+255)/256;
    if(blocks>65535) blocks=65535;
    stencil<<<(unsigned)blocks,256>>>(a,b,nrows,ncols,first,rows);
    CUDA(cudaGetLastError());
    CUDA(cudaDeviceSynchronize());
    float *tmp=a; a=b; b=tmp;
    return 0;
}
extern "C" int gpu_download(float *host) {
    CUDA(cudaMemcpy(host,a,((size_t)nrows+2)*ncols*sizeof(float),cudaMemcpyDeviceToHost));
    return 0;
}
extern "C" int gpu_destroy(void) {
    CUDA(cudaFree(a)); CUDA(cudaFree(b)); a=b=0; return 0;
}
