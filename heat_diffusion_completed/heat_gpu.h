#ifndef HEAT_GPU_H
#define HEAT_GPU_H
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
/* All arrays use row-major storage with two ghost rows. */
int gpu_init(int device, int n, int cols, const float *host);
int gpu_edges(float *first, float *last);
int gpu_ghosts(const float *top, const float *bottom);
int gpu_step(int64_t global_first, int64_t global_rows);
int gpu_download(float *host);
int gpu_destroy(void);
const char *gpu_error(void);
#ifdef __cplusplus
}
#endif
#endif
