#ifndef HEAT_CPU_H
#define HEAT_CPU_H
#include <stddef.h>
#include <stdint.h>

/* Row 0 and row n+1 are ghost rows. Physical edges are fixed at zero. */
static inline float initial_value(int64_t y, int x, int64_t rows, int cols) {
    if (y == 0 || y == rows-1 || x == 0 || x == cols-1) return 0.0f;
    if (y >= rows/4 && y < rows/2 && x >= cols/4 && x < cols/2) return 100.0f;
    if (y >= rows*5/8 && y < rows*7/8 && x >= cols*5/8 && x < cols*7/8) return 50.0f;
    return 0.0f;
}

static inline void cpu_step(const float *a, float *b, int n, int cols,
                            int64_t first, int64_t rows) {
    for (int y=1; y<=n; ++y) {
        size_t k=(size_t)y*cols;
        int64_t gy=first+y-1;
        if (gy==0 || gy==rows-1) {
            for (int x=0; x<cols; ++x) b[k+x]=0.0f;
            continue;
        }
        b[k]=b[k+cols-1]=0.0f;
        for (int x=1; x<cols-1; ++x) {
            size_t i=k+x;
            b[i]=0.5f*a[i]+0.125f*(a[i-cols]+a[i+cols]+a[i-1]+a[i+1]);
        }
    }
}
#endif
