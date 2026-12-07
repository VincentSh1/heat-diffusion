/* Portable test: emulate row-decomposed ranks, compare to independent serial reference. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "../heat_cpu.h"

static int test(int rows,int cols,int ranks,int steps) {
    int n=rows/ranks;
    size_t cells=(size_t)rows*cols;
    size_t chunk=((size_t)n+2)*cols;
    float *a=calloc(cells,sizeof(float)),*b=calloc(cells,sizeof(float));
    float *p=calloc((size_t)ranks*chunk,sizeof(float)),*q=calloc((size_t)ranks*chunk,sizeof(float));
    if(!a||!b||!p||!q) return 1;
    /* Nontrivial pattern includes hot cells adjacent to rank boundaries. */
    for(int y=1;y<rows-1;y++) for(int x=1;x<cols-1;x++)
        a[(size_t)y*cols+x]=(float)((y*17+x*13)%101);
    for(int r=0;r<ranks;r++) memcpy(p+(size_t)r*chunk+cols,a+(size_t)r*n*cols,(size_t)n*cols*sizeof(float));
    for(int it=0;it<steps;it++) {
        for(int y=1;y<rows-1;y++) for(int x=1;x<cols-1;x++) {
            size_t i=(size_t)y*cols+x;
            b[i]=(float)(0.5*(double)a[i]+0.125*((double)a[i-cols]+a[i+cols]+a[i-1]+a[i+1]));
        }
        float *tmp=a;a=b;b=tmp;
        for(int r=0;r<ranks;r++) {
            float *local=p+(size_t)r*chunk;
            if(r>0) memcpy(local,p+(size_t)(r-1)*chunk+(size_t)n*cols,(size_t)cols*sizeof(float));
            if(r<ranks-1) memcpy(local+(size_t)(n+1)*cols,p+(size_t)(r+1)*chunk+cols,(size_t)cols*sizeof(float));
        }
        for(int r=0;r<ranks;r++) cpu_step(p+(size_t)r*chunk,q+(size_t)r*chunk,n,cols,(int64_t)r*n,rows);
        tmp=p;p=q;q=tmp;
    }
    double error=0;
    for(int r=0;r<ranks;r++) for(int i=0;i<n*cols;i++) {
        double d=fabs((double)p[(size_t)r*chunk+cols+i]-a[(size_t)r*n*cols+i]); if(d>error) error=d;
    }
    printf("%dx%d simulated ranks=%d steps=%d max_error=%.9g %s\n",rows,cols,ranks,steps,error,error<=1e-4?"PASS":"FAIL");
    free(a);free(b);free(p);free(q);return error>1e-4;
}
int main(void) {
    int fail=0;
    for(int r=1;r<=16;r*=2) fail|=test(32,47,r,30);
    fail|=test(4,5,4,3); /* one owned row per rank */
    return fail;
}
