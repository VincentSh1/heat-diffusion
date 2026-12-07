#ifndef CLOCKCYCLE_H
#define CLOCKCYCLE_H
#include <stdint.h>
#if defined(__powerpc__) || defined(__powerpc64__) || defined(__PPC__) || defined(_ARCH_PPC)
static inline uint64_t clock_now(void) {
    unsigned int tbl,tbu0,tbu1;
    do {
        __asm__ __volatile__("mftbu %0" : "=r"(tbu0));
        __asm__ __volatile__("mftb %0" : "=r"(tbl));
        __asm__ __volatile__("mftbu %0" : "=r"(tbu1));
    } while(tbu0!=tbu1);
    return ((uint64_t)tbu0<<32)|tbl;
}
#define CLOCK_HZ 512000000.0
#else
/* Only for local CPU testing; AiMOS uses the POWER9 timebase above. */
#include <time.h>
static inline uint64_t clock_now(void) {
    struct timespec t; clock_gettime(CLOCK_MONOTONIC,&t);
    return (uint64_t)t.tv_sec*1000000000ULL+(uint64_t)t.tv_nsec;
}
#define CLOCK_HZ 1000000000.0
#endif
static inline double elapsed(uint64_t start) { return (clock_now()-start)/CLOCK_HZ; }
#endif
