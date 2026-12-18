/* The Q8 checkpoint stores each row followed by its scales.
 * Split work between complete rows; a row's reduction never spans workers. */
static int threads;
#if defined(EFI)
#include "efi_fast.h"
#elif defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
#include "neon.h"
#elif defined(__AVX2__) && defined(__FMA__) && defined(__F16C__)
#include "avx2.h"
#else
#error "llm-fast needs AArch64 DotProd or x86-64 AVX2, FMA and F16C"
#endif
#ifndef EFI
static inline int8_t nearest(float v) { return (int8_t)__builtin_nearbyintf(v); }
#ifdef __APPLE__
#include <dispatch/dispatch.h>
#elif !defined(_OPENMP)
#error "Enable OpenMP for llm-fast on Linux"
#endif
#endif

typedef struct {
    const int8_t *rows;
    float *out;
    int count, cols, stride;
    _Alignas(64) int8_t vec[F];
    float scales[F/32];
} Projection;

/* Spend code space on the inner loop while keeping GCC's CLI small. */
#if defined(__GNUC__) && !defined(__clang__) && defined(__AVX2__)
__attribute__((optimize("O3")))
#endif
static void multiply(void *arg, size_t part) {
    const Projection *p = arg;
    int start = p->count * part / threads;
    int end = p->count * (part+1) / threads;
    const int8_t *r = p->rows + start*p->stride;
    for (int i=start; i<end; i++, r+=p->stride) {
#if defined(__AVX2__) && !defined(EFI)
        const int8_t *ahead = i+1 < end ? r+p->stride : r;
        p->out[i] = row_dot(r,p->vec,p->scales,p->cols,ahead);
#else
        p->out[i] = row_dot(r,p->vec,p->scales,p->cols);
#endif
    }
}

static const Byte *project(const Byte *w, float *out, const float *in, int rows, int cols) {
    Projection p;
    p.rows = (const int8_t *)w;
    p.out = out;
    p.count = rows;
    p.cols = cols;
    p.stride = cols + cols/32*scale_bytes;

    /* Quantize each input once for all rows. Use the default nearest-even
     * rounding mode. Tiny blocks must be normalized before scaling. */
    for (int j=0; j<cols; j+=32) {
        float peak = peak32(in+j);
        p.scales[j/32] = peak*(1.f/127);
        if (peak >= 0x1p-121f) {
            float mul = 127/peak;
            for (int i=j; i<j+32; i++)
                p.vec[i] = nearest(in[i]*mul);
        } else {
            for (int i=j; i<j+32; i++)
                p.vec[i] = peak ? nearest(in[i]/peak*127) : 0;
        }
    }
    if (threads == 1) multiply(&p,0);
    else {
#ifdef EFI
        dispatch_efi(&p);
#elif defined(__APPLE__)
        dispatch_apply_f(threads,DISPATCH_APPLY_AUTO,&p,multiply);
#else
#pragma omp parallel for num_threads(threads) schedule(static)
        for (int i=0; i<threads; i++) multiply(&p,i);
#endif
    }
    return w + rows*p.stride;
}
