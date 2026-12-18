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
#ifndef PREFILL
#if defined(__APPLE__) && defined(__aarch64__)
#define PREFILL 32
#else
#define PREFILL 8
#endif
#endif
_Static_assert(PREFILL >= 1 && PREFILL <= 32, "PREFILL must be 1..32");
static inline int8_t nearest(float v) { return (int8_t)__builtin_nearbyintf(v); }
#ifdef __APPLE__
#include <dispatch/dispatch.h>
#elif !defined(_OPENMP)
#error "Enable OpenMP for llm-fast on Linux"
#endif

/* Both backends return only after all output ranges are complete. */
static void parallel(int count, void *arg, void (*fn)(void *, size_t)) {
    if (count == 1) fn(arg,0);
    else {
#ifdef __APPLE__
        dispatch_apply_f(count,DISPATCH_APPLY_AUTO,arg,fn);
#else
#pragma omp parallel for num_threads(count) schedule(static)
        for (int i=0; i<count; i++) fn(arg,i);
#endif
    }
}
#else
#define PREFILL 1
#endif

typedef struct {
    const int8_t *rows;
    float *out;
    int count, cols, stride, lanes;
    _Alignas(64) int8_t vec[PREFILL][F];
    float scales[PREFILL][F/32];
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
        /* Keep the row hot across adjacent prompt positions. The last
         * group may be partial. Decode always has just one active lane. */
#ifdef EFI
        p->out[i] = row_dot(r,p->vec[0],p->scales[0],p->cols);
#else
        for (int t=0; t<p->lanes; t++) {
            float *out = p->out + t*p->count;
#if defined(__AVX2__)
            const int8_t *ahead = i+1 < end ? r+p->cols : r;
            out[i] = row_dot(r,p->vec[t],p->scales[t],p->cols,ahead);
#else
            out[i] = row_dot(r,p->vec[t],p->scales[t],p->cols);
#endif
        }
#endif
    }
}

#ifdef EFI
static const Byte *project(const Byte *w, float *out, const float *in, int rows, int cols) {
    enum { t = 0 };
    Projection p;
#else
static const Byte *project(const Byte *w, float *out, const float *in, int rows, int cols,
                           int lanes) {
    static Projection p;
    p.lanes = lanes;
#endif
    p.rows = (const int8_t *)w;
    p.out = out;
    p.count = rows;
    p.cols = cols;
    p.stride = cols + cols/32*scale_bytes;

    /* Quantize each input once for all rows. Use the default nearest-even
     * rounding mode. Tiny blocks must be normalized before scaling. */
#ifndef EFI
    for (int t=0; t<lanes; t++, in+=cols)
#endif
    for (int j=0; j<cols; j+=32) {
        float peak = peak32(in+j);
        p.scales[t][j/32] = peak*(1.f/127);
        if (peak >= 0x1p-121f) {
            float mul = 127/peak;
            for (int i=j; i<j+32; i++)
                p.vec[t][i] = nearest(in[i]*mul);
        } else {
            for (int i=j; i<j+32; i++)
                p.vec[t][i] = peak ? nearest(in[i]/peak*127) : 0;
        }
    }
#ifdef EFI
    if (threads == 1) multiply(&p,0);
    else dispatch_efi(&p);
#else
    parallel(threads,&p,multiply);
#endif
    return w + rows*p.stride;
}
