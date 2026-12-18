/* Model-free checks of the two SIMD kernels against scalar arithmetic. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

static int scale_bytes;
#if defined(__aarch64__)
#include "../neon.h"
#else
#include "../avx2.h"
#endif

static unsigned sample(void) {
    static uint32_t state = 42;
    state = state * 1664525u + 1013904223u;
    return state >> 16;
}

int main(void) {
    /* Offset all three inputs so a vector-aligned load would be incorrect. */
    _Alignas(32) int8_t data[4+3072+96*4], input[1+3072];
    _Alignas(32) float factors[1+96];
    int8_t *r = data+4, *vec = input+1;
    float *scales = factors+1;
    for (int k=0; k<=32; k++) {
        for (int i=0; i<32; i++) scales[i] = i==k ? -99 : i;
        if (peak32(scales) != (k==32 ? 31 : 99)) {
            fprintf(stderr,"peak32 failed at lane %d\n",k);
            return 1;
        }
    }
    for (scale_bytes=2; scale_bytes<=4; scale_bytes+=2)
    for (int n=1024; n<=3072; n+=1024)
    for (int k=0; k<32; k++) {
        float a[4] = {0};
        for (int b=0; b<n/32; b++) {
            int dot = 0;
            for (int i=b*32; i<(b+1)*32; i++) {
                r[i] = k<2 ? -128 : (int)(sample()%256)-128;
                vec[i] = k<2 ? (k ? -127 : 127) : (int)(sample()%255)-127;
                dot += r[i]*vec[i];
            }
            scales[b] = sample()/65535.f;
            float w = ((int)sample()-32768)/32767.f;
            if (scale_bytes == 2) {
                /* Binary16 exponent 14 represents (1 + fraction) / 2. */
                uint16_t h = 0x3800 | (sample() & 1023);
                memcpy(r+n+2*b,&h,2);
                w = (1024 + (h & 1023))/2048.f;
            } else memcpy(r+n+4*b,&w,4);
            a[b%4] = fmaf(dot,w*scales[b],a[b%4]);
        }
        float want = (a[0]+a[1])+(a[2]+a[3]);
#if defined(__AVX2__)
        float got = row_dot(r,vec,scales,n,r);
#else
        float got = row_dot(r,vec,scales,n);
#endif
        if (got != want) {
            fprintf(stderr,"row_dot %d-byte scales, cols=%d, trial=%d: %a vs %a\n",
                    scale_bytes,n,k,got,want);
            return 1;
        }
    }
    puts("SIMD checks passed");
    return 0;
}
