#include <arm_neon.h>

static inline float peak32(const float *x) {
    float32x4_t peak = vdupq_n_f32(0);
    for (int i=0; i<32; i+=4)
        peak = vmaxq_f32(peak,vabsq_f32(vld1q_f32(x+i)));
    return vmaxvq_f32(peak);
}

/* Four independent partial sums of eight signed byte products. */
static inline int32x4_t dot32(const int8_t *a, const int8_t *b) {
    int32x4_t d = vdotq_s32(vdupq_n_s32(0),vld1q_s8(a),vld1q_s8(b));
    return vdotq_s32(d,vld1q_s8(a+16),vld1q_s8(b+16));
}

static inline float row_dot(const int8_t *r, const int8_t *vec, const float *scales, int cols) {
    const int8_t *end = r + cols;
    float32x4_t acc = vdupq_n_f32(0);
    for (int j=0; j<cols; j+=128) {
        int32x4_t ab = vpaddq_s32(dot32(r+j,vec+j), dot32(r+j+32,vec+j+32));
        int32x4_t cd = vpaddq_s32(dot32(r+j+64,vec+j+64), dot32(r+j+96,vec+j+96));
        float32x4_t dots = vcvtq_f32_s32(vpaddq_s32(ab,cd));
        int b = j/32;
        float32x4_t w = scale_bytes == 2
            ? vcvt_f32_f16(vld1_f16((const float16_t *)end + b))
            : vld1q_f32((const float *)end + b);
        acc = vfmaq_f32(acc,dots,vmulq_f32(w,vld1q_f32(scales+b)));
    }
    return vaddvq_f32(acc);
}
