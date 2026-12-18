#include <immintrin.h>

static inline float peak32(const float *x) {
    __m256 peak = _mm256_setzero_ps();
    for (int i=0; i<32; i+=8)
        peak = _mm256_max_ps(peak,_mm256_andnot_ps(_mm256_set1_ps(-0.f),_mm256_loadu_ps(x+i)));
    __m128 m = _mm_max_ps(_mm256_castps256_ps128(peak),_mm256_extractf128_ps(peak,1));
    m = _mm_max_ps(m,_mm_movehl_ps(m,m));
    return _mm_cvtss_f32(_mm_max_ss(m,_mm_shuffle_ps(m,m,1)));
}

/* Put the weight's sign on the activation, which never equals -128.
   Even a pair of -128 weights gives at most 2*128*127, so maddubs is exact. */
static inline __attribute__((always_inline)) __m256i dot32(const int8_t *r, const int8_t *vec) {
    __m256i w = _mm256_loadu_si256((const __m256i *)r);
    __m256i x = _mm256_loadu_si256((const __m256i *)vec);
    __m256i pairs = _mm256_maddubs_epi16(_mm256_abs_epi8(w), _mm256_sign_epi8(x,w));
    return _mm256_madd_epi16(pairs, _mm256_set1_epi16(1));
}

static inline __attribute__((always_inline)) float row_dot(const int8_t *r, const int8_t *vec,
                                                           const float *scales, int cols,
                                                           const int8_t *ahead) {
    const int8_t *end = r + cols;
    __m128 acc = _mm_setzero_ps();
    for (int j=0; j<cols; j+=128) {
        /* Stream both cache lines of the next row while using this one. */
        _mm_prefetch((const char *)(ahead+j),_MM_HINT_T0);
        _mm_prefetch((const char *)(ahead+j+64),_MM_HINT_T0);
        __m256i ab = _mm256_hadd_epi32(dot32(r+j,vec+j), dot32(r+j+32,vec+j+32));
        __m256i cd = _mm256_hadd_epi32(dot32(r+j+64,vec+j+64), dot32(r+j+96,vec+j+96));
        /* Each 128-bit half now holds one partial sum per block. */
        __m256i halves = _mm256_hadd_epi32(ab,cd);
        __m128i dots = _mm_add_epi32(_mm256_castsi256_si128(halves),
                                     _mm256_extracti128_si256(halves,1));
        int b = j/32;
        __m128 w = scale_bytes == 2
            ? _mm_cvtph_ps(_mm_loadl_epi64((const __m128i *)(end + 2*b)))
            : _mm_loadu_ps((const float *)end + b);
        acc = _mm_fmadd_ps(_mm_cvtepi32_ps(dots), _mm_mul_ps(w,_mm_loadu_ps(scales+b)), acc);
    }
    acc = _mm_hadd_ps(acc,acc);
    return _mm_cvtss_f32(_mm_hadd_ps(acc,acc));
}
