/* x64 firmware can use SSE2 without the OS enabling AVX register state.
 * Use a blocking MP Services call. After ReadyToBoot, firmware may reject
 * asynchronous calls. Only the boot processor ever calls firmware services. */
#include <emmintrin.h>

static inline float peak32(const float *x) {
    __m128 m = _mm_setzero_ps();
    for (int i=0; i<32; i+=4)
        m = _mm_max_ps(m,_mm_andnot_ps(_mm_set1_ps(-0.f),_mm_loadu_ps(x+i)));
    m = _mm_max_ps(m,_mm_movehl_ps(m,m));
    return _mm_cvtss_f32(_mm_max_ss(m,_mm_shuffle_ps(m,m,1)));
}

static inline int8_t nearest(float v) {
    return (int8_t)_mm_cvtss_si32(_mm_set_ss(v));
}

static inline float row_dot(const int8_t *r, const int8_t *vec, const float *scales, int cols) {
    float sums[4] = {0};
    for (int j=0; j<cols; j+=32) {
        __m128i d = _mm_setzero_si128();
        for (int k=j; k<j+32; k+=16) {
            __m128i a = _mm_loadu_si128((const __m128i *)(r+k));
            __m128i b = _mm_loadu_si128((const __m128i *)(vec+k));
            __m128i sa = _mm_cmpgt_epi8(_mm_setzero_si128(),a);
            __m128i sb = _mm_cmpgt_epi8(_mm_setzero_si128(),b);
            d = _mm_add_epi32(d,_mm_madd_epi16(_mm_unpacklo_epi8(a,sa),_mm_unpacklo_epi8(b,sb)));
            d = _mm_add_epi32(d,_mm_madd_epi16(_mm_unpackhi_epi8(a,sa),_mm_unpackhi_epi8(b,sb)));
        }
        d = _mm_add_epi32(d,_mm_srli_si128(d,8));
        d = _mm_add_epi32(d,_mm_srli_si128(d,4));
        int block = j/32;
        sums[block%4] += _mm_cvtsi128_si32(d)*(scale(r+cols,block)*scales[block]);
    }
    return (sums[0]+sums[1])+(sums[2]+sums[3]);
}

typedef struct {
    Status (*count)(void *, size_t *, size_t *);
    void *info;
    Status (*start)(void *, void (*)(void *), Byte, void *, size_t, void *, size_t **);
} MPServices;

static MPServices *mp;
static unsigned claimed;
static void multiply(void *, size_t);

static void init_workers(void) {
    static const uint32_t guid[] = {0x3fdda605,0x4f46a76e,0xf41229ad,0x083d1b53};
    size_t total, enabled;
    void *service;
    threads = 1;
    if (!uefi->boot->locate(guid,NULL,&service)) {
        mp = service;
        if (!mp->count(mp,&total,&enabled) && enabled >= 3)
            threads = enabled > 65 ? 64 : (int)enabled-1;
    }
    say("SSE2: ");
    char digits[2] = {'0'+threads/10, '0'+threads%10};
    emit(digits+(threads<10),1+(threads>=10));
    if (threads == 1) say(" worker\n");
    else say(" workers\n");
}

static void ap_work(void *p) {
    unsigned part = __atomic_fetch_add(&claimed,1,__ATOMIC_RELAXED);
    if (part < (unsigned)threads) multiply(p,part);
}

static void dispatch_efi(void *p) {
    __atomic_store_n(&claimed,0,__ATOMIC_RELAXED);
    if (mp->start(mp,ap_work,0,NULL,30000000,p,NULL) ||
        __atomic_load_n(&claimed,__ATOMIC_RELAXED) < (unsigned)threads) {
        /* Blocking mode has returned ownership of every output row. */
        say("MP Services failed, falling back to one worker.\n");
        threads = 1;
        multiply(p,0);
    }
}
