/* Qwen3-0.6B, llm.asm Q8_0 layout. Same decoder for the terminal and UEFI. */
#if defined(LLM_FAST) && defined(__linux__) && !defined(_GNU_SOURCE)
#define _GNU_SOURCE
#endif
#include <stddef.h>
#include <stdint.h>

#define say(s) emit(s, sizeof(s)-1)
#ifdef EFI
#include "efi.h"
#else
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

static void emit(const char *s, size_t n) {
    fwrite(s, 1, n, stdout);
    fflush(stdout);
}

static int line(char *s, int cap) {
    int n = 0, c;
    while ((c = getchar()) != EOF && c != '\n') {
        if (!c || n >= cap - 1) n = cap;
        else s[n++] = (char)c;
    }
    if (n == cap) return -1;
    s[n] = 0;
    return n || c != EOF;
}
#endif

typedef unsigned char Byte;
typedef uint32_t ID;
enum { D=1024, F=3072, L=28, H=128, Q=16*H, KV=8*H, V=151936,
       T=2048, MASK=(1<<19)-1, START=151644, END=151645, EOT=151643, NL=198 };

typedef struct {
    ID magic, version, dim, hidden, layers, heads, kv_heads, head, vocab, context;
    float eps, theta;
    ID eos[2], mask, flags;
    uint64_t tokenizer, embed, blocks, stride, norm, size, reserved[2];
} Header;
typedef struct { uint64_t key; ID token, rank; } Merge;
_Static_assert(sizeof(Header)==128 && sizeof(Merge)==16, "unsupported ABI");

static const ID *byte_id, *offset;
static const Merge *table;
static const char *pieces;
static const Byte *embedding, *blocks;
static const float *final;
static int scale_bytes, context;

static int load(const Byte *data, size_t bytes) {
    const Header *h = (const void *)data;
    if (bytes < 128 || bytes > UINT32_MAX || h->size != bytes ||
        h->magic != 0x4c4d5341 || h->dim != D || h->hidden != F ||
        h->layers != L || h->heads != Q/H || h->kv_heads != KV/H ||
        h->head != H || h->vocab != V || !h->context ||
        h->eps != 1e-6f || h->theta != 1e6f || h->mask != MASK ||
        !((h->version == 1 && h->flags == 3) || (h->version == 2 && h->flags == 7)))
        return 0;
    if (h->context < (ID)context) context = h->context;
    scale_bytes = h->version == 1 ? 4 : 2;
    size_t row = D + D/32 * scale_bytes;
    size_t stride = 4*(2*D+2*H) + row*(2*Q+2*KV+3*F);
    if (h->tokenizer != 128 || h->embed < 192 || h->embed > bytes || h->embed%64 ||
        h->blocks != h->embed + V*row || h->stride != stride ||
        h->norm != h->blocks + L*stride || h->norm + D*4 != bytes) return 0;
    embedding = data + h->embed;
    blocks = data + h->blocks;
    final = (const void *)(data + h->norm);

    const Byte *base = data + h->tokenizer;
    const uint64_t *a = (const void *)base;
    size_t span = h->embed - h->tokenizer;
    for (int i=0; i<4; i++) if (a[i] > span || a[i]%8) return 0;
    if (a[0]+256*4 > a[1] || a[1]+(V+1)*4 > a[2] ||
        a[2] > a[3] || a[3]+(MASK+1)*sizeof(Merge) > span) return 0;
    byte_id = (const void *)(base+a[0]);
    offset = (const void *)(base+a[1]);
    pieces = (const void *)(base+a[2]);
    table = (const void *)(base+a[3]);
    for (int i=0; i<256; i++) if (byte_id[i] >= V) return 0;
    for (int i=0; i<V; i++) if (offset[i] > offset[i+1]) return 0;
    return offset[V] <= a[3]-a[2];
}

/* Each row ends in one FP16 (v2) or FP32 (v1) scale per 32 signed bytes. */
static float scale(const int8_t *end, int block) {
    if (scale_bytes == 4) return ((const float *)(const void *)end)[block];
    unsigned h = ((const uint16_t *)(const void *)end)[block], m = h & 32767;
    union { uint32_t u; float f; } bits = { (m<<13) + 0x38000000 };
    float x = m < 1024 ? m * 0x1p-24f : bits.f;
    return h & 32768 ? -x : x;
}

#ifdef LLM_FAST
#include "fast.h"
#else
static const Byte *project(const Byte *w, float *out, const float *in, int rows, int cols) {
#if FAST_Q8
    static int8_t vec[F];
    static float scales[F/32];
    for (int j=0; j<cols; j+=32) {
        float peak = 0;
        for (int i=j; i<j+32; i++) {
            float a = in[i] < 0 ? -in[i] : in[i];
            if (a > peak) peak = a;
        }
        scales[j/32] = peak*(1.f/127);
        float mul = peak >= 0x1p-121f ? 127/peak : 0;
        for (int i=j; i<j+32; i++) {
            float v = mul ? in[i]*mul : peak ? in[i]/peak*127 : 0;
            /* At 1.5 * 2^23, rounding to float rounds to whole units. */
            volatile float rounded = 0x1.8p23f + v;
            vec[i] = (int8_t)(rounded - 0x1.8p23f);
        }
    }
#endif
    for (int i=0; i<rows; i++) {
        const int8_t *r = (const int8_t *)w;
#if FAST_Q8
        float sums[4] = {0}; /* upstream accumulates four blocks at a time */
#else
        float sum = 0;
#endif
        for (int j=0; j<cols; j+=32) {
#if FAST_Q8
            int dot = 0;
            for (int k=j; k<j+32; k++) dot += r[k]*vec[k];
            sums[(j/32)%4] += dot * (scale(r+cols,j/32)*scales[j/32]);
#else
            float dot = 0;
            for (int k=j; k<j+32; k++) dot += r[k]*in[k];
            sum += dot * scale(r+cols, j/32);
#endif
        }
#if FAST_Q8
        out[i] = (sums[0]+sums[1]) + (sums[2]+sums[3]);
#else
        out[i] = sum;
#endif
        w += cols + cols/32*scale_bytes;
    }
    return w;
}
#endif

static float dot(const float *x, const float *y, int n) {
#if FAST_Q8
    /* Preserve the reduction order before rounding the next activation. */
    float a[32] = {0};
#if defined(LLM_FAST) && !defined(EFI)
    for (int i=0; i<n; i+=32) {
#ifdef __clang__
#pragma clang loop unroll(full)
#endif
        for (int k=0; k<32; k++) a[k] = __builtin_fmaf(x[i+k],y[i+k],a[k]);
    }
#else
    for (int i=0; i<n; i++) a[i%32] += x[i]*y[i];
#endif
    for (int i=0; i<8; i++) a[i] = (a[i]+a[i+8])+(a[i+16]+a[i+24]);
    for (int i=0; i<4; i++) a[i] += a[i+4];
    float sum = (a[0]+a[1])+(a[2]+a[3]);
#else
    float sum = 0;
    for (int i=0; i<n; i++) sum += x[i]*y[i];
#endif
    return sum;
}

static void rms(float *out, const float *x, const float *weight, int n) {
    float s = 1 / __builtin_sqrtf(dot(x,x,n)/n + 1e-6f);
    for (int i=0; i<n; i++) out[i] = x[i]*s*weight[i];
}

/* GCC and Clang differ on which intermediate products may be rounded.
 * Specify the single-rounding steps used by the assembly decoder. */
#if defined(LLM_FAST) && !defined(EFI)
#define madd(a,b,c) __builtin_fmaf((a),(b),(c))
#else
#define madd(a,b,c) ((a)*(b)+(c))
#endif

/* Only exp(x <= 0) is needed. Reduce to +/- log(2)/2 before the series. */
static float negexp(float x) {
    if (!(x > -87)) return 0;
    int k = (int)(x*1.44269504f - .5f);
    union { uint32_t u; float f; } power = { (uint32_t)(k+127)<<23 };
#if FAST_Q8
    x = madd(k,-0.693359375f,x);
    x = madd(k,0.000212194440f,x);
    float y = 1.f/720;
    y = madd(y,x,1.f/120);
    y = madd(y,x,1.f/24);
    y = madd(y,x,1.f/6);
    y = madd(y,x,.5f);
    y = madd(y,x,1);
    y = madd(y,x,1);
#else
    x = (float)(x - k*0.6931471805599453);
    float y = 1;
    for (int i=7; i; i--) y = 1 + y*x/i;
#endif
    return power.f*y;
}

static float sine(double x) {
    const double pi = 3.141592653589793;
    x -= (int)(x/(2*pi)+.5)*(2*pi);
    if (x > pi/2) x = pi-x;
    if (x < -pi/2) x = -pi-x;
    double y = 1;
    for (int i=15; i>1; i-=2) y = 1 - x*x*y/(i*(i-1));
    return (float)(x*y);
}

#if defined(LLM_FAST) && !defined(EFI)
static void rotate(float *x, const float *norm, int width, const float *sn, const float *cs) {
#else
static float sn[H/2], cs[H/2];
static void rotate(float *x, const float *norm, int width) {
#endif
    for (int h=0; h<width; h+=H) {
        float *p = x+h;
        rms(p,p,norm,H);
        for (int i=0; i<H/2; i++) {
            float a = p[i], b = p[i+H/2];
            float u = a*cs[i], v = b*cs[i];
#if defined(LLM_FAST) && !defined(EFI)
            p[i] = madd(-b,sn[i],u);
            p[i+H/2] = madd(a,sn[i],v);
#else
            p[i] = u - b*sn[i];
            p[i+H/2] = v + a*sn[i];
#endif
        }
    }
}

#if defined(LLM_FAST) && !defined(EFI)
#include "prefill.h"
#else
static float keys[L][T][KV], values[L][T][KV], logits[V];
static void forward(ID token, int pos, int predict) {
#ifdef LLM_FAST
    /* Adjacent matrices share an input. Pack it and launch workers once. */
    static float x[D], z[D], q[Q+2*KV], att[Q], score[T], gate[2*F];
    float *up = gate+F;
#else
    static float x[D], z[D], q[Q], att[Q], score[T], gate[F], up[F];
#endif
    const int8_t *r = (const int8_t *)embedding + token*(D+D/32*scale_bytes);
    for (int i=0; i<D; i++) x[i] = r[i]*scale(r+D,i/32);

    double angle = pos;
    for (int i=0; i<H/2; i++, angle *= 0.8058421877614819) { /* 1e6^(-2/H) */
        sn[i] = sine(angle);
        cs[i] = sine(angle + 1.5707963267948966);
    }
    const Byte *w = blocks;
    for (int l=0; l<L; l++) {
        const float *norm = (const void *)w;
        w += (2*D+2*H)*4;
        rms(z,x,norm,D);
#ifdef LLM_FAST
        w = project(w,q,z,Q+2*KV,D);
        for (int i=0; i<KV; i++) {
            keys[l][pos][i] = q[Q+i];
            values[l][pos][i] = q[Q+KV+i];
        }
#else
        w = project(w,q,z,Q,D);
        w = project(w,keys[l][pos],z,KV,D);
        w = project(w,values[l][pos],z,KV,D);
#endif
        rotate(q,norm+D,Q);
        rotate(keys[l][pos],norm+D+H,KV);

        /* Each query pair shares one cached key/value head. */
        for (int h=0; h<Q; h+=H) {
            int kv = h/(2*H)*H;
            float peak = -0x1.fffffep127f, sum = 0;
            for (int t=0; t<=pos; t++) {
                score[t] = dot(q+h,keys[l][t]+kv,H) * 0.08838834764831845f;
                if (score[t] > peak) peak = score[t];
            }
            int t = 0;
#if FAST_Q8
            float lanes[8] = {0};
            for (; t+7<=pos; t+=8)
                for (int j=0; j<8; j++)
                    lanes[j] += (score[t+j] = negexp(score[t+j]-peak));
            for (int j=0; j<4; j++) lanes[j] += lanes[j+4];
            sum = (lanes[0]+lanes[1])+(lanes[2]+lanes[3]);
#endif
            for (; t<=pos; t++) sum += (score[t] = negexp(score[t]-peak));
            float inv = 1/sum;
            for (int i=0; i<H; i++) att[h+i] = 0;
            for (int t=0; t<=pos; t++) {
                float p = score[t]*inv;
                for (int i=0; i<H; i++) att[h+i] += p*values[l][t][kv+i];
            }
        }
        w = project(w,z,att,D,Q);
        for (int i=0; i<D; i++) x[i] += z[i];
        rms(z,x,norm+D+2*H,D);
#ifdef LLM_FAST
        w = project(w,gate,z,2*F,D);
#else
        w = project(w,gate,z,F,D);
        w = project(w,up,z,F,D);
#endif
        for (int i=0; i<F; i++) {
            float g = gate[i], e = negexp(g<0 ? g : -g);
            gate[i] = g*(g<0 ? e : 1)/(1+e)*up[i];
        }
        w = project(w,z,gate,D,F);
        for (int i=0; i<D; i++) x[i] += z[i];
    }
    if (predict) {
        rms(z,x,final,D);
        project(embedding,logits,z,V,D);
    }
}
#endif

static int same(const char *a, const char *b) {
    while (*a && *a == *b) a++, b++;
    return *a == *b;
}

static int think, raw, limit = 128;
static const char *prompt;
static ID ids[8192+12];
#ifdef EFI
int _fltused;
enum { chat = 1 };
#else
static int chat, show;
static const char *csv, *dump;
static float temp, topp = .95f;
static uint64_t seed = 42;
#endif

#if defined(LLM_FAST) && !defined(EFI) && defined(__clang__)
#define COMPACT __attribute__((minsize))
#else
#define COMPACT
#endif

/* Merge the lowest ranked adjacent pair, breaking ties to the left. */
static COMPACT int encode(const char *s) {
    int begin = 0, n = 0;
#ifndef EFI
    if (csv) {
        s = csv;
        csv = NULL;
        while (*s) {
            char *end;
            unsigned long i = strtoul(s,&end,10);
            if (i >= V || s == end || n == T) return -1;
            ids[n++] = (ID)i;
            if (!*end) break;
            if (*end != ',' || !end[1]) return -1;
            s = end+1;
        }
        return n;
    }
#endif
    if (!raw) {
        ids[n++] = START;
        ids[n++] = 872;
        ids[n++] = NL;
        begin = n;
    }
    while (*s) {
        if (n-begin == 8192) return -1;
        ids[n++] = byte_id[(Byte)*s++];
    }
    for (;;) {
        ID rank = UINT32_MAX, token = 0;
        int at = -1;
        for (int i=begin; i+1<n; i++) {
            uint64_t key = (uint64_t)ids[i]<<32 | ids[i+1];
            ID slot = (key*UINT64_C(0x9e3779b97f4a7c15))>>45;
            for (int probe=0; probe<128; probe++, slot=(slot+1)&MASK) {
                const Merge *m = table+slot;
                if (m->rank == UINT32_MAX) break;
                if (m->key != key) continue;
                if (m->rank < rank) rank = m->rank, token = m->token, at = i;
                break;
            }
        }
        if (at < 0) break;
        if (token >= V) return -1;
        ids[at] = token;
        n--;
        for (int i=at+1; i<n; i++) ids[i] = ids[i+1];
    }
    if (!raw) {
        static const ID tail[] = {END, NL, START, 77091, NL, 151667, 271, 151668, 271};
        for (int i=0; i<(think ? 5 : 9); i++) ids[n++] = tail[i];
    }
    return n;
}

static ID next(void) {
    ID best = 0;
#if defined(LLM_FAST) && !defined(EFI)
    /* Independent maxima let the compiler vectorize the vocabulary scan.
     * Find the first matching ID to preserve greedy tie breaking. */
    _Static_assert(V % 16 == 0, "incomplete logit group");
    float high[16];
    for (int j=0; j<16; j++) high[j] = logits[0];
    for (int i=0; i<V; i+=16) {
#ifdef __clang__
#pragma clang loop unroll(full)
#endif
        for (int j=0; j<16; j++)
            high[j] = logits[i+j] > high[j] ? logits[i+j] : high[j];
    }
    float top = high[0];
    for (int j=1; j<16; j++) if (high[j] > top) top = high[j];
    if (top > logits[0]) while (logits[best] != top) best++;
#else
    for (ID i=1; i<V; i++) if (logits[i] > logits[best]) best = i;
#endif
#ifndef EFI
    if (temp > 0) {
        /* The original --topp uses a relative cutoff, then samples in ID order. */
        float peak = logits[best], sum = 0, cutoff = 1-topp;
        for (int i=0; i<V; i++) {
            float p = negexp((logits[i]-peak)/temp);
            sum += (logits[i] = cutoff > 1e-5f && p < cutoff ? 0 : p);
        }
        seed ^= seed>>12;
        seed ^= seed<<25;
        seed ^= seed>>27;
        float u = (seed * UINT64_C(0x2545f4914f6cdd1d) >> 40) * 0x1p-24f;
        float acc = 0;
        for (int i=0; i<V; i++) if ((acc += logits[i]) > u*sum) return i;
    }
#endif
    return best;
}

static COMPACT int run(const Byte *data, size_t bytes) {
    if (!context) context = T;
    if (!load(data,bytes)) {
        say("Invalid Qwen3-0.6B model.\n");
        return 2;
    }
    int pos = 0;
#if defined(LLM_FAST) && defined(EFI)
    init_workers();
#endif
    if (chat) say("Qwen3-0.6B   /clear  /think  /nothink  /quit\n");
    do {
        static char buf[8193];
        const char *s = prompt;
        prompt = NULL;
        if (!s) {
            say("llm> ");
            int ok = line(buf,sizeof buf);
            if (!ok) break;
            if (ok < 0) { say("Invalid or long input.\n"); continue; }
            s = buf;
            if (!*s) continue;
            if (same(s,"/quit") || same(s,"/exit") || same(s,"exit")) break;
            if (same(s,"/clear") || same(s,"/reset") || same(s,"/new")) {
                pos = 0;
                say("History cleared.\n");
                continue;
            }
            if (same(s,"/think")) { think = 1; say("Thinking on.\n"); continue; }
            if (same(s,"/nothink")) { think = 0; say("Thinking off.\n"); continue; }
        }
        int n = encode(s);
        if (n <= 0 || n > context) {
            say("Invalid prompt or too many tokens.\n");
            if (!chat) return 3;
            continue;
        }
        if (pos && pos+n+64 >= context) {
            say("Context full. History cleared.\n");
            pos = 0;
        }
#ifndef EFI
        if (show) {
            fprintf(stderr,"PROMPT_TOKENS:");
            for (int i=0; i<n; i++) fprintf(stderr,"%s%u",i ? "," : "",ids[i]);
            fprintf(stderr,"\nGEN_TOKENS:");
        }
#endif
#if defined(LLM_FAST) && !defined(EFI)
        start_team();
        for (int i=0; i<n; ) {
            int count = n-i < PREFILL ? n-i : PREFILL;
            forward_batch(ids+i,pos,count,i+count==n);
            i += count;
            pos += count;
        }
#else
        for (int i=0; i<n; i++) forward(ids[i],pos++,i==n-1);
#endif
#ifndef EFI
        if (dump) {
            FILE *fp = fopen(dump,"wbx");
            if (!fp || fwrite(logits,sizeof logits,1,fp)!=1 || fclose(fp)) {
                perror(dump);
#ifdef LLM_FAST
                stop_team();
#endif
                return 4;
            }
            dump = NULL;
        }
#endif
        for (int i=0; i<limit; i++) {
            ID t = next();
            if (t == END || t == EOT) break;
            emit(pieces+offset[t],offset[t+1]-offset[t]);
#ifndef EFI
            if (show) fprintf(stderr,"%s%u",i ? "," : "",t);
#endif
            if (pos == context || (!chat && i+1 == limit)) break;
            forward(t,pos++,i+1 < limit);
        }
        say("\n");
#ifndef EFI
        if (show) fputc('\n',stderr);
#endif
        if (chat && !raw && pos+2 <= context) {
            forward(END,pos++,0);
            forward(NL,pos++,0);
        }
#if defined(LLM_FAST) && !defined(EFI)
        stop_team();
#endif
    } while (chat);
    return 0;
}

#ifndef EFI
static int usage(int error) {
    fprintf(error ? stderr : stdout,
#ifdef LLM_FAST
        "llm-fast -m model.asmbin [-t 1..64] [-p text | --tokens ids] [-n count] [-c context]\n"
#else
        "llm -m model.asmbin [-p text | --tokens ids] [-n count] [-c context]\n"
#endif
        "    [--chat] [--raw] [--think] [--temp T] [--topp P] [--seed N]\n"
        "    [--print-tokens] [--dump-logits file]\n");
    return error;
}

COMPACT int main(int argc, char **argv) {
    const char *model = NULL;
    for (int i=1; i<argc; i++) {
        const char *a = argv[i];
        if (same(a,"--help") || same(a,"-h")) return usage(0);
        if (same(a,"--chat")) chat = 1;
        else if (same(a,"--think")) think = 1;
        else if (same(a,"--raw")) raw = 1;
        else if (same(a,"--print-tokens")) show = 1;
        else {
            if (++i == argc) return usage(1);
            char *s = argv[i], *end;
            if (same(a,"-m")) model = s;
            else if (same(a,"-p")) prompt = s;
            else if (same(a,"--tokens")) csv = s;
            else if (same(a,"--dump-logits")) dump = s;
            else if (same(a,"--temp") || same(a,"--topp")) {
                float v = strtof(s,&end);
                if (end == s || *end || !(v >= 0 && v <= 0x1.fffffep127f)) return usage(1);
                if (same(a,"--temp")) temp = v;
                else if (v <= 1 && v > 0) topp = v;
                else return usage(1);
            } else {
                unsigned long v = strtoul(s,&end,10);
                if (end == s || *end || *s == '-') return usage(1);
                if (same(a,"-n") && v <= 8192) limit = v;
                else if (same(a,"-c") && v && v <= T) context = v;
                else if (same(a,"--seed")) seed = v ? v : 42;
#ifdef LLM_FAST
                else if (same(a,"-t") && v >= 1 && v <= 64) threads = (int)v;
                else return usage(1);
#else
                else if (!same(a,"-t") || v != 1) return usage(1);
#endif
            }
        }
    }
    if (!model || (csv && (prompt || chat))) return usage(1);
#ifdef LLM_FAST
    if (!threads) {
        long cpus = sysconf(_SC_NPROCESSORS_ONLN);
        threads = cpus <= 1 ? 1 : cpus > 8 ? 8 : (int)cpus;
    }
#endif
    if (!prompt && !chat) prompt = "Hello!";
    int fd = open(model,O_RDONLY);
    struct stat st;
    if (fd < 0 || fstat(fd,&st)) { perror(model); return 2; }
    void *data = mmap(NULL,st.st_size,PROT_READ,MAP_PRIVATE,fd,0);
    if (data == MAP_FAILED) { perror(model); return 2; }
    close(fd);
    return run(data,st.st_size);
}
#endif
