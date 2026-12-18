/* Pure-C Qwen3 runtime shared by the terminal and the boot image.
 * Layout and arithmetic follow alesha-pro/llm.asm at 48feccb (MIT). */
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <stddef.h>
#include <stdint.h>
typedef unsigned char Byte;
typedef uint32_t ID;
enum { START=151644, END=151645, EOT=151643, NL=198, MASK=(1<<19)-1,
       MAX_K=16384, MAX_TOKENS=8192 };
#ifndef FAST_Q8
#define FAST_Q8 1
#endif
#define say(s) emit((s),sizeof(s)-1)
#define COMPACT
static int threads, think, raw, context=2048, limit=128;
static float temp, topp=.95f;
static uint64_t seed=42;
static ID ids[MAX_TOKENS];
#ifdef EFI
#ifdef PC
#include "pc.h"
#else
int _fltused;
#include "boot.h"
#endif
#define parallel boot_parallel
#define allocate boot_alloc
#else
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include "../workers.h"
#define allocate malloc
static const char *csv;
#endif
#if defined(EFI) && !defined(PC)
/* UEFI may only enable SSE2. Do intermediate work in FP64 there. */
#define ma(a,b,c) ((float)((double)(a)*(b)+(c)))
#define mad(a,b,c) ((a)*(b)+(c))
#else
#define ma __builtin_fmaf
#define mad __builtin_fma
#endif

typedef struct {
    ID magic, version, dim, hidden, layers, heads, kv_heads, head, vocab, context;
    float eps, theta;
    ID eos[2], mask, flags;
    uint64_t tokenizer, embed, blocks, stride, norm, size, reserved[2];
} Header;
typedef struct { uint64_t key; ID token, rank; } Merge;
_Static_assert(sizeof(Header)==128 && sizeof(Merge)==16 && sizeof(size_t)==8,"64-bit ABI required");
static const ID *byte_id, *offset;
static const Merge *table;
static const char *pieces;
static const Byte *embedding, *blocks;
static const float *final;
static const Header *model;
static int D, F, H, V, L, Q, KV, scale_bytes;
static float *arena, *logits, *scores, *keys, *values;
static size_t row_size(int n) { return n + n/32*scale_bytes; }

static int load(const Byte *data, size_t bytes) {
    const Header *h = (const void *)data;
    if (bytes<128 || h->magic!=0x4c4d5341 || h->size!=bytes ||
        (h->version!=1 && h->version!=2) || h->mask!=MASK ||
        !(h->eps>0 && h->eps<=1) || !(h->theta>=1 && h->theta<=1e12f) ||
        !h->layers || h->layers>65535 || !h->context || h->context>0x1000000 ||
        !h->dim || h->dim%32 || h->dim>MAX_K || !h->hidden || h->hidden%32 ||
        h->hidden>MAX_K || !h->head || h->head%32 || !h->kv_heads ||
        !h->heads || h->heads%h->kv_heads || (uint64_t)h->heads*h->head>MAX_K ||
        h->vocab<=151668 || h->vocab>0x1000000 ||
        h->eos[0]>=h->vocab || h->eos[1]>=h->vocab) return 0;
    model=h;
    D=h->dim; F=h->hidden; H=h->head; L=h->layers; V=h->vocab;
    Q=h->heads*H; KV=h->kv_heads*H;
    if (!context || h->context<(ID)context) context=h->context;
    scale_bytes = h->version==2 || (h->flags&4) ? 2 : 4;
    size_t stride = 8*(D+H) + row_size(D)*(2*Q+2*KV+3*F);
    if (h->tokenizer!=128 || h->embed<160 || h->embed>bytes || h->embed%64 ||
        h->blocks!=h->embed+V*row_size(D) || h->stride!=stride ||
        h->norm!=h->blocks+L*stride || h->norm+4*D!=bytes) return 0;
    embedding=data+h->embed;
    blocks=data+h->blocks;
    final=(const void *)(data+h->norm);
    const Byte *base=data+128;
    const uint64_t *a=(const void *)base;
    size_t span=h->embed-128;
    for (int i=0;i<4;i++) if (a[i]>span || a[i]%8) return 0;
    if (a[0]<32 || a[0]+1024>a[1] || a[1]+(V+1)*4>a[2] ||
        a[2]>a[3] || a[3]+(MASK+1)*sizeof(Merge)>span) return 0;
    byte_id=(const void *)(base+a[0]);
    offset=(const void *)(base+a[1]);
    pieces=(const void *)(base+a[2]);
    table=(const void *)(base+a[3]);
    for (int i=0;i<256;i++) if (byte_id[i]>=(ID)V) return 0;
    for (int i=0;i<V;i++) if (offset[i]>offset[i+1]) return 0;
    if (offset[V]>a[3]-a[2]) return 0;

    /* No fixed KV reservation. A 4096-position model can use all 4096. */
    size_t cache=(size_t)L*KV*context, work=(size_t)(Q/H)*context;
    arena=allocate((V+work+2*cache)*sizeof(float));
    if (!arena) return 0;
    logits=arena; scores=logits+V; keys=scores+work; values=keys+cache;
    return 1;
}

static int same(const char *a, const char *b) {
    while (*a && *a==*b) a++, b++;
    return *a==*b;
}
#include "encode.h"
static float sn[MAX_K/2], cs[MAX_K/2];
#include "qmath.h"

/* Half scales occupy the tail of each v2 row. v1 stores floats there. */
static float scale(const int8_t *end, int block) {
    if (scale_bytes==4) return ((const float *)(const void *)end)[block];
    unsigned h=((const uint16_t *)(const void *)end)[block], m=h&32767;
    union { uint32_t u; float f; } bits = { (m<<13)+0x38000000 };
    float x=m<1024 ? m*0x1p-24f : bits.f;
    return h&32768 ? -x : x;
}

typedef struct {
    const int8_t *rows;
    const float *x;
    float *out;
    int n,k;
} Matrix;
#if FAST_Q8
static int8_t quant[MAX_K];
static float scales[MAX_K/32];
#endif

/* Follow the x86 kernel's reduction tree. No partition splits a row. */
static void multiply(void *arg, size_t part) {
    const Matrix *p=arg;
    int k=p->k, first=p->n*part/threads, end=p->n*(part+1)/threads;
    for (int i=first;i<end;i++) {
        const int8_t *r=p->rows+i*row_size(k);
        float a[32]={0};
        for (int j=0;j<k;j+=32) {
            float s=scale(r+k,j/32);
#if FAST_Q8
            s*=scales[j/32];
            float *acc=a+(j/32%4)*8;
            for (int l=0;l<8;l++) {
                int dot=0;
                for (int t=j+l*4;t<j+l*4+4;t++) dot+=quant[t]*r[t];
                acc[l]=ma(dot,s,acc[l]);
            }
#else
            for (int l=0;l<8;l++) {
                float u=0;
                for (int t=j+l;t<j+32;t+=8) u=ma(r[t],p->x[t],u);
                a[l]=ma(u,s,a[l]);
            }
#endif
        }
#if FAST_Q8
        reduce32(a);
#endif
        p->out[i]=sum4(a)+sum4(a+4);
    }
}

static const Byte *project(const Byte *w,float *out,const float *x,int n,int k) {
#if FAST_Q8
    for (int j=0;j<k;j+=32) {
        float peak=0;
        for (int i=j;i<j+32;i++) {
            float u=__builtin_fabsf(x[i]);
            if (u>peak) peak=u;
        }
        scales[j/32]=peak*(1.f/127);
        float mul=peak>=0x1p-121f ? 127/peak : 0;
        for (int i=j;i<j+32;i++) {
            float v=mul ? x[i]*mul : peak ? x[i]/peak*127 : 0;
            quant[i]=(int8_t)(v>-127.5f && v<127.5f ? rounded(v) : 0);
        }
    }
#endif
    Matrix m={(const int8_t *)w,x,out,n,k};
    parallel(threads,&m,multiply);
    return w+n*row_size(k);
}

static float qkv[3*MAX_K], att[MAX_K], gate[2*MAX_K], x[MAX_K], z[MAX_K];
static void rotate(float *p,const float *norm,int width) {
    for (int h=0;h<width;h+=H,p+=H) {
        rms(p,p,norm,H);
        for (int i=0;i<H/2;i++) {
            float a=p[i], b=p[i+H/2];
            p[i]=ma(-b,sn[i],a*cs[i]);
            p[i+H/2]=ma(a,sn[i],b*cs[i]);
        }
    }
}
typedef struct { int layer,pos,parts; } Attention;
static void attend(void *arg,size_t part) {
    const Attention *a=arg;
    for (int h=(int)part;h<Q/H;h+=a->parts) {
        size_t base=((size_t)a->layer*(KV/H)+h/(Q/KV))*context*H;
        const float *q=qkv+h*H;
        float *out=att+h*H, *score=scores+(size_t)h*context;
        float factor=1/__builtin_sqrtf((float)H);
        for (int t=0;t<=a->pos;t++)
            score[t]=dot(q,keys+base+(size_t)t*H,H)*factor;
        softmax(score,a->pos+1);
        for (int i=0;i<H;i++) out[i]=0;
        for (int t=0;t<=a->pos;t++)
            for (int i=0;i<H;i++)
                out[i]=ma(score[t],values[base+(size_t)t*H+i],out[i]);
    }
}

static void forward(ID token,int pos,int predict) {
    const int8_t *r=(const int8_t *)embedding+token*row_size(D);
    for (int i=0;i<D;i++) x[i]=r[i]*scale(r+D,i/32);
    rope(pos);
    const Byte *w=blocks;
    for (int l=0;l<L;l++) {
        const float *norm=(const void *)w;
        w+=8*(D+H);
        rms(z,x,norm,D);
        w=project(w,qkv,z,Q+2*KV,D);
        rotate(qkv,norm+D,Q);
        rotate(qkv+Q,norm+D+H,KV);
        for (int h=0;h<KV;h+=H) {
            size_t at=((size_t)l*KV+h)*context+(size_t)pos*H;
            for (int i=0;i<H;i++) {
                keys[at+i]=qkv[Q+h+i];
                values[at+i]=qkv[Q+KV+h+i];
            }
        }
        Attention a={l,pos,threads<Q/H?threads:Q/H};
        parallel(a.parts,&a,attend);
        w=project(w,z,att,D,Q);
        for (int i=0;i<D;i++) x[i]+=z[i];
        rms(z,x,norm+D+2*H,D);
        w=project(w,gate,z,F*2,D);
        for (int i=0;i<F;i++) {
            float g=gate[i], e=negexp(-__builtin_fabsf(g));
            gate[i]=g*(g<0?e:1)/(1+e)*gate[F+i];
        }
        w=project(w,z,gate,D,F);
        for (int i=0;i<D;i++) x[i]+=z[i];
    }
    if (predict) {
        rms(z,x,final,D);
        project(embedding,logits,z,V,D);
    }
}

static ID next(void) {
    ID best=0;
    if (temp<=0) {
        for (int i=1;i<V;i++) if (logits[i]>logits[best]) best=i;
        return best;
    }
    /* The pinned release uses a relative cutoff, then samples in ID order. */
    float inv=1/temp;
    for (int i=0;i<V;i++) logits[i]*=inv;
    softmax(logits,V);
    seed^=seed>>12; seed^=seed<<25; seed^=seed>>27;
    float u=(seed*UINT64_C(0x2545f4914f6cdd1d)>>40)*0x1p-24f;
    float threshold=0, sum=0;
    if (1-topp>1e-5f) {
        for (int i=0;i<V;i++) if (logits[i]>threshold) threshold=logits[i];
        threshold*=1-topp;
        for (int i=0;i<V;i++) if (logits[i]>=threshold) sum+=logits[i];
        u*=sum;
    }
    sum=0;
    for (int i=0;i<V;i++) if (logits[i]>=threshold) {
        best=i;
        if ((sum+=logits[i])>=u) break;
    }
    return best;
}

#ifdef EFI
#include "boot_chat.h"
#else
#include "cli.h"
#endif
