/* Character-level Mini-GPT. AGPT v1 and debug file order follow Fateev's
 * 03-minigpt-train. The model, gradients and optimizer are all C11. */
#define _POSIX_C_SOURCE 200809L
#include <errno.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

enum { MAX_L=64, MAX_T=4096, MAX_WORKERS=64 };
typedef unsigned char Byte;
typedef uint32_t ID;
typedef struct {
    int V,D,L,H,F,T,B,steps;
    uint64_t count;
    float lr,wd,clip,eps,theta;
    int warmup;
} Config;
typedef struct {
    ID magic,version;
    int V,D,L,H,F,T;
    uint64_t step,count;
    float eps,theta;
    uint64_t reserved;
} Header;
_Static_assert(sizeof(Header)==64 && sizeof(Config)==64, "requires little-endian 32-bit int and float");
static Config cfg = {0,192,6,6,512,128,16,1500,0,.001f,.1f,1,1e-5f,10000,-1};
static int D,H,F,T,V,L,N,head;
static int workers=16, evaluate=100, batches=20, every=50, sample=250, tokens=200;
static int tui=-1, only;
static float temp=.8f, topp=.95f;
static const char *data,*save,*load,*debug,*prompt="\n";
static uint64_t rng=42;
static Byte vocab[2][256], *text;
static size_t split,len;
static ID *ids,*targets;
static const double pi=3.14159265358979323846;

static void fail(const char *msg) {
    fprintf(stderr,"train: %s\n",msg);
    exit(1);
}

static void *alloc(size_t n, size_t size) {
    void *p=calloc(n,size);
    if (!p) fail("allocation failed");
    return p;
}

static float *floats(size_t n) { return alloc(n,sizeof(float)); }

static double seconds(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC,&t);
    return t.tv_sec + t.tv_nsec*1e-9;
}

static uint64_t random64(uint64_t *state) {
    uint64_t x=*state;
    x ^= x>>12;
    x ^= x<<25;
    x ^= x>>27;
    *state=x;
    return x*UINT64_C(0x2545f4914f6cdd1d);
}

static FILE *openfile(const char *path, const char *mode) {
    FILE *f=fopen(path,mode);
    if (!f) { perror(path); exit(1); }
    return f;
}

static void readall(FILE *f, void *dst, size_t n) {
    if (fread(dst,1,n,f)!=n) fail("truncated input");
}

static void writeall(FILE *f, const void *src, size_t n) {
    if (fwrite(src,1,n,f)!=n) fail("write failed");
}

static void dump(const char *name, const void *src, size_t n) {
    char path[4096];
    if (snprintf(path,sizeof path,"%s/%s.bin",debug,name)>=(int)sizeof path)
        fail("debug path too long");
    FILE *f=openfile(path,"wb");
    writeall(f,src,n);
    if (fclose(f)) fail("cannot flush debug file");
}

static int encode(Byte b) {
    int id=vocab[1][b];
    return id<cfg.V ? id : 0;
}

static void dataset(void) {
    FILE *f=openfile(data,"rb");
    if (fseek(f,0,SEEK_END) || ftell(f)<16) fail("need at least 16 bytes of training data");
    len=ftell(f);
    rewind(f);
    text=alloc(len,1);
    readall(f,text,len);
    fclose(f);
    split=len/10*9 + len%10*9/10;
    if (!load) {
        Byte seen[256]={0};
        memset(vocab[1],255,256);
        for (size_t i=0;i<len;i++) seen[text[i]]=1;
        for (int i=0;i<256;i++) if (seen[i]) {
            vocab[0][cfg.V]=i;
            vocab[1][i]=cfg.V++;
        }
    }
    for (size_t i=0;i<len;i++) text[i]=encode(text[i]);
}

static void batch(int val, uint64_t *seed) {
    size_t n=val ? len-split : split;
    size_t starts=n>T+1u ? n-T-1 : 1;
    for (int i=0;i<N;i+=T) {
        const Byte *s=text+(val ? split : 0)+random64(seed)%starts;
        for (int j=0;j<T;j++) {
            ids[i+j]=s[j];
            targets[i+j]=s[j+1];
        }
    }
}

/* A small persistent pool. Each job assigns disjoint rows or attention heads.
 * The main thread also computes one slice. No cross-thread FP reductions. */
typedef void (*Work)(void *,int,int);
static pthread_mutex_t lock=PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t start=PTHREAD_COND_INITIALIZER, finish=PTHREAD_COND_INITIALIZER;
static pthread_t tid[MAX_WORKERS];
static Work job;
static void *context;
static int pending,rows;
static unsigned generation;

static void *worker(void *ptr) {
    int i=(int)(intptr_t)ptr;
    unsigned seen=0;
    pthread_mutex_lock(&lock);
    for (;;) {
        while (seen==generation) pthread_cond_wait(&start,&lock);
        seen=generation;
        if (!job) break;
        pthread_mutex_unlock(&lock);
        job(context,(int64_t)rows*i/workers,(int64_t)rows*(i+1)/workers);
        pthread_mutex_lock(&lock);
        if (!--pending) pthread_cond_signal(&finish);
    }
    pthread_mutex_unlock(&lock);
    return NULL;
}

static void parallel(Work fn, void *arg, int count, int64_t cost) {
    if (workers==1 || cost<65536) { fn(arg,0,count); return; }
    pthread_mutex_lock(&lock);
    rows=count;
    job=fn;
    context=arg;
    generation++;
    pending=workers-1;
    pthread_cond_broadcast(&start);
    pthread_mutex_unlock(&lock);
    fn(arg,0,count/workers);
    pthread_mutex_lock(&lock);
    while (pending) pthread_cond_wait(&finish,&lock);
    pthread_mutex_unlock(&lock);
}

/* Weight storage is [out,in]. Transpose once per forward projection, and
 * express dX = dY W and dW = dY^T X with the same row-partitioned kernel. */
typedef struct { float *w,*g; int count,norm; } Tensor;
enum { LN1,WQ,WK,WV,WO,LN2,GATE,UP,DOWN,PER };
static Tensor params[MAX_L*PER+3], *final;
static float *weights,*grad,*mom,*var,*transpose;
static int ntensor;
typedef struct { float *y; const float *x,*w; int m,k,n,trans; } Mat;

static void product(void *ptr,int start_row,int end_row) {
    Mat *a=ptr;
    int m=a->m,k=a->k,n=a->n;
    int stride=a->trans ? m : 1;
    for (int tile=start_row;tile<end_row;tile++) {
        int i=tile*4, nr=m-i<4 ? m-i : 4;
        const float *x=a->x+(a->trans ? i : i*k);
        int rstep=a->trans ? 1 : k;
        for (int j=0;j<n;j+=16) {
            float c[4][16]={{0}};
            int width=n-j<16 ? n-j : 16;
            for (int h=0;h<k;h++) {
                const float *w=a->w+h*n+j;
                for (int r=0;r<nr;r++) {
                    float s=x[h*stride+r*rstep];
                    for (int b=0;b<width;b++) c[r][b]+=s*w[b];
                }
            }
            for (int r=0;r<nr;r++) memcpy(a->y+(i+r)*n+j,c[r],width*sizeof(float));
        }
    }
}

static void mm(float *y,const float *x,const float *w,int m,int k,int n,int trans) {
    Mat a={y,x,w,m,k,n,trans};
    parallel(product,&a,(m+3)/4,(int64_t)m*k*n);
}

static void linear(float *out,const float *x,Tensor t,int m,int k,int n) {
    for (int j=0;j<k;j++)
        for (int i=0;i<n;i++) transpose[j*n+i]=t.w[i*k+j];
    mm(out,x,transpose,m,k,n,0);
}

static void dlinear(float *dx,const float *dy,const float *x,Tensor t,int k,int n) {
    mm(dx,dy,t.w,N,n,k,0);
    mm(t.g,dy,x,n,N,k,1);
}

typedef struct {
    float *x,*u,*qkv,*prob,*att,*mid,*z,*gu,*act;
} Layer;
static Layer layer[MAX_L+1];
static float *cs,*sn,*logits,*dx,*dh,*dqkv,*datt,*dgu,*dact;

static void tensor(int count,int norm,int residual) {
    size_t off=ntensor ? (size_t)(params[ntensor-1].w-weights)+params[ntensor-1].count : 0;
    float *w=weights+off;
    params[ntensor++]=(Tensor){w,grad ? grad+off : NULL,count,norm};
    if (load) return;
    if (norm) {
        for (int i=0;i<count;i++) w[i]=1;
    } else {
        const float sd=.02f/(residual ? sqrtf(2*L) : 1);
        for (int i=0;i<count;i+=2) {
            double r=sd*sqrt(-2*log(((random64(&rng)>>11)+1)*0x1p-53));
            double a=(random64(&rng)>>11)*0x1p-53*(2*pi);
            w[i]=(float)(r*cos(a));
            if (i+1<count) w[i+1]=(float)(r*sin(a));
        }
    }
}

static void setup(void) {
    Header hdr;
    FILE *f=NULL;
    if (load) {
        f=openfile(load,"rb");
        readall(f,&hdr,sizeof hdr);
        if (hdr.magic!=0x54504741 || hdr.version!=1 ||
            !(hdr.eps>0 && isfinite(hdr.eps) && hdr.theta>0 && isfinite(hdr.theta)))
            fail("invalid AGPT v1 checkpoint");
        cfg.V=hdr.V; cfg.D=hdr.D; cfg.L=hdr.L; cfg.H=hdr.H; cfg.F=hdr.F; cfg.T=hdr.T;
        cfg.eps=hdr.eps; cfg.theta=hdr.theta;
        readall(f,vocab,sizeof vocab);
        if (cfg.V<1 || cfg.V>256) fail("invalid vocabulary size");
        for (int i=0;i<cfg.V;i++) if (vocab[1][vocab[0][i]]!=i) fail("invalid vocabulary");
    }
    if (!only) dataset();
    D=cfg.D; H=cfg.H; F=cfg.F; T=cfg.T; V=cfg.V; L=cfg.L;
    if (D<1 || D>4096 || H<1 || H>D || D%H || D/H%2 || L<1 || L>MAX_L ||
        T<1 || T>MAX_T || F<1 || F>16384 || cfg.B<1 || cfg.B>4096)
        fail("invalid dimensions (each attention head needs an even width)");
    if (!only && (split<=(size_t)T || (!debug && evaluate && len-split<=(size_t)T)))
        fail("corpus split shorter than one sequence and target");
    head=D/H;
    N=T*cfg.B;
    cfg.count=2*V*D+D+(uint64_t)L*(2*D+4*D*D+3*D*F);
    if (cfg.count>INT32_MAX || (int64_t)N*(3*D+2*F+H*T+V)>INT32_MAX)
        fail("model dimensions too large");
    if (load) {
        struct stat st;
        if (hdr.count!=cfg.count || fstat(fileno(f),&st) ||
            (uint64_t)st.st_size!=576+cfg.count*4) fail("incorrect checkpoint size");
    }
    weights=floats(cfg.count);
    if (load) {
        readall(f,weights,cfg.count*4);
        fclose(f);
    }
    if (!only) {
        grad=floats(cfg.count);
        mom=floats(cfg.count);
        var=floats(cfg.count);
        dx=floats(N*D); dh=floats(N*D); dqkv=floats(N*D*3); datt=floats(N*D);
        dgu=floats(N*F*2); dact=floats(N*F);
    }
    ids=alloc(N,sizeof(ID)); targets=alloc(N,sizeof(ID));
    cs=floats(T*head/2); sn=floats(T*head/2);
    for (int i=0;i<T*head/2;i++) {
        double a=(i/(head/2))*exp(-log(cfg.theta)*(2*(i%(head/2)))/head);
        cs[i]=(float)cos(a); sn[i]=(float)sin(a);
    }
    transpose=floats(D*(3*D+2*F+V));
    logits=floats(N*V);
    tensor(V*D,0,0);
    for (int l=0;l<L;l++) {
        tensor(D,1,0);
        for (int i=0;i<4;i++) tensor(D*D,0,i==3);
        tensor(D,1,0);
        for (int i=0;i<3;i++) tensor(F*D,0,i==2);
        layer[l]=(Layer){floats(N*D),floats(N*D),floats(N*3*D),floats(N*H*T),
                         floats(N*D),floats(N*D),floats(N*D),floats(N*2*F),floats(N*F)};
    }
    layer[L]=(Layer){.x=floats(N*D),.u=floats(N*D)};
    final=params+ntensor;
    tensor(D,1,0);
    tensor(V*D,0,0);
}

/* The residual branch's incoming gradient already lives in dx. */
static void norm(float *out,const float *x,Tensor t,int n,const float *dy) {
    for (int i=0;i<n;i++,x+=D,out+=D) {
        float ss=0,dot=0;
        for (int j=0;j<D;j++) ss+=x[j]*x[j];
        float inv=1/sqrtf(ss/D+cfg.eps);
        if (!dy) {
            for (int j=0;j<D;j++) out[j]=x[j]*inv*t.w[j];
        } else {
            for (int j=0;j<D;j++) {
                dot+=x[j]*dy[j]*t.w[j];
                t.g[j]+=dy[j]*(x[j]*inv);
            }
            dot*=inv*inv/D;
            for (int j=0;j<D;j++) out[j]+=inv*(dy[j]*t.w[j]-x[j]*dot);
            dy+=D;
        }
    }
}

static void rotate(float *qkv,int n,int steps,int sign) {
    for (int i=0;i<n;i++,qkv+=3*D)
    for (int j=0;j<2*D;j+=head)
    for (int k=0;k<head/2;k++) {
        int index=(i%steps)*(head/2)+k;
        float c=cs[index],s=sign*sn[index],a=qkv[j+k],b=qkv[j+k+head/2];
        qkv[j+k]=c*a-s*b;
        qkv[j+k+head/2]=c*b+s*a;
    }
}

static float softmax(float *p,int n) {
    float max=p[0],sum=0;
    for (int i=1;i<n;i++) if (p[i]>max) max=p[i];
    for (int i=0;i<n;i++) sum+=(p[i]=expf(p[i]-max));
    float inv=1/sum;
    for (int i=0;i<n;i++) p[i]*=inv;
    return max+logf(sum);
}

typedef struct { Layer *a; int steps,back; } Attention;

/* Each (sequence, head) owns its dK and dV sums over all later queries. */
static void attention(void *ptr,int first,int end) {
    Attention *task=ptr;
    Layer *a=task->a;
    int width=task->steps;
    float scale=1/sqrtf(head),dp[MAX_T];
    for (int bh=first;bh<end;bh++) {
        int base=bh/H*width,h=bh%H*head;
        const float *k=a->qkv+base*3*D+h+D,*v=k+D;
        for (int t=0;t<width;t++) {
            int row=base+t;
            float *p=a->prob+(bh*width+t)*width;
            float *q=a->qkv+row*3*D+h;
            if (!task->back) {
                float *out=a->att+row*D+h;
                for (int s=0;s<=t;s++) {
                    float dot=0;
                    for (int j=0;j<head;j++) dot+=q[j]*k[s*3*D+j];
                    p[s]=dot*scale;
                }
                softmax(p,t+1);
                memset(out,0,head*sizeof(float));
                for (int s=0;s<=t;s++)
                    for (int j=0;j<head;j++) out[j]+=p[s]*v[s*3*D+j];
            } else {
                float *dq=dqkv+row*3*D+h,*dk=dqkv+base*3*D+h+D,*dv=dk+D;
                const float *dy=datt+row*D+h;
                float avg=0;
                for (int s=0;s<=t;s++) {
                    float dot=0;
                    for (int j=0;j<head;j++) {
                        dot+=dy[j]*v[s*3*D+j];
                        dv[s*3*D+j]+=p[s]*dy[j];
                    }
                    avg+=p[s]*(dp[s]=dot);
                }
                for (int s=0;s<=t;s++) {
                    float ds=(dp[s]-avg)*p[s]*scale;
                    for (int j=0;j<head;j++) {
                        dq[j]+=ds*k[s*3*D+j];
                        dk[s*3*D+j]+=ds*q[j];
                    }
                }
            }
        }
    }
}

static float forward(int n,int steps,int sample_only) {
    for (int i=0;i<n;i++)
        memcpy(layer[0].x+i*D,weights+ids[i]*D,D*sizeof(float));
    for (int l=0;l<L;l++) {
        Layer *a=layer+l;
        Tensor *t=params+1+l*PER;
        float *out=layer[l+1].x;
        norm(a->u,a->x,t[LN1],n,NULL);
        linear(a->qkv,a->u,t[WQ],n,D,3*D);
        rotate(a->qkv,n,steps,1);
        Attention task={a,steps,0};
        parallel(attention,&task,n/steps*H,(int64_t)n*steps*D);
        linear(a->mid,a->att,t[WO],n,D,D);
        for (int i=0;i<n*D;i++) a->mid[i]+=a->x[i];
        norm(a->z,a->mid,t[LN2],n,NULL);
        linear(a->gu,a->z,t[GATE],n,D,2*F);
        for (int i=0;i<n;i++) {
            const float *gate=a->gu+i*2*F;
            for (int j=0;j<F;j++) a->act[i*F+j]=gate[j]/(1+expf(-gate[j]))*gate[F+j];
        }
        linear(out,a->act,t[DOWN],n,F,D);
        for (int i=0;i<n*D;i++) out[i]+=a->mid[i];
    }
    Layer *a=layer+L;
    norm(a->u,a->x+(sample_only ? (n-1)*D : 0),final[0],sample_only ? 1 : n,NULL);
    linear(logits,a->u,final[1],sample_only ? 1 : n,D,V);
    if (sample_only) return 0;
    double loss=0;
    for (int i=0;i<n;i++) {
        float *p=logits+i*V;
        float y=p[targets[i]];
        loss+=softmax(p,V)-y;
        p[targets[i]]-=1;
        for (int j=0;j<V;j++) p[j]/=n;
    }
    return (float)(loss/n);
}

static void backward(void) {
    memset(grad,0,cfg.count*sizeof(float));
    memset(dx,0,N*D*sizeof(float));
    dlinear(dh,logits,layer[L].u,final[1],D,V);
    norm(dx,layer[L].x,final[0],N,dh);
    for (int l=L-1;l>=0;l--) {
        Layer *a=layer+l;
        Tensor *t=params+1+l*PER;
        dlinear(dact,dx,a->act,t[DOWN],F,D);
        for (int i=0;i<N;i++) {
            const float *gate=a->gu+i*2*F;
            float *d=dgu+i*2*F;
            for (int j=0;j<F;j++) {
                float g=gate[j],s=1/(1+expf(-g)),upstream=dact[i*F+j];
                d[j]=upstream*gate[F+j]*s*(1+g*(1-s));
                d[F+j]=upstream*g*s;
            }
        }
        dlinear(dh,dgu,a->z,t[GATE],D,2*F);
        norm(dx,a->mid,t[LN2],N,dh);
        dlinear(datt,dx,a->att,t[WO],D,D);
        memset(dqkv,0,N*3*D*sizeof(float));
        Attention task={a,T,1};
        parallel(attention,&task,cfg.B*H,(int64_t)N*T*D);
        rotate(dqkv,N,T,-1);
        dlinear(dh,dqkv,a->u,t[WQ],D,3*D);
        norm(dx,a->x,t[LN1],N,dh);
    }
    for (int i=0;i<N;i++)
        for (int j=0;j<D;j++) grad[ids[i]*D+j]+=dx[i*D+j];
}

static float rate(int step) {
    if (step<cfg.warmup) return (float)((double)cfg.lr*(step+1)/cfg.warmup);
    if (cfg.steps<=1) return cfg.lr;
    double t=(double)(step-cfg.warmup)/(cfg.steps-cfg.warmup);
    return (float)(cfg.lr*(.1+.45*(1+cos(pi*t))));
}

static float adam(int step,float lr) {
    double ss=0;
    for (size_t i=0;i<cfg.count;i++) ss+=(double)grad[i]*grad[i];
    float norm=(float)sqrt(ss);
    if (!isfinite(norm)) fail("non-finite gradient");
    float clip=cfg.clip ? fminf(1,cfg.clip/(norm+1e-6f)) : 1;
    float eta=(float)(lr/(1-pow(.9,step+1)));
    float denom=(float)sqrt(1-pow(.999,step+1));
    size_t i=0;
    for (int t=0;t<ntensor;t++) {
        float decay=params[t].norm ? 1 : 1-lr*cfg.wd;
        size_t end=i+params[t].count;
        for (;i<end;i++) {
            float g=grad[i]*clip;
            mom[i]=.9f*mom[i]+.1f*g;
            var[i]=.999f*var[i]+.001f*g*g;
            weights[i]=weights[i]*decay - eta*mom[i]/(sqrtf(var[i])/denom+1e-8f);
        }
    }
    return norm;
}

static float validation(void) {
    uint64_t seed=UINT64_C(0x123456789abcdef0);
    double total=0;
    for (int i=0;i<batches;i++) {
        batch(1,&seed);
        total+=forward(N,T,0);
    }
    return (float)(total/batches);
}

static int draw(uint64_t *state) {
    int best=0;
    for (int i=1;i<V;i++) if (logits[i]>logits[best]) best=i;
    if (temp==0) return best;
    for (int i=0;i<V;i++) logits[i]*=1/temp;
    softmax(logits,V);
    float u=(random64(state)>>40)*0x1p-24f,cut=0;
    if (1-topp>1e-5f) {
        cut=logits[best]*(1-topp);
        float total=0;
        for (int i=0;i<V;i++) if (logits[i]>=cut) total+=logits[i];
        u*=total;
    }
    float sum=0;
    for (int i=0;i<V;i++) if (logits[i]>=cut) {
        best=i;
        if ((sum+=logits[i])>=u) break;
    }
    return best;
}

static char preview[4][77];
static int pr,pc,sample_step;
static void emit(Byte c) {
    if (!tui) { putchar(c); fflush(stdout); }
    else if (pr<4) {
        if (c=='\n') { pr++; pc=0; }
        else {
            preview[pr][pc++]=(c>=32 && c<127) ? c : ' ';
            if (pc==76) { pr++; pc=0; }
        }
    }
}

static void generate(int step) {
    sample_step=step;
    uint64_t seed=only ? rng : (UINT64_C(0x9e3779b97f4a7c15)^step)|1;
    if (!tui && !only) printf("--- sample @ step %d ---\n",step);
    memset(preview,0,sizeof preview);
    pr=pc=0;
    int n=0;
    const Byte *p=(const Byte *)prompt;
    for (int i=0;*p || i<tokens;) {
        int token;
        if (*p) {
            Byte c=*p++;
            if (c=='\\' && *p=='n') { c='\n'; p++; }
            token=encode(c);
            emit(c);
        } else {
            if (!n) ids[n++]=0;
            forward(n,n,1);
            token=draw(&seed);
            emit(vocab[0][token]);
            i++;
        }
        if (n==T) { n--; memmove(ids,ids+1,n*sizeof(ID)); }
        ids[n++]=token;
    }
    if (!tui) puts(only ? "" : "\n--- end sample ---");
}

/* Two columns by four pixels per Braille character. Validation points are
 * marked with a cross. 140 x 36 pixels fit in a 24-row terminal. */
static void pixel(Byte grid[9][70],int x,int y) {
    static const int mask[4]={1,2,4,64};
    if (x>=0 && x<140 && y>=0 && y<36)
        grid[y/4][x/2]|=mask[y%4]<<(x%2 ? 3 : 0);
}

static void frame(int step,float loss,float val,float gnorm,float lr,double dt,double elapsed) {
    static float tr[140],va[140],lo=1e30f,hi,best=1e30f,latest;
    static int last=-1;
    int col=(int64_t)step*139/cfg.steps;
    if (step) {
        for (int i=last+1;i<col;i++) tr[i]=last>=0 ? tr[last] : loss;
        tr[col]=loss;
        last=col;
    }
    if (val>=0) { latest=va[col]=val; best=fminf(best,val); }
    if (loss>0) { lo=fminf(lo,loss); hi=fmaxf(hi,loss); }
    if (val>0) { lo=fminf(lo,val); hi=fmaxf(hi,val); }
    if (hi==0) lo=0;
    float range=fmaxf(.001f,hi-lo);
    Byte grid[9][70]={{0}};
    for (int i=0;i<=col;i++) {
        if (tr[i]>0) pixel(grid,i,(int)(35*(hi-tr[i])/range));
        if (va[i]>0) {
            int y=(int)(35*(hi-va[i])/range);
            for (int k=-1;k<=1;k++) { pixel(grid,i+k,y); pixel(grid,i,y+k); }
        }
    }
    printf("\033[H Mini-GPT in C      %llu parameters    %d workers\033[K\n",
           (unsigned long long)cfg.count,workers);
    printf(" L=%d D=%d H=%d FF=%d V=%d   batch=%d sequence=%d\033[K\n",L,D,H,F,V,cfg.B,T);
    printf(" Training loss   validation (+) %.4f   best %.4f\033[K\n",latest,best<1e30f ? best : 0);
    for (int y=0;y<9;y++) {
        printf("%6.3f |",hi-range*y/8);
        for (int x=0;x<70;x++) {
            int c=grid[y][x];
            printf("\xe2%c%c",0xa0+(c>>6),0x80+(c&63));
        }
        printf("\033[K\n");
    }
    printf("       +----------------------------------------------------------------------\n");
    printf(" Step %d/%d [",step,cfg.steps);
    for (int i=0;i<32;i++) putchar((int64_t)step*32>=(int64_t)(i+1)*cfg.steps ? '#' : ' ');
    printf("] %3.0f%%  %.1fs\033[K\n",100.*step/cfg.steps,elapsed);
    printf(" Loss %.4f   gradient %.3f   lr %.6f    %.0f tok/s\033[K\n",
           loss,gnorm,lr,dt>0 ? N/dt : 0);
    printf(" Live sample at step %d\033[K\n",sample_step);
    for (int i=0;i<4;i++) printf(" %s\033[K\n",preview[i]);
    fflush(stdout);
}

static void checkpoint(void) {
    Header h={0x54504741,1,V,D,L,H,F,T,cfg.steps,cfg.count,cfg.eps,cfg.theta,0};
    FILE *f=openfile(save,"wb");
    writeall(f,&h,sizeof h);
    writeall(f,vocab,sizeof vocab);
    writeall(f,weights,cfg.count*4);
    if (fclose(f)) fail("cannot flush checkpoint");
    printf("saved checkpoint %s\n",save);
}

static void train(void) {
    float *losses=NULL,*rates=NULL;
    if (debug) {
        if (mkdir(debug,0755) && errno!=EEXIST) fail("cannot create debug directory");
        losses=floats(cfg.steps); rates=floats(cfg.steps);
        batch(0,&rng);
        dump("meta",&cfg,sizeof cfg);
        dump("init_weights",weights,cfg.count*4);
        dump("batch_x",ids,N*4);
        dump("batch_y",targets,N*4);
    }
    if (tui) printf("\033[2J");
    else printf("Mini-GPT | L=%d D=%d H=%d FF=%d V=%d params=%llu B=%d T=%d threads=%d "
                "train_tok=%zu val_tok=%zu\n",L,D,H,F,V,(unsigned long long)cfg.count,
                cfg.B,T,workers,split,len-split);
    float val=evaluate ? validation() : -1;
    if (!tui && evaluate) printf("step 0 (init) | val_loss=%.6f\n",val);
    if (sample) generate(0);
    if (tui) frame(0,0,val,0,0,0,0);
    double start_time=seconds();
    for (int step=0;step<cfg.steps;step++) {
        double before=seconds();
        if (!debug) batch(0,&rng);
        float lr=rate(step),loss=forward(N,T,0);
        backward();
        if (debug) {
            if (!step) dump("step0_grads",grad,cfg.count*4);
            losses[step]=loss;
            rates[step]=lr;
        }
        float g=adam(step,lr);
        double dt=seconds()-before;
        int s=step+1;
        int eval=evaluate && (s%evaluate==0 || s==cfg.steps);
        val=eval ? validation() : -1;
        if (!tui && (s==1 || s==cfg.steps || eval || (every && s%every==0))) {
            printf("step %d/%d | train_loss=%.6f",s,cfg.steps,loss);
            if (eval) printf(" | val_loss=%.6f",val);
            printf(" | gnorm=%.4f | lr=%.7g | %.2f ms (%.1f tok/s)\n",g,lr,1000*dt,N/dt);
            fflush(stdout);
        }
        if (sample && (s%sample==0 || s==cfg.steps)) generate(s);
        if (tui) frame(s,loss,val,g,lr,dt,seconds()-start_time);
    }
    double elapsed=seconds()-start_time;
    if (debug) {
        dump("losses",losses,cfg.steps*4u);
        dump("lrs",rates,cfg.steps*4u);
        dump("final_weights",weights,cfg.count*4);
        free(losses); free(rates);
    }
    if (save) checkpoint();
    printf("done: %d steps in %.2f s (%.1f train tok/s, threads=%d)\n",cfg.steps,elapsed,
           (double)N*cfg.steps/elapsed,workers);
}

static void usage(int code) {
    fprintf(code ? stderr : stdout,
        "train --data file [--load checkpoint] [--save checkpoint]\n"
        "train --load checkpoint --sample-only [--prompt text]\n"
        "  --layers 6 --dim 192 --heads 6 --hidden 512 --batch 16 --seq 128\n"
        "  --steps 1500 --lr .001 --wd .1 --grad-clip 1 --warmup N --seed 42 -t 16\n"
        "  --eval-every 100 --eval-batches 20 --log-every 50 --sample-every 250\n"
        "  --sample-tokens 200 --temp .8 --topp .95 --tui --plain --dump-debug dir\n");
    exit(code);
}

int main(int argc,char **argv) {
    const struct { const char *name; int *p; } numbers[]={
        {"--layers",&cfg.L},{"--dim",&cfg.D},{"--heads",&cfg.H},{"--hidden",&cfg.F},
        {"--batch",&cfg.B},{"--seq",&cfg.T},{"--steps",&cfg.steps},{"--warmup",&cfg.warmup},
        {"--eval-every",&evaluate},{"--eval-batches",&batches},{"--log-every",&every},
        {"--sample-every",&sample},{"--sample-tokens",&tokens},{"-t",&workers},{NULL,NULL}};
    const struct { const char *name; float *p; } reals[]={
        {"--lr",&cfg.lr},{"--wd",&cfg.wd},{"--grad-clip",&cfg.clip},
        {"--temp",&temp},{"--topp",&topp},{NULL,NULL}};
    for (int i=1;i<argc;i++) {
        const char *a=argv[i];
        if (!strcmp(a,"--sample-only")) { only=1; continue; }
        if (!strcmp(a,"--plain")) { tui=0; continue; }
        if (!strcmp(a,"--tui")) { tui=1; continue; }
        if (!strcmp(a,"--help") || !strcmp(a,"-h")) usage(0);
        if (++i==argc) usage(1);
        const char *s=argv[i];
        if (!strcmp(a,"--data")) data=s;
        else if (!strcmp(a,"--load")) load=s;
        else if (!strcmp(a,"--save")) save=s;
        else if (!strcmp(a,"--prompt")) prompt=s;
        else if (!strcmp(a,"--dump-debug")) debug=s;
        else {
            int j=0;
            char *end;
            errno=0;
            while (reals[j].name && strcmp(a,reals[j].name)) j++;
            if (reals[j].name) {
                float v=strtof(s,&end);
                if (errno || *end || s==end || !isfinite(v) || v<0) usage(1);
                *reals[j].p=v;
            } else {
                unsigned long long v=strtoull(s,&end,10);
                if (errno || *end || s==end || *s=='-') usage(1);
                if (!strcmp(a,"--seed")) { rng=v ? v : 1; continue; }
                j=0;
                while (numbers[j].name && strcmp(a,numbers[j].name)) j++;
                if (!numbers[j].name || v>INT32_MAX) usage(1);
                *numbers[j].p=(int)v;
            }
        }
    }
    if ((only ? !load : !data) || workers<1 || workers>MAX_WORKERS ||
        !cfg.steps || topp>1 || (temp>0 && !isfinite(1/temp))) usage(1);
    if (cfg.warmup<0) cfg.warmup=cfg.steps>1000 ? 100 : cfg.steps/10;
    if (!batches) batches=1;
    if (only) cfg.B=1;
    if (debug) evaluate=sample=0;
    if (tui<0) tui=isatty(STDOUT_FILENO);
    if (debug || only) tui=0;
    setup();
    for (int i=1;i<workers;i++)
        if (pthread_create(&tid[i],NULL,worker,(void *)(intptr_t)i)) fail("cannot start worker");
    if (only) generate(0);
    else train();
    pthread_mutex_lock(&lock);
    job=NULL;
    generation++;
    pthread_cond_broadcast(&start);
    pthread_mutex_unlock(&lock);
    for (int i=1;i<workers;i++) pthread_join(tid[i],NULL);
    return 0;
}
