/* Store successive positions of the same KV head next to each other. */
enum { HEADS = KV/H, QKV = Q+2*KV };
static float keys[L][HEADS][T][H], values[L][HEADS][T][H], logits[V];
static float qkv[PREFILL*QKV], att[PREFILL*Q];

static void embed(ID token, int pos, float *x, float *sn, float *cs) {
    const int8_t *r = (const int8_t *)embedding + token*(D+D/32*scale_bytes);
    for (int i=0; i<D; i++) x[i] = r[i]*scale(r+D,i/32);

    double angle = pos;
    for (int i=0; i<H/2; i++, angle *= 0.8058421877614819) { /* 1e6^(-2/H) */
        sn[i] = sine(angle);
        cs[i] = sine(angle + 1.5707963267948966);
    }
}

typedef struct { int layer, base, lanes, parts; } Attention;

static void attend(void *arg, size_t part) {
    const Attention *a = arg;
    float score[T];
    /* A worker owns both queries sharing each of its key/value heads. */
    for (int kv=part; kv<HEADS; kv+=a->parts)
    for (int lane=0; lane<a->lanes; lane++)
    for (int head=2*kv; head<2*kv+2; head++) {
        int pos = a->base + lane;
        const float *q = qkv + lane*QKV + head*H;
        float *out = att + lane*Q + head*H;
        const float (*k)[H] = keys[a->layer][kv], (*v)[H] = values[a->layer][kv];
        float peak = -0x1.fffffep127f, sum = 0;
        for (int t=0; t<=pos; t++) {
            score[t] = dot(q,k[t],H) * 0.08838834764831845f;
            if (score[t] > peak) peak = score[t];
        }
        int t = 0;
        float lanes[8] = {0};
        for (; t+7<=pos; t+=8)
            for (int j=0; j<8; j++)
                lanes[j] += (score[t+j] = negexp(score[t+j]-peak));
        for (int j=0; j<4; j++) lanes[j] += lanes[j+4];
        sum = (lanes[0]+lanes[1])+(lanes[2]+lanes[3]);
        for (; t<=pos; t++) sum += (score[t] = negexp(score[t]-peak));
        float inv = 1/sum;
        for (int i=0; i<H; i++) out[i] = 0;
        for (int t=0; t<=pos; t++) {
            float p = score[t]*inv;
            for (int i=0; i<H; i++) out[i] = madd(p,v[t][i],out[i]);
        }
    }
}

/* Run each transformer layer across a small tile of prompt positions. The
 * positions share weight reads, never activation state or attention scores. */
static void forward_batch(const ID *tokens, int pos, int n, int predict) {
    static float x[PREFILL*D], z[PREFILL*D];
    static float gate[PREFILL*2*F], hidden[PREFILL*F];
    static float sin_table[PREFILL][H/2], cos_table[PREFILL][H/2];

    for (int t=0; t<n; t++)
        embed(tokens[t],pos+t,x+t*D,sin_table[t],cos_table[t]);

    const Byte *w = blocks;
    for (int l=0; l<L; l++) {
        const float *norm = (const void *)w;
        w += (2*D+2*H)*4;
        for (int t=0; t<n; t++) rms(z+t*D,x+t*D,norm,D);
        w = project(w,qkv,z,QKV,D,n);
        /* Publish the tile before launching workers. Each query's attention
         * loop ends at its own position, so it cannot read future tokens. */
        for (int t=0; t<n; t++) {
            float *q = qkv+t*QKV;
            rotate(q,norm+D,Q,sin_table[t],cos_table[t]);
            rotate(q+Q,norm+D+H,KV,sin_table[t],cos_table[t]);
            for (int h=0; h<HEADS; h++) {
                memcpy(keys[l][h][pos+t],q+Q+h*H,H*sizeof(float));
                memcpy(values[l][h][pos+t],q+Q+KV+h*H,H*sizeof(float));
            }
        }
        int parts = threads < HEADS ? threads : HEADS;
        Attention a = {l,pos,n,n*(pos+n) < 128 ? 1 : parts};
        parallel(a.parts,&a,attend);
        w = project(w,z,att,D,Q,n);
        for (int i=0; i<n*D; i++) x[i] += z[i];
        for (int t=0; t<n; t++) rms(z+t*D,x+t*D,norm+D+2*H,D);
        w = project(w,gate,z,2*F,D,n);
        for (int t=0; t<n; t++) {
            const float *gates = gate+t*2*F;
            for (int i=0; i<F; i++) {
                float g = gates[i], e = negexp(g<0 ? g : -g);
                hidden[t*F+i] = g*(g<0 ? e : 1)/(1+e)*gates[F+i];
            }
        }
        w = project(w,z,hidden,D,F,n);
        for (int i=0; i<n*D; i++) x[i] += z[i];
    }
    if (predict) {
        rms(z,x+(n-1)*D,final,D);
        project(embedding,logits,z,V,D,1);
    }
}

static void forward(ID token, int pos, int predict) {
    forward_batch(&token,pos,1,predict);
}
