/* Preserve the order of the pinned eight-lane reductions in scalar C. */
static float sum4(const float *a) { return (a[0]+a[1])+(a[2]+a[3]); }
static void reduce32(float *a) {
    for (int i=0;i<8;i++) a[i]=(a[i]+a[i+8])+(a[i+16]+a[i+24]);
}
static float fold8(float *a) {
    for (int i=0;i<4;i++) a[i]+=a[i+4];
    return sum4(a);
}
static float dot(const float *a,const float *b,int n) {
    float v[32]={0};
    for (int i=0;i<n;i+=32)
        for (int j=0;j<32;j++) v[j]=ma(a[i+j],b[i+j],v[j]);
    reduce32(v);
    return fold8(v);
}
static void rms(float *out,const float *in,const float *weight,int n) {
    float s=1/__builtin_sqrtf(dot(in,in,n)/n+model->eps);
    for (int i=0;i<n;i++) out[i]=in[i]*s*weight[i];
}

/* All inputs are small enough for the integer part to be exact. */
static int rounded(float v) {
    return (int)((v+0x1.8p23f)-0x1.8p23f);
}
static float negexp(float x) {
    if (!(x>=-87.33654475f)) return 0;
    int k=rounded(x*1.44269504f);
    union { uint32_t u; float f; } pow2={(uint32_t)(k+127)<<23};
    x=ma(k,-.693359375f,x);
    x=ma(k,.000212194440f,x);
    float y=ma(1.f/720,x,1.f/120);
    y=ma(y,x,1.f/24);
    y=ma(y,x,1.f/6);
    y=ma(y,x,.5f);
    y=ma(y,x,1);
    return pow2.f*ma(y,x,1);
}
static void softmax(float *a,int n) {
    float high=a[0], v[8]={0};
    for (int i=1;i<n;i++) if (a[i]>high) high=a[i];
    int i=0;
    for (;i+7<n;i+=8)
        for (int j=0;j<8;j++) v[j]+=(a[i+j]=negexp(a[i+j]-high));
    float s=fold8(v);
    for (;i<n;i++) s+=(a[i]=negexp(a[i]-high));
    s=1/s;
    for (i=0;i<n;i++) a[i]*=s;
}

/* Compute the same inverse frequencies without importing a firmware libm. */
static void rope(int pos) {
    static double freq[MAX_K/2];
    if (!pos) {
        const double ln2=.69314718055994530942;
        double m=model->theta;
        int e=0;
        while (m>=1.4142135623730951) m*=.5, e++;
        double t=(m-1)/(m+1), p=1./13;
        for (int j=11;j>=1;j-=2) p=mad(p,t*t,1./j);
        double step=-mad(e,ln2,2*(p*t))/H;
        static const double co[]={1,1,.5,1./6,1./24,1./120,1./720,1./5040,
                                  1./40320,1./362880,1./3628800};
        for (int i=0;i<H/2;i++) {
            double a=2*i*step;
            int k=(int)(a*1.4426950408889634-.5);
            union { uint64_t u; double d; } power={(uint64_t)(k+1023)<<52};
            a=mad(-k,ln2,a);
            p=co[10];
            for (int j=9;j>=0;j--) p=mad(p,a,co[j]);
            freq[i]=p*power.d;
        }
    }
    for (int i=0;i<H/2;i++) {
        double a=pos*freq[i];
        int q=(int)(a*.63661977236758134308+.5);
        a=mad(-q,0x1.921fb544p0,a);
        a=mad(-q,0x1.0b4611a626331p-34,a);
        double b=a*a;
        double s=mad(-1./39916800,b,1./362880), c=mad(-1./3628800,b,1./40320);
        s=mad(s,b,-1./5040); c=mad(c,b,-1./720);
        s=mad(s,b,1./120); c=mad(c,b,1./24);
        s=mad(s,b,-1./6); c=mad(c,b,-.5);
        s=mad(s,b,1)*a; c=mad(c,b,1);
        sn[i]=(float)((q&2?-1:1)*(q&1?c:s));
        cs[i]=(float)(((q+1)&2?-1:1)*(q&1?s:c));
    }
}
