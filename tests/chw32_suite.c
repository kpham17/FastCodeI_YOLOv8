#define _GNU_SOURCE
#include <immintrin.h>
#include <linux/perf_event.h>
#include <math.h>
#include <omp.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>

#include "chw32.h"
#include "chw32_workloads.h"
#include "batchnorm.h"
#include "maxpool.h"
#include "residual_add.h"
#include "universal_concat.h"
#include "fused_upconcat.h"
#include "silu.h"

#ifdef WITH_MAIN_CONV
void original_fused_1x1(const float *,int,int,int,const float *,const float *,
                        const float *,int,float *,int);
void original_fused_3x3(const float *,int,int,int,const float *,const float *,
                        const float *,int,int,float *,int);
#endif

typedef struct {
    const workload *w;
    int h, oh, out_c, k;
    size_t ni, no, skip_n;
    float *in, *out, *skip, *raw, *weights, *scale, *shift;
    chw32_view in_views[4], split[2];
    int status;
} fixture;

static void fail(const char *what, const char *name) {
    fprintf(stderr, "%s: %s\n", name, what);
    exit(EXIT_FAILURE);
}

static float *allocate(size_t n) {
    float *p = n ? _mm_malloc(n * sizeof(float), 64) : NULL;
    if (n && !p) fail("allocation failed", "suite");
    return p;
}
static uint32_t hash(uint32_t x) {
    x ^= x >> 16;
    x *= UINT32_C(0x7feb352d);
    x ^= x >> 15;
    x *= UINT32_C(0x846ca68b);
    return x ^ (x >> 16);
}
static size_t index32(int h, int y, int x, int c) {
    return ((size_t)(c/32)*h*h + (size_t)y*h+x)*32+c%32;
}
static double silu(double x) {
    return x >= 0 ? x/(1+exp(-x)) : x*exp(x)/(1+exp(x));
}
static int close_value(double ref, float got) {
    return fabs(got - ref) <= 3e-5 + 1.3e-4*fabs(ref);
}
static int fused(enum operation op) { return op == F1 || op == F3; }

static void prepare(fixture *f, const workload *w, int h) {
    *f = (fixture){.w=w, .h=h, .oh=h, .out_c=w->co};
    const enum operation op = w->op;
    if (op <= C3) {
        f->k = op == F1 || op == C1 ? 1 : 3;
        f->oh = (h-1)/w->stride+1;
    } else if (op == UP || op == UPCAT) {
        f->oh *= 2;
        f->out_c = w->ci + (op == UPCAT ? w->co : 0);
    } else if (op == CONCAT) {
        f->out_c = w->ci + (w->views-1)*w->co;
    } else if (op == SPLIT) f->out_c = w->ci;
    const size_t p = (size_t)h*h;
    f->ni = p * chw32_channels(w->ci);
    f->no = (size_t)f->oh*f->oh*chw32_channels(f->out_c);
    f->in = allocate(f->ni);
    f->out = op == SPLIT ? NULL : allocate(f->no);
    for (size_t i = 0; i < f->ni; ++i)
        f->in[i] = (int)(hash(i + 17) % 5001) / 2500.0f - 1;
    if (w->ci == 3) {
        float *rgb = allocate(3*p);
        for (size_t i = 0; i < 3*p; ++i) rgb[i] = (int)(hash(i + 19) % 511) / 255.0f - 1;
        chw32_pack_rgb(rgb,h,h,f->in);
        for (size_t i = 0; i < p; ++i)
            if (memcmp(f->in+i*32,rgb+i*3,3*sizeof(float)))
                fail("RGB pack", w->name);
        for (size_t i = 0; i < p; ++i)
            for (int c = 3; c < 32; ++c)
                if (f->in[i*32+c] != 0) fail("RGB padding", w->name);
        _mm_free(rgb);
    }
    if (op == ADD) f->skip_n = f->ni;
    if (op == UPCAT) f->skip_n = p * 4 * w->co;
    if (op == CONCAT) f->skip_n = p * w->co * (w->views-1);
    f->skip = allocate(f->skip_n);
    for (size_t i = 0; i < f->skip_n; ++i)
        f->skip[i] = (int)(hash(i + 719) % 5001) / 2500.0f - 1;
    if (op == CONCAT) {
        f->in_views[0] = (chw32_view){f->in, w->ci};
        for (int i = 1; i < w->views; ++i)
            f->in_views[i] = (chw32_view){f->skip+(i-1)*p*w->co, w->co};
    }
    if (op == CONCAT || op == UP || op == UPCAT) {
        const uint32_t bits[2] = {0x80000000u,0x7fc01234u};
        memcpy(f->in,bits,sizeof(bits));
        if (f->skip) memcpy(f->skip,bits,sizeof(bits));
    }
    if (f->k || op == BN) {
        f->scale = allocate(chw32_channels(w->co));
        f->shift = allocate(chw32_channels(w->co));
        for (int c = 0; c < w->co; ++c) {
            f->scale[c] = 0.6f + (c%19)*0.025f;
            f->shift[c] = (c%11-5)*0.1f;
        }
        for (int c = w->co; c < chw32_channels(w->co); ++c)
            f->scale[c] = f->shift[c] = 0;
    }
    if (f->k) {
        const int taps = f->k*f->k;
        f->raw = allocate((size_t)w->co*w->ci*taps);
        f->weights = allocate((size_t)chw32_channels(w->co)*chw32_channels(w->ci)*taps);
    }
}

static int tap_channel(int ci, int c, int tap) { return (int)(hash(c*59+tap*131+43)%ci); }

static void weights(fixture *f, int dense) {
    const int taps = f->k*f->k, ci = f->w->ci, co = f->w->co;
    for (int o = 0; o < co; ++o) for (int i = 0; i < ci; ++i)
        for (int t = 0; t < taps; ++t) {
            const size_t q = ((size_t)o*ci+i)*taps+t;
            f->raw[q] = dense || i == tap_channel(ci,o,t)
                ? ((int)(hash(q+1051)%151)-75)*0.0015f : 0;
        }
    chw32_pack_weights(f->raw,ci,co,f->k,f->weights);
}

static void run(fixture *f, int t, int old) {
    const int h=f->h, c=f->w->ci, co=f->w->co;
    const size_t p=(size_t)h*h;
    const float *in=f->in, *skip=f->skip;
    float *out=f->out;
    if (old) {
        switch (f->w->op) {
#ifdef WITH_MAIN_CONV
        case F1: original_fused_1x1(in,h,h,c,f->weights,f->scale,f->shift,co,out,t); break;
        case F3: original_fused_3x3(in,h,h,chw32_channels(c),f->weights,f->scale,
                                    f->shift,co,f->w->stride,out,t); break;
#endif
        case SILU: taylor_SILU(in,h,h,c,out); break;
        case CONCAT: {
            universal_concat_view v[4];
            for (int i=0;i<f->w->views;++i)
                v[i]=(universal_concat_view){f->in_views[i].data,(size_t)f->in_views[i].channels,
                                            p*f->in_views[i].channels};
            f->status=universal_concat_f32(v,f->w->views,out,f->no,1,h,h);
            break;
        }
        case UPCAT: f->status=fused_upconcat_f32(in,f->ni,skip,f->skip_n,out,f->no,h,h,c,co); break;
        case ADD: f->status=residual_add(out,f->no,in,f->ni,skip,f->skip_n,h,h,c); break;
        case BN: f->status=fast_batchnorm_apply_unrolled_nocopy(in,out,1,h,h,c,f->scale,f->shift); break;
        case POOL: f->status=fast_maxpool2d(in,out,1,h,h,c,5,5,1,1,2,2); break;
        default: fail("original timing unavailable",f->w->name);
        }
        return;
    }
    switch (f->w->op) {
    case F1: case F3: case C1: case C3:
        chw32_conv(in,h,h,c,f->weights,co,f->k,f->w->stride,
                   fused(f->w->op)?f->scale:NULL,fused(f->w->op)?f->shift:NULL,out,t);
        break;
    case BN: chw32_bn(in,h,h,c,f->scale,f->shift,out,t); break;
    case SILU: chw32_silu(in,h,h,c,out,t); break;
    case POOL: chw32_maxpool5(in,h,h,c,out,t); break;
    case SPLIT: f->status=chw32_split(in,h,h,c,co,f->split); break;
    case CONCAT: chw32_concat(f->in_views,f->w->views,h,h,out,t); break;
    case UP: chw32_upsample2(in,h,h,c,out,t); break;
    case UPCAT: chw32_upconcat2(in,h,h,c,skip,co,out,t); break;
    case ADD: chw32_add(in,skip,h,h,c,out,t); break;
    }
}

static int old_parallel(enum operation op) {
    return op == F1 || op == F3 || op == SILU;
}

static int old_available(enum operation op) {
#ifdef WITH_MAIN_CONV
    if (op == F1 || op == F3) return 1;
#endif
    return op == CONCAT || op == UPCAT || op == ADD || op == BN || op == POOL || op == SILU;
}

static double conv_value(const fixture *f, int y, int x, int o, int dense) {
    const int k=f->k, stride=f->w->stride, ci=f->w->ci, h=f->h;
    double sum=0;
    for (int ky=0;ky<k;++ky) for (int kx=0;kx<k;++kx) {
        int iy=y*stride+ky-k/2, ix=x*stride+kx-k/2;
        if ((unsigned)iy >= (unsigned)h || (unsigned)ix >= (unsigned)h) continue;
        const int tap=ky*k+kx;
        const int start=dense ? 0 : tap_channel(ci,o,tap), n=dense ? ci : start+1;
        for (int i=start;i<n;++i)
            sum += (double)f->in[index32(h,iy,ix,i)]*f->raw[((size_t)o*ci+i)*k*k+tap];
    }
    return fused(f->w->op) ? silu(sum*f->scale[o]+f->shift[o]) : sum;
}
static void assert_value(const fixture *f,int y,int x,int c,double expected) {
    const float got=f->out[index32(f->oh,y,x,c)];
    if (!close_value(expected,got)) {
        fprintf(stderr,"%s input %d C%d (%d,%d,%d) got %.9g expected %.12g\n",
                f->w->name,f->h,f->w->ci,y,x,c,got,expected);
        exit(EXIT_FAILURE);
    }
}
static void check_dense(const fixture *f) {
    for (int q=0;q<512;++q) {
        const int h=f->oh, c=hash(q*7+7)%f->w->co;
        const int y=q<20 ? (q&1 ? h-1:0) : (int)(hash(q*13+5)%h);
        const int x=q<20 ? (q&2 ? h-1:0) : (int)(hash(q*17+9)%h);
        assert_value(f,y,x,c,conv_value(f,y,x,c,1));
    }
}
static void check_sparse(const fixture *f) {
    const int h=f->oh;
    for (int c=0;c<chw32_channels(f->w->co);++c)
        for (int y=0;y<h;++y) for (int x=0;x<h;++x)
            assert_value(f,y,x,c,c<f->w->co?conv_value(f,y,x,c,0):0);
}

static void check_memory(const fixture *f) {
    const int h=f->h, oh=f->oh, c=f->w->ci;
    const size_t p=(size_t)h*h;
    const float *in=f->in, *out=f->out;
    if (f->status) fail("nonzero status", f->w->name);
    switch (f->w->op) {
    case SPLIT:
        if (f->split[0].data!=in || f->split[1].data!=in+p*f->w->co ||
            f->split[0].channels!=f->w->co || f->split[1].channels!=c-f->w->co)
            fail("split view",f->w->name);
        break;
    case CONCAT:
        for (int j=0;j<f->w->views;++j) {
            const size_t n=p*f->in_views[j].channels;
            if (memcmp(out,f->in_views[j].data,n*sizeof(float))) fail("concat bit comparison",f->w->name);
            out+=n;
        }
        break;
    case UP: case UPCAT:
        for (int b=0;b<c;b+=32) for (int y=0;y<oh;++y) for (int x=0;x<oh;++x)
            if (memcmp(out+index32(oh,y,x,b),in+index32(h,y/2,x/2,b),32*sizeof(float)))
                fail("upsample bit comparison",f->w->name);
        if (f->skip_n && memcmp(out+p*4*c,f->skip,f->skip_n*sizeof(float)))
            fail("upconcat skip bit comparison",f->w->name);
        break;
    case ADD:
        for (size_t i=0;i<f->ni;++i)
            if (out[i] != in[i]+f->skip[i]) fail("residual sum",f->w->name);
        break;
    case SILU:
        for (size_t i=0;i<f->ni;++i)
            if (!close_value(silu(in[i]),out[i])) fail("standalone SiLU",f->w->name);
        break;
    case BN:
        for (int b=0;b<c;b+=32) for (size_t i=0;i<p;++i) for (int j=0;j<32;++j) {
            const size_t ix=(size_t)b*p+i*32+j;
            if (out[ix]!=fmaf(in[ix],f->scale[b+j],f->shift[b+j]))
                fail("standalone BatchNorm",f->w->name);
        }
        break;
    case POOL:
        for (int b=0;b<c;b+=32) for (int y=0;y<h;++y) for (int x=0;x<h;++x) {
            float maximum[32];
            for (int j=0;j<32;++j) maximum[j]=-INFINITY;
            for (int yy=y-2;yy<=y+2;++yy) for (int xx=x-2;xx<=x+2;++xx) {
                if ((unsigned)yy>=(unsigned)h || (unsigned)xx>=(unsigned)h) continue;
                const float *src=in+index32(h,yy,xx,b);
                for (int j=0;j<32;++j) if (src[j]>maximum[j]) maximum[j]=src[j];
            }
            if (memcmp(maximum,out+index32(h,y,x,b),sizeof(maximum)))
                fail("max pool reference",f->w->name);
        }
        break;
    default: fail("unexpected test operation",f->w->name);
    }
}

static void check(fixture *f,int resolution,int threads) {
    float *gold = allocate(f->out && threads==0 ? f->no : 0);
    const size_t bytes=f->no*sizeof(float);
    const int first=threads ? threads : 1, last=threads ? threads : 8;
    for (int dense=0;dense<=!!f->k;++dense) {
        if (f->k) weights(f,dense);
        for (int t=first;t<=last;t*=2) {
            if (f->out) memset(f->out,0xff,bytes);
            run(f,t,0);
            if (gold && t==first) memcpy(gold,f->out,bytes);
            if (gold && t!=first && memcmp(gold,f->out,bytes)) fail("cross-thread bit comparison",f->w->name);
            if (f->k && dense) check_dense(f);
            else if (t==first || !gold) {
                if (f->k) check_sparse(f);
                else check_memory(f);
            }
            if (!f->k || dense) {
                printf("PASS,%d,%s,%d\n",resolution,f->w->name,t);
                fflush(stdout);
            }
        }
    }
    _mm_free(gold);
}

static double now(void) {
    struct timespec t;
    if (clock_gettime(CLOCK_MONOTONIC_RAW,&t)) fail("clock_gettime","benchmark");
    return t.tv_sec+t.tv_nsec*1e-9;
}
static int order(const void *a,const void *b) {
    double x=*(const double *)a, y=*(const double *)b;
    return (x>y)-(x<y);
}

static int open_cycles(void) {
    struct perf_event_attr attr={0};
    attr.type=PERF_TYPE_HARDWARE;
    attr.size=sizeof(attr);
    attr.config=PERF_COUNT_HW_CPU_CYCLES;
    attr.disabled=1;
    attr.exclude_kernel=1;
    attr.exclude_hv=1;
    return (int)syscall(SYS_perf_event_open,&attr,0,-1,-1,0);
}
static double conv_flops(const fixture *f) {
    if (!f->k) return 0;
    size_t valid=0;
    for (int y=0;y<f->oh;++y) for (int tap=0;tap<f->k;++tap) {
        const int iy=y*f->w->stride+tap-f->k/2;
        valid+=(unsigned)iy<(unsigned)f->h;
    }
    return 2.0*valid*valid*f->w->ci*f->w->co;
}

static void check_original_pool(const fixture *f) {
    const int h = f->h, c = f->w->ci;
    for (int b = 0; b < c; b += 16)
        for (int y = 0; y < h; ++y) for (int x = 0; x < h; ++x)
            for (int i = 0; i < 16; ++i) {
                const size_t offset = ((size_t)(b/16)*h*h + (size_t)y*h + x)*16 + i;
                const float v = scalar_maxpool_pixel_chw16(f->in,h,h,c,0,y,x,b+i,5,5,1,1,2,2);
                if (v != f->out[offset]) fail("main maxpool reference", f->w->name);
            }
}

static void measure(fixture *f,int resolution,int threads,int repeats,int old) {
    if (f->k) weights(f,1);
    for (int i=0;i<3;++i) run(f,threads,old);
    if (f->status) fail("kernel rejected benchmark shape",f->w->name);
    if (f->k) check_dense(f);
    if (old && f->w->op==POOL) check_original_pool(f);
    const int fd=threads==1 ? open_cycles():-1;
    double samples[101];
    const int batch=f->w->op==SPLIT ? 4096 : 1;
    uint64_t cycles=0;
    int counter_ok=fd>=0;
    for (int i=0;i<repeats;++i) {
        uint64_t sample=0;
        if (counter_ok && (ioctl(fd,PERF_EVENT_IOC_RESET,0) ||
                           ioctl(fd,PERF_EVENT_IOC_ENABLE,0))) counter_ok=0;
        const double start=now();
        for (int j=0;j<batch;++j) run(f,threads,old);
        samples[i]=(now()-start)/batch;
        if (counter_ok) {
            if (ioctl(fd,PERF_EVENT_IOC_DISABLE,0) ||
                read(fd,&sample,sizeof(sample))!=(ssize_t)sizeof(sample))
                counter_ok=0;
            else
                cycles+=sample;
        }
    }
    if (fd>=0) close(fd);
    qsort(samples,repeats,sizeof(*samples),order);
    double bytes=f->w->op==SPLIT ? 0 : 4.0*(f->ni+f->no+f->skip_n);
    if (f->k) bytes+=4.0*chw32_channels(f->w->ci)*chw32_channels(f->w->co)*f->k*f->k;
    printf("%s,%d,%s,%s,%d,%d,%d,%d,%d,%d,%.0f,%.0f,%.8g,%.8g,%.1f\n",
           old?"main":"chw32",resolution,f->w->name,op_names[f->w->op],f->h,f->w->ci,
           f->oh,f->out_c,f->w->stride,threads,bytes,conv_flops(f),
           samples[repeats/2]*1e6,samples[0]*1e6,counter_ok ? (double)cycles/(repeats*batch) : 0.0);
    fflush(stdout);
}

int main(int argc,char **argv) {
    if (argc<4 || argc>6) {
        fprintf(stderr,"usage: %s check|bench|original IMAGE THREADS [REPEATS] [CASE|KERNEL]\n",argv[0]);
        return EXIT_FAILURE;
    }
    const int test=!strcmp(argv[1],"check"), old=!strcmp(argv[1],"original");
    const int resolution=atoi(argv[2]), t=atoi(argv[3]), reps=argc>=5?atoi(argv[4]):9;
    if ((!test && !old && strcmp(argv[1],"bench")) || (t!=1 && t!=2 && t!=4 && t!=8 && !(test && !t)) ||
        resolution<32 || resolution>2048 || resolution%32 || reps<3 || reps>101 || !(reps&1))
        fail("invalid arguments","suite");
    if (!test) puts("version,image,case,kernel,Hin,Cin,Hout,Cout,stride,threads,bytes,flops,median_us,min_us,mean_core_cycles");
    int selected=0;
    for (size_t i=0;i<sizeof(model)/sizeof(*model);++i) {
        const workload *w=&model[i];
        if (old && (!old_available(w->op) || (t>1 && !old_parallel(w->op)))) continue;
        if (argc==6 && strcmp(argv[5],w->name) && strcmp(argv[5],op_names[w->op])) continue;
        fixture f;
        prepare(&f,w,resolution/w->down);
        if (test) check(&f,resolution,t);
        else measure(&f,resolution,t,reps,old);
        _mm_free(f.in); _mm_free(f.out); _mm_free(f.skip);
        _mm_free(f.raw); _mm_free(f.weights); _mm_free(f.scale); _mm_free(f.shift);
        ++selected;
    }
    if (!selected) fail("no matching workload","suite");
    return EXIT_SUCCESS;
}
