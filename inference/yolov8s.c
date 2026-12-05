#define _POSIX_C_SOURCE 200809L
#include "yolov8s.h"
#include "chw32.h"

#include <errno.h>
#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { MAX_CONVS=64, MAX_TENSORS=192, MAX_OPS=160, MAX_INPUTS=4 };
enum kernel { CONV, ADD, CONCAT, POOL, UP, UPCAT };

typedef struct {
    int ci, co, k, stride;
    float *packed, *scale, *shift;
} weights;

struct y8_weights {
    int count;
    weights conv[MAX_CONVS];
};

typedef struct {
    int h, c, owner, first, last;
    size_t offset, count;
} tensor;

typedef struct {
    enum kernel kind;
    int dst, n, src[MAX_INPUTS], weight, layer, last_in_layer;
} call;

struct y8_context {
    const y8_weights *weights;
    tensor tensors[MAX_TENSORS];
    call calls[MAX_OPS];
    int layers[Y8_LAYERS];
    int num_tensors, num_calls, num_weights, error, ready;
    float *arena;
    y8_buffer_info info;
};

static float *allocate(size_t count) {
    void *mem = NULL;
    int result = posix_memalign(&mem, 64, count*sizeof(float));
    if (result) errno = result;
    return mem;
}

static int read_exact(FILE *f, void *destination, size_t n) {
    return fread(destination, 1, n, f) == n;
}

void y8_unload(y8_weights *w) {
    if (!w) return;
    for (int i=0; i<w->count; ++i) {
        free(w->conv[i].packed);
        free(w->conv[i].scale);
        free(w->conv[i].shift);
    }
    free(w);
}

y8_weights *y8_load(const char *path) {
    if (!path) { errno=EINVAL; return NULL; }
    FILE *f=fopen(path,"rb");
    if (!f) return NULL;
    y8_weights *model=calloc(1,sizeof(*model));
    float *raw=NULL, *bn=NULL;
    unsigned char magic[8];
    uint32_t count;
    int error=EINVAL;
    if (!model) { error=ENOMEM; goto fail; }
    if (!read_exact(f,magic,sizeof(magic)) || memcmp(magic,"Y8SFP32\1",8) ||
        !read_exact(f,&count,sizeof(count)) || !count || count>MAX_CONVS) goto fail;
    model->count=(int)count;
    for (int i=0; i<model->count; ++i) {
        uint32_t d[5];
        float eps;
        if (!read_exact(f,d,sizeof(d)) || !read_exact(f,&eps,sizeof(eps)) ||
            (!d[0] || d[0]>1024 || (d[0]!=3 && d[0]%32)) ||
            (!d[1] || d[1]>1024 || d[1]%32) || (d[2]!=1 && d[2]!=3) ||
            (d[3]!=1 && (d[2]!=3 || d[3]!=2)) || d[4]>1 ||
            !(eps>0 && isfinite(eps))) goto fail;
        weights *w=&model->conv[i];
        w->ci=d[0]; w->co=d[1]; w->k=d[2]; w->stride=d[3];
        size_t rk=(size_t)w->ci*w->co*w->k*w->k;
        size_t pk=(size_t)chw32_channels(w->ci)*w->co*w->k*w->k;
        size_t bc=(size_t)w->co*(4+d[4]);
        raw=malloc(rk*sizeof(float));
        bn=malloc(bc*sizeof(float));
        w->packed=allocate(pk);
        w->scale=allocate(w->co);
        w->shift=allocate(w->co);
        if (!raw || !bn || !w->packed || !w->scale || !w->shift) {
            error=ENOMEM;
            goto fail;
        }
        if (!read_exact(f,raw,rk*sizeof(float)) || !read_exact(f,bn,bc*sizeof(float))) goto fail;
        for (size_t k=0; k<bc; ++k) if (!isfinite(bn[k])) goto fail;
        for (int k=0; k<w->co; ++k) if (!(bn[w->co+k]+eps>0)) goto fail;
        chw32_pack_weights(raw,w->ci,w->co,w->k,w->packed);
        chw32_prepare_bn(bn,bn+w->co,bn+2*w->co,bn+3*w->co,
                        d[4]?bn+4*w->co:NULL,eps,w->co,w->scale,w->shift);
        free(raw); raw=NULL;
        free(bn); bn=NULL;
    }
    if (fgetc(f)!=EOF || ferror(f)) goto fail;
    fclose(f);
    return model;
fail:
    free(raw);
    free(bn);
    y8_unload(model);
    fclose(f);
    errno=error;
    return NULL;
}

static int root(y8_context *s, int h, int c) {
    if (s->num_tensors==MAX_TENSORS || h<=0 || !chw32_channels(c)) {
        s->error=1;
        return 0;
    }
    int id=s->num_tensors++;
    s->tensors[id]=(tensor){h,c,id,INT_MAX,-1,0,(size_t)h*h*chw32_channels(c)};
    return id;
}

static int view(y8_context *s, int id, int first, int c) {
    tensor parent=s->tensors[id];
    if (s->num_tensors==MAX_TENSORS || first<0 || c<=0 ||
        first%32 || c%32 || first+c>parent.c) {
        s->error=1;
        return 0;
    }
    int h=parent.h, child=s->num_tensors++;
    s->tensors[child]=(tensor){h,c,parent.owner,0,0,
                              parent.offset+(size_t)h*h*first,(size_t)h*h*c};
    return child;
}

static void emit(y8_context *s, enum kernel kind, int dst, const int src[],
                 int n, int weight) {
    if (s->error || s->num_calls==MAX_OPS) { s->error=1; return; }
    tensor *d=&s->tensors[s->tensors[dst].owner];
    int i=s->num_calls++;
    if (d->first==INT_MAX) d->first=i;
    d->last=i;
    call *op=&s->calls[i];
    *op=(call){.kind=kind,.dst=dst,.n=n,.weight=weight};
    for (int j=0;j<n;++j) {
        op->src[j]=src[j];
        s->tensors[s->tensors[src[j]].owner].last=i;
    }
}

static int conv_to(y8_context *s,int src,int dst,int c,int k,int stride) {
    tensor a=s->tensors[src], b=s->tensors[dst];
    if (s->num_weights>=s->weights->count || b.c!=c || b.h!=(a.h-1)/stride+1) {
        s->error=1;
        return dst;
    }
    const weights *w=&s->weights->conv[s->num_weights];
    if (w->ci!=a.c || w->co!=c || w->k!=k || w->stride!=stride) {
        s->error=1;
        return dst;
    }
    int taps=0;
    for (int y=0; y<b.h; ++y) for (int t=0;t<k;++t)
        taps+=(unsigned)(y*stride+t-k/2)<(unsigned)a.h;
    s->info.conv_flops+=2.0*taps*taps*a.c*b.c;
    emit(s,CONV,dst,&src,1,s->num_weights++);
    return dst;
}

static int conv(y8_context *s,int src,int c,int k,int stride) {
    int dst=root(s,(s->tensors[src].h-1)/stride+1,c);
    return conv_to(s,src,dst,c,k,stride);
}

static int concat(y8_context *s,const int src[],int n) {
    int channels=0;
    for (int j=0;j<n;++j) channels+=s->tensors[src[j]].c;
    int dst=root(s,s->tensors[src[0]].h,channels);
    emit(s,CONCAT,dst,src,n,-1);
    return dst;
}

static int c2f(y8_context *s,int src,int c,int n,int skip) {
    int hidden=c/2, parts[MAX_INPUTS];
    int stem=conv(s,src,c,1,1);
    parts[0]=view(s,stem,0,hidden);
    parts[1]=view(s,stem,hidden,hidden);
    for (int j=0;j<n;++j) {
        int in=parts[1+j];
        int tmp=conv(s,in,hidden,3,1);
        int out=conv(s,tmp,hidden,3,1);
        if (skip) emit(s,ADD,out,(int[]){out,in},2,-1);
        parts[2+j]=out;
    }
    return conv(s,concat(s,parts,2+n),c,1,1);
}

static int sppf(y8_context *s,int src) {
    int parts[4], h=s->tensors[src].h;
    parts[0]=conv(s,src,256,1,1);
    for (int j=1;j<4;++j) {
        parts[j]=root(s,h,256);
        emit(s,POOL,parts[j],&parts[j-1],1,-1);
    }
    return conv(s,concat(s,parts,4),512,1,1);
}

static int upsample(y8_context *s,int src) {
    const tensor a=s->tensors[src];
    int dst=root(s,2*a.h,a.c);
    emit(s,UP,dst,&src,1,-1);
    return dst;
}

static void graph(y8_context *s,int side) {
    root(s,side,3);
    int *l=s->layers;
    for (int i=0;i<Y8_LAYERS;++i) {
        int a=i?l[i-1]:0, out;
        int start=s->num_calls;
        switch(i) {
        case 0: out=conv(s,a,32,3,2); break;
        case 1: out=conv(s,a,64,3,2); break;
        case 2: out=c2f(s,a,64,1,1); break;
        case 3: out=conv(s,a,128,3,2); break;
        case 4: out=c2f(s,a,128,2,1); break;
        case 5: out=conv(s,a,256,3,2); break;
        case 6: out=c2f(s,a,256,2,1); break;
        case 7: out=conv(s,a,512,3,2); break;
        case 8: out=c2f(s,a,512,1,1); break;
        case 9: out=sppf(s,a); break;
        case 10: case 13: out=upsample(s,a); break;
        case 11: out=concat(s,(int[]){a,l[6]},2); break;
        case 12: out=c2f(s,a,256,1,0); break;
        case 14: out=concat(s,(int[]){a,l[4]},2); break;
        case 15: out=c2f(s,a,128,1,0); break;
        case 16: out=conv(s,a,128,3,2); break;
        case 17: out=concat(s,(int[]){a,l[12]},2); break;
        case 18: out=c2f(s,a,256,1,0); break;
        case 19: out=conv(s,a,256,3,2); break;
        case 20: out=concat(s,(int[]){a,l[9]},2); break;
        default: out=c2f(s,a,512,1,0); break;
        }
        if (s->error) return;
        l[i]=out;
        for (int j=start;j<s->num_calls;++j) s->calls[j].layer=i;
        s->calls[s->num_calls-1].last_in_layer=1;
    }
    for (int i=15;i<Y8_LAYERS;i+=3)
        s->tensors[s->tensors[l[i]].owner].last=s->num_calls;
}

static size_t place(y8_context *s) {
    size_t high=0, peak=0;
    for (int step=0;step<=s->num_calls;++step) {
        size_t live=0;
        for (int i=1;i<s->num_tensors;++i) {
            tensor *t=&s->tensors[i];
            if (t->owner!=i || t->first>step || t->last<step) continue;
            live+=t->count;
            if (t->first!=step) continue;
            /* A source and destination at the same operation are live together. */
            size_t off=0, next;
            do {
                next=off;
                for (int j=1;j<s->num_tensors;++j) {
                    const tensor *u=&s->tensors[j];
                    if (u->owner!=j || u->last<step ||
                        u->first>step || (u->first==step && j>=i)) continue;
                    const size_t end=u->offset+u->count;
                    if (off<end && u->offset<off+t->count && end>next) next=end;
                }
                if (next==off) break;
                off=next;
            } while (1);
            t->offset=off;
            if (off+t->count>high) high=off+t->count;
        }
        if (live>peak) peak=live;
    }
    s->info.peak_live_bytes=peak*sizeof(float);
    return high;
}

y8_context *y8_create(const y8_weights *w,int side,unsigned flags) {
    if (!w || side<32 || side>2048 || side%32 || flags) {
        errno=EINVAL;
        return NULL;
    }
    y8_context *s=calloc(1,sizeof(*s));
    if (!s) return NULL;
    s->weights=w;
    graph(s,side);
    if (s->error || s->num_weights!=w->count) {
        free(s);
        errno=EINVAL;
        return NULL;
    }
    size_t count=place(s);
    s->arena=allocate(count);
    if (!s->arena) { free(s); return NULL; }
    memset(s->arena,0,count*sizeof(float));
    s->info.arena_bytes=count*sizeof(float);
    s->info.input_bytes=s->tensors[0].count*sizeof(float);
    return s;
}

void y8_destroy(y8_context *s) {
    if (!s) return;
    free(s->arena);
    free(s);
}

int y8_info(const y8_context *s,y8_buffer_info *info) {
    if (!s || !info) return -1;
    *info=s->info;
    return 0;
}

static float *location(const y8_context *s,int id) {
    tensor t=s->tensors[id];
    size_t offset=t.offset;
    if (t.owner!=id) offset+=s->tensors[t.owner].offset;
    return s->arena+offset;
}

static void execute(const y8_context *s,const call *op,const float *rgb,int threads) {
    const int a=op->src[0];
    const float *src=a?location(s,a):rgb;
    float *dst=location(s,op->dst);
    const tensor t=s->tensors[a];
    switch (op->kind) {
    case CONV: {
        const weights *w=&s->weights->conv[op->weight];
        chw32_conv(src,t.h,t.h,t.c,w->packed,w->co,w->k,w->stride,w->scale,w->shift,dst,threads);
        break;
    }
    case ADD:
        chw32_add(src,location(s,op->src[1]),t.h,t.h,t.c,dst,threads);
        break;
    case CONCAT: {
        chw32_view parts[MAX_INPUTS];
        for (int i=0;i<op->n;++i)
            parts[i]=(chw32_view){location(s,op->src[i]),s->tensors[op->src[i]].c};
        chw32_concat(parts,op->n,t.h,t.h,dst,threads);
        break;
    }
    case POOL: chw32_maxpool5(src,t.h,t.h,t.c,dst,threads); break;
    case UP: chw32_upsample2(src,t.h,t.h,t.c,dst,threads); break;
    case UPCAT:
        chw32_upconcat2(src,t.h,t.h,t.c,location(s,op->src[1]),
                       s->tensors[op->src[1]].c,dst,threads);
        break;
    }
}

static double ticks(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC_RAW,&t);
    return 1000.0*t.tv_sec + t.tv_nsec*1e-6;
}

int y8_run(y8_context *s,const float *rgb,int threads,y8_trace trace,
           void *data,y8_profile *profile) {
    if (!s) return -1;
    s->ready=0;
    if (!rgb || (uintptr_t)rgb%64 || threads<1 || threads>8) return -1;
    if (profile) memset(profile,0,sizeof(*profile));
    for (int i=0;i<s->num_calls;++i) {
        const call *op=&s->calls[i];
        double start=profile?ticks():0;
        execute(s,op,rgb,threads);
        if (profile) {
            double ms=ticks()-start;
            profile->layer_ms[op->layer]+=ms;
            profile->kernel_ms[op->kind]+=ms;
            ++profile->calls[op->kind];
        }
        if (trace && op->last_in_layer) {
            int id=s->layers[op->layer];
            tensor d=s->tensors[id];
            if (trace(op->layer,location(s,id),d.h,d.c,data)) return -1;
        }
    }
    s->ready=1;
    return 0;
}

const float *y8_feature(const y8_context *s,int layer) {
    if (!s || !s->ready || (layer!=15 && layer!=18 && layer!=21)) return NULL;
    return location(s,s->layers[layer]);
}
