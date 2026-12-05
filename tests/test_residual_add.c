#define _GNU_SOURCE
#include "residual_add.h"
#include "memory_kernel_fixtures.h"
#include <fenv.h>
#include <math.h>
#include <stdio.h>
#include <sys/mman.h>
#include <unistd.h>
#define CHECK(x) do { if(!(x)) { fprintf(stderr,"FAIL line %d: %s\n",__LINE__,#x);exit(1); } } while(0)
static size_t cases;
typedef struct { float *p,*base; size_t n,bytes; int guard; } buffer;
static buffer buf(size_t n,int guard,int unaligned) {
    buffer b={0}; b.n=n;b.guard=guard;
    if(guard) {
        size_t page=(size_t)sysconf(_SC_PAGESIZE);
        b.bytes=((n*4+page-1)/page+2)*page;
        b.base=mmap(NULL,b.bytes,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANONYMOUS,-1,0);
        CHECK(b.base!=MAP_FAILED);
        CHECK(!mprotect(b.base,page,PROT_NONE));
        CHECK(!mprotect((char*)b.base+b.bytes-page,page,PROT_NONE));
        b.p=(float*)((char*)b.base+b.bytes-page)-n;
    } else {
        b.base=memory_alloc(n+64); b.p=b.base+16+(unaligned?1:0);
        memset(b.base,0xa5,(n+64)*4);
    }
    return b;
}
static void release(buffer b) {
    if(b.guard) CHECK(!munmap(b.base,b.bytes));
    else {
        uint32_t x,y;memcpy(&x,b.p-1,4);memcpy(&y,b.p+b.n,4);
        CHECK(x==0xa5a5a5a5u && y==0xa5a5a5a5u);free(b.base);
    }
}
static int equal_add(const float *a,const float *b,size_t n) {
    for(size_t i=0;i<n;++i) if(memcmp(a+i,b+i,4) && !(isnan(a[i])&&isnan(b[i]))) return 0;
    return 1;
}
/* Catches cv1+C instead of cv1+C*H*W, input corruption and lost in-place
 * support. Oracle computes one FP32 addition per logical element. NaN result
 * payload selection is not specified; finite/zero/inf results are bitwise. */
static void add_case(size_t h,size_t w,size_t c,int view,int guard,int unaligned,int special) {
    size_t n=h*w*c,parent_n=n*(view?2:1);
    float *a=memory_alloc(n),*parent=memory_alloc(parent_n),*oracle=memory_alloc(n),*back=memory_alloc(n);
    buffer ab=buf(n,guard,unaligned),pb=buf(parent_n,guard,unaligned),d=buf(n,guard,unaligned);
    memory_finite(a,n,0);memory_finite(parent,parent_n,7);
    if(special) {memory_bits(a,n,999);memory_bits(parent,parent_n,888);}
    const float *b=parent+(view?c:0);size_t pitch=c*(view?2:1);
    for(size_t p=0;p<h*w;++p) for(size_t j=0;j<c;++j) oracle[p*c+j]=a[p*c+j]+b[p*pitch+j];
    memory_pack(pb.p,parent,1,h,w,pitch);
    const float *shortcut=pb.p+(view?n:0);
    {
        for(int inplace=0;inplace<2;++inplace) {
            memory_pack(ab.p,a,1,h,w,c);float *dst=inplace?ab.p:d.p;
            int status=residual_add(dst,n,ab.p,n,shortcut,n,h,w,c);
            CHECK(status==0);memory_unpack(back,dst,1,h,w,c);CHECK(equal_add(back,oracle,n));
            if(!inplace) {memory_unpack(back,ab.p,1,h,w,c);CHECK(!memcmp(back,a,n*4));}
        }
    }
    memory_pack(ab.p,a,1,h,w,c);
    CHECK(!residual_add(d.p,n,ab.p,n,shortcut,n,h,w,c));
    float *parent_back=memory_alloc(parent_n);memory_unpack(parent_back,pb.p,1,h,w,pitch);
    CHECK(!memcmp(parent_back,parent,parent_n*4));free(parent_back);
    release(ab);release(pb);release(d);free(a);free(parent);free(oracle);free(back);++cases;
}
static void validation(void) {
    float a[256]={0},b[256]={0},d[1024];memset(d,0xa5,sizeof(d));
    unsigned char snapshot[sizeof(d)];memcpy(snapshot,d,sizeof(d));
    CHECK(residual_add(d,1024,a,256,b,256,1,1,17)==MEMORY_BAD_ARGUMENT);
    CHECK(residual_add(d,1024,a,15,b,256,1,1,16)==MEMORY_CAPACITY);
    CHECK(residual_add(d,15,a,256,b,256,1,1,16)==MEMORY_CAPACITY);
    CHECK(residual_add(a+1,255,a,256,b,256,1,1,16)==MEMORY_OVERLAP);
    CHECK(residual_add(b,256,a,256,b,256,1,1,16)==MEMORY_OVERLAP);
    CHECK(residual_add(d,1024,a,256,b,256,SIZE_MAX,2,16)==MEMORY_OVERFLOW);
    CHECK(residual_add(d,1024,NULL,256,b,256,1,1,16)==MEMORY_BAD_ARGUMENT);
    CHECK(residual_add(d,1024,a,256,b,256,0,1,16)==MEMORY_BAD_ARGUMENT);
    CHECK(!memcmp(d,snapshot,sizeof(d)));++cases;
}
int main(void) {
    CHECK(!fesetround(FE_TONEAREST));
    const size_t images[] = {640, 1024, 2048};
    for (size_t j = 0; j < sizeof(images) / sizeof(images[0]); ++j)
        for (size_t level = 2; level <= 5; ++level)
            for (int view = 0; view < 2; ++view)
                add_case(images[j] >> level, images[j] >> level,
                         (size_t)16 << (level - 2), view, 0, 0, 0);
    for (size_t h = 1; h <= 3; ++h)
        for (size_t w = 1; w <= 7; w += 2) {
            add_case(h, w, 16, 1, 1, 0, 0);
            add_case(h, w, 48, 0, 0, 1, 1);
        }
    validation();
    printf("PASS: %zu residual-add cases, bitwise oracles, guards, validation\n", cases);
    return 0;
}
