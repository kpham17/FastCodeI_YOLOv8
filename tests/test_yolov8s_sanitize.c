#define _POSIX_C_SOURCE 200809L
#include "chw32.h"
#include "yolov8s.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

static int visit(int layer, const float *data, int h, int c, void *state) {
    int *seen=state;
    if (layer!=(*seen)++ || (uintptr_t)data%64 || h<1 || c%32) return 1;
    for (size_t i=0;i<(size_t)h*h*c;++i) if (!isfinite(data[i])) return 1;
    return 0;
}

int main(int argc,char **argv) {
    if (argc!=5 && argc!=6) return 2;
    int h=atoi(argv[2]), threads=atoi(argv[3]);
    unsigned flags=(unsigned)atoi(argv[4]);
    size_t pixels=(size_t)h*h;
    float *packed=NULL, *rgb=malloc(pixels*3*sizeof(float));
    y8_weights *w=y8_load(argv[1]);
    y8_context *ctx=y8_create(w,h,flags);
    int seen=0, ok=0;
    if (!w || !ctx || !rgb || posix_memalign((void **)&packed,64,pixels*32*sizeof(float)))
        goto done;
    for (size_t i=0;i<pixels*3;++i) rgb[i]=(i%257)/256.0f;
    chw32_pack_rgb(rgb,h,h,packed);
    const int status=argc==6 ? y8_run_rgb(ctx,rgb,threads,visit,&seen,NULL)
                             : y8_run(ctx,packed,threads,visit,&seen,NULL);
    if (status || seen!=Y8_LAYERS) goto done;
    for (int i=15;i<Y8_LAYERS;i+=3) if (!y8_feature(ctx,i)) goto done;
    ok=1;
done:
    y8_destroy(ctx);
    y8_unload(w);
    free(packed);
    free(rgb);
    if (ok) puts("YOLOv8s sanitized graph PASS");
    return !ok;
}
