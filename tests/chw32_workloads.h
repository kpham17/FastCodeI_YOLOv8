#ifndef YOLO_CHW32_WORKLOADS_H
#define YOLO_CHW32_WORKLOADS_H

enum operation { F1, F3, C1, C3, BN, SILU, POOL, SPLIT, CONCAT, UP, UPCAT, ADD };
typedef struct {
    const char *name;
    enum operation op;
    int down;                 /* Input spatial divisor from the image. */
    int ci, co;               /* Convolution channels or first view/skip channels. */
    int stride, views;
} workload;

/* YOLOv8s scale of Ultralytics v8 YAML through layer 21.
 * Repeated identical kernel shapes share a case. */
static const workload model[] = {
    {"stem",F3,1,3,32,2,0},
    {"down_p2",F3,2,32,64,2,0}, {"down_p3",F3,4,64,128,2,0},
    {"down_p4",F3,8,128,256,2,0}, {"down_p5",F3,16,256,512,2,0},
    {"neck_down_p4",F3,8,128,128,2,0}, {"neck_down_p5",F3,16,256,256,2,0},
    {"bottleneck_p2",F3,4,32,32,1,0}, {"bottleneck_p3",F3,8,64,64,1,0},
    {"bottleneck_p4",F3,16,128,128,1,0}, {"bottleneck_p5",F3,32,256,256,1,0},
    {"c2f_in_p2",F1,4,64,64,1,0}, {"c2f_out_p2",F1,4,96,64,1,0},
    {"c2f_in_p3",F1,8,128,128,1,0}, {"c2f_out_p3",F1,8,256,128,1,0},
    {"c2f_in_p4",F1,16,256,256,1,0}, {"c2f_out_p4",F1,16,512,256,1,0},
    {"c2f_in_p5",F1,32,512,512,1,0}, {"c2f_out_p5",F1,32,768,512,1,0},
    {"sppf_in",F1,32,512,256,1,0}, {"sppf_out",F1,32,1024,512,1,0},
    {"top_in_p4",F1,16,768,256,1,0}, {"neck_384_to_256_p4",F1,16,384,256,1,0},
    {"top_in_p3",F1,8,384,128,1,0}, {"top_out_p3",F1,8,192,128,1,0},
    {"sppf_pool",POOL,32,256,256,1,0},
    {"split_p2",SPLIT,4,64,32,1,0}, {"split_p3",SPLIT,8,128,64,1,0},
    {"split_p4",SPLIT,16,256,128,1,0}, {"split_p5",SPLIT,32,512,256,1,0},
    {"c2f_join_p2",CONCAT,4,32,32,1,3}, {"c2f_join_p3",CONCAT,8,64,64,1,4},
    {"c2f_join_p4",CONCAT,16,128,128,1,4}, {"c2f_join_p5",CONCAT,32,256,256,1,3},
    {"neck_join3_p3",CONCAT,8,64,64,1,3}, {"neck_join3_p4",CONCAT,16,128,128,1,3},
    {"sppf_join",CONCAT,32,256,256,1,4},
    {"top_join_p4",CONCAT,16,512,256,1,2}, {"top_join_p3",CONCAT,8,256,128,1,2},
    {"bottom_join_p4",CONCAT,16,128,256,1,2}, {"bottom_join_p5",CONCAT,32,256,512,1,2},
    {"up_p5",UP,32,512,512,1,0}, {"up_p4",UP,16,256,256,1,0},
    {"upjoin_p5",UPCAT,32,512,256,1,2}, {"upjoin_p4",UPCAT,16,256,128,1,2},
    {"add_p2",ADD,4,32,32,1,0}, {"add_p3",ADD,8,64,64,1,0},
    {"add_p4",ADD,16,128,128,1,0}, {"add_p5",ADD,32,256,256,1,0},
    /* Standalone diagnostic paths and a cache-resident calibration control. */
    {"conv_only_1x1",C1,32,512,256,1,0},
    {"conv_only_3x3_s1",C3,32,256,256,1,0},
    {"conv_only_3x3_s2",C3,1,3,32,2,0},
    {"standalone_bn",BN,4,64,64,1,0}, {"standalone_silu",SILU,4,64,64,1,0},
};

static const char *const op_names[] = {
    "fused1x1","fused3x3","conv1x1","conv3x3","bn","silu","maxpool","split",
    "concat","upsample","upconcat","add"
};
#endif
