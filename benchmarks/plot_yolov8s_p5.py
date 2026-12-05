"""Create the final report's study figures as vector PDFs and 240-dpi PNGs."""
import argparse
from collections import defaultdict
import csv
import gzip
from pathlib import Path
from statistics import median

import matplotlib
matplotlib.use("Agg")
import matplotlib.image as mimage
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
MODES = ("torch", "chw32", "fusion", "p3", "p4")
LABELS = ("Standard PyTorch", "CHW32, no graph fusion", "Graph fusion", "P3", "P4")
COLORS = ("#26384b", "#8e76ab", "#357fa1", "#ca7852", "#19866d")
SIZES = (640, 1024, 2048)
THREADS = (1, 2, 4, 8)
STAGES = ("preprocess_ms", "ingress_conversion_ms", "backbone_neck_ms",
          "feature_bridge_ms", "head_decode_ms", "nms_scale_ms")
STAGE_LABELS = ("Preprocess", "Ingress conversion", "Backbone + neck",
                "CHW32 feature bridge", "Detection head + decode", "NMS + rescale")
STAGE_COLORS = ("#a9b7c2", "#e9b879", "#357fa1", "#a985b8", "#19866d", "#ca7852")
MIB = 2**20

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.labelcolor": "#26384b",
                     "text.color": "#26384b", "xtick.color": "#26384b",
                     "ytick.color": "#26384b", "pdf.fonttype": 42, "savefig.facecolor": "white"})


def read(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path,"rt",newline="") as stream:
        return list(csv.DictReader(stream))


def save(fig, out, name):
    fig.savefig(out/f"{name}.pdf", metadata={"Creator":"YOLOv8s P5", "CreationDate":None})
    fig.savefig(out/f"{name}.png", dpi=240)
    plt.close(fig)


def small_axes(ax, side):
    ax.set_title(f"{side} × {side}")
    ax.set_xticks(THREADS, labels=[str(t) for t in THREADS])
    ax.set_xlabel("Physical cores")
    ax.grid(axis="y", color="#dfe6ec", linewidth=0.7)
    ax.set_axisbelow(True)


def latency_lines(data, out):
    fig, axes = plt.subplots(2,3,figsize=(11,6.6),layout="constrained")
    for row, scope, label in ((0,"prepared_ms","Prepared latency (ms)"),
                              (1,"rgb_to_features_ms","RGB-to-features latency (ms)")):
        for col, side in enumerate(SIZES):
            ax = axes[row,col]
            small_axes(ax,side)
            for mode, name, color in zip(MODES,LABELS,COLORS):
                values=[float(data[side,t,mode,scope]["median_ms"]) for t in THREADS]
                ax.plot(THREADS, values, ".-", color=color, label=name)
            ax.set_yscale("log")
            ax.yaxis.set_major_locator(mticker.LogLocator(base=10, subs=(1, 2, 5)))
            ax.yaxis.set_major_formatter(mticker.ScalarFormatter())
            ax.yaxis.set_minor_formatter(mticker.NullFormatter())
            if col==0:
                ax.set_ylabel(label)
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc="outside lower center",ncol=5,frameon=False)
    fig.suptitle("Backbone and neck latency on ece020",fontsize=13,weight="bold")
    save(fig,out,"01_backbone_latency")

    fig, axes = plt.subplots(1,3,figsize=(11,3.6),layout="constrained")
    for ax,side in zip(axes,SIZES):
        small_axes(ax,side)
        for mode,name,color in zip(MODES,LABELS,COLORS):
            values=[float(data[side,t,mode,"e2e_ms"]["median_ms"]) for t in THREADS]
            ax.plot(THREADS,values,".-",color=color,label=name)
        ax.set_yscale("log")
        ax.yaxis.set_major_locator(mticker.LogLocator(base=10, subs=(1, 2, 5)))
        ax.yaxis.set_major_formatter(mticker.ScalarFormatter())
        ax.yaxis.set_minor_formatter(mticker.NullFormatter())
    axes[0].set_ylabel("Image-to-detections latency (ms)")
    fig.legend(*axes[0].get_legend_handles_labels(),loc="outside lower center",ncol=5,frameon=False)
    fig.suptitle("Full object detection latency on ece020",fontsize=13,weight="bold")
    save(fig,out,"02_detection_latency")


def scaling(data,out):
    fig, axes = plt.subplots(1,3,figsize=(10.8,3.7),layout="constrained",sharey=True)
    for ax,side in zip(axes,SIZES):
        small_axes(ax,side)
        ax.plot(THREADS,THREADS,":",color="#77848e",label="Linear scaling")
        for mode,color,name in (("torch",COLORS[0],"Standard PyTorch"),("p4",COLORS[4],"P4")):
            for scope,style,label in (("prepared_ms","o-","prepared"),("e2e_ms","s--","end-to-end")):
                ax.plot(THREADS,[float(data[side,t,mode,scope]["scaling"]) for t in THREADS],
                        style,markersize=4,color=color,label=f"{name} {label}")
    axes[0].set_ylabel("Speedup over own one-core latency")
    fig.legend(*axes[0].get_legend_handles_labels(),loc="outside lower center",ncol=3,frameon=False)
    fig.suptitle("Multithreading scaling",fontsize=13,weight="bold")
    save(fig,out,"03_scaling")


def utilization(data,operators,out):
    fig,(left,right)=plt.subplots(1,2,figsize=(11,4.0),layout="constrained")
    case={(r["size"],r["threads"],r["path"]):r for r in operators}
    historical=read(ROOT/"docs/chw32_results.csv")
    old={(r["image"],r["case"]):r for r in historical}
    label=["Stem (FMA)", "Dense 3×3 (FMA)", "Neck 1×1 (FMA)",
           "Max-pool (comparison issue)", "Residual add (DRAM add)", "Upconcat (DRAM copy)"]
    values=[float(case["2048","8",p]["control_fma_pct"]) for p in ("0","3","15.cv1")]
    values += [float(old["2048","sppf_pool"]["pool_16cmp_cycle_pct_1t"]),
               float(old["2048","add_p2"]["measured_reference_pct_8t"]),
               float(old["2048","upjoin_p4"]["measured_reference_pct_8t"])]
    y=np.arange(len(label))
    left.barh(y,values,color=[COLORS[4]]*3+[COLORS[2]]*3)
    left.set_yticks(y,labels=label)
    left.invert_yaxis()
    left.set_xlabel("Percent of indicated reference")
    left.axvline(100,color="#77848e",linestyle=":",linewidth=1)
    left.set_title("Representative 2048 kernels")
    left.text(0,-0.25,"Max-pool uses one core. Historical memory controls and fixtures in blue.",
              transform=left.transAxes,fontsize=8)
    for side,color in zip(SIZES,(COLORS[0],COLORS[2],COLORS[4])):
        values=[float(data[side,t,"p4","prepared_ms"]["fma_ref_pct"]) for t in THREADS]
        right.plot(THREADS,values,"o-",color=color,label=f"{side} × {side}")
    right.set_xticks(THREADS)
    right.set_xlabel("Physical cores")
    right.set_ylabel("Percent of measured FMA rate")
    right.set_title("P4 backbone + neck")
    right.axhline(100,color="#77848e",linestyle=":",linewidth=1)
    right.legend(frameon=False)
    fig.suptitle("Machine utilization by workload",fontsize=13,weight="bold")
    save(fig,out,"04_peak_utilization")


def fusions(rows,out):
    pairs=("conv1_bn_silu","conv3_bn_silu","upconcat","rgb_stem")
    labels=("1×1 Conv + BN + SiLU","3×3 Conv + BN + SiLU","Upsample + concat","RGB pack + stem")
    values={(int(r["size"]),r["pair"]):float(r["paired_speedup"]) for r in rows if r["threads"]=="8"}
    fig,ax=plt.subplots(figsize=(8.3,4.5),layout="constrained")
    for i,(side,color) in enumerate(zip(SIZES,(COLORS[0],COLORS[2],COLORS[4]))):
        ax.barh(np.arange(len(pairs))+0.23*(i-1),[values[side,p] for p in pairs],
                height=0.20,color=color,label=f"{side} × {side}")
    ax.set_yticks(np.arange(len(pairs)),labels=labels)
    ax.invert_yaxis()
    ax.set_xlabel("Median paired speedup (standalone sequence / fused)")
    ax.axvline(1,color="#77848e",linestyle=":",linewidth=1)
    fig.legend(*ax.get_legend_handles_labels(),loc="outside lower center",ncol=3,frameon=False)
    ax.set_title("Matched fusion and direct-ingress trials on eight cores",weight="bold")
    save(fig,out,"05_fusion_vs_standalone")


def progression(data,out):
    fig,axes=plt.subplots(1,3,figsize=(10.8,4.2),layout="constrained",sharey=True)
    for ax,side in zip(axes,SIZES):
        labels=("PyTorch","CHW32","Fusion","P3","P4")
        for scope,style,name in (("prepared_ms","o-","Prepared backbone + neck"),
                                 ("rgb_to_features_ms","d--","RGB to features"),
                                 ("e2e_ms","s-","Image to detections")):
            baseline=float(data[side,8,"torch",scope]["median_ms"])
            vals=[float(data[side,8,mode,scope]["median_ms"])/baseline*100 for mode in MODES]
            ax.plot(labels,vals,style,label=name)
        ax.set_title(f"{side} × {side}")
        ax.tick_params(axis="x",labelrotation=25)
        ax.grid(axis="y",color="#dfe6ec",linewidth=0.7)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("Latency relative to PyTorch (%)")
    fig.legend(*axes[0].get_legend_handles_labels(),loc="outside lower center",ncol=3,frameon=False)
    fig.suptitle("Performance progression on eight cores",fontsize=13,weight="bold")
    save(fig,out,"06_optimization_progression")


def breakdown(stage_rows,kernel_rows,out):
    fig,(a,b)=plt.subplots(1,2,figsize=(11,4.3),layout="constrained",
                            gridspec_kw={"width_ratios":(2.0,1.0)})
    pos=np.arange(6)
    idx={(int(r["size"]),r["mode"],r["stage"]):float(r["mean_ms"])
         for r in stage_rows if r["threads"]=="8"}
    bottom=np.zeros(len(pos))
    for stage,label,color in zip(STAGES,STAGE_LABELS,STAGE_COLORS):
        vals=[idx[side,m,stage] for side in SIZES for m in ("torch","p4")]
        a.bar(pos,vals,bottom=bottom,color=color,label=label,width=0.72)
        bottom += vals
    a.set_xticks(pos,labels=[f"{side}\n{'PyTorch' if mode=='torch' else 'P4'}"
                            for side in SIZES for mode in ("torch","p4")])
    a.set_ylabel("Mean stage time (ms)")
    a.set_title("Complete inference on eight cores")
    a.legend(ncol=2,fontsize=8,frameon=False)
    groups=defaultdict(list)
    for r in kernel_rows:
        if r["mode"]=="weighted4" and r["kind"]=="kernel":
            groups[r["op"]].append(float(r["ms"]))
    ids=("0","1","2","3","5")
    names=("Conv + BN + SiLU","Residual add","Concat","Max-pool","Upsample + concat")
    vals=[median(groups[k]) for k in ids]
    y=np.arange(len(names))
    b.barh(y,vals,color=COLORS[4])
    b.set_yticks(y,labels=names)
    b.invert_yaxis()
    b.set_xscale("log")
    b.set_xlabel("Median category time (ms, log scale)")
    b.set_title("Native kernels at 2048, P4 archive")
    for i,v in enumerate(vals):
        b.annotate(f"{v:.1f}",(v,i),xytext=(3,0),textcoords="offset points",va="center",fontsize=8)
    b.set_xlim(0.45,vals[0]*3)
    fig.suptitle("Where inference time is spent",fontsize=13,weight="bold")
    save(fig,out,"07_time_breakdown")


def gap(rows,out):
    sums=defaultdict(lambda:np.zeros(3))
    for r in rows:
        if r["threads"]=="8":
            sums[int(r["size"])] += [float(r[c]) for c in
                                    ("fma_floor_ms","active_excess_ms","inactive_ms")]
    fig,axes=plt.subplots(1,3,figsize=(9.2,3.5),layout="constrained")
    for ax,side in zip(axes,SIZES):
        bottom=0
        for v,color,label in zip(sums[side],(COLORS[4],COLORS[3],COLORS[2]),
                                 ("Useful FMA floor","Excess active cycles","Inactive capacity")):
            ax.bar(0,v,bottom=bottom,width=0.50,color=color,label=label)
            ax.text(0,bottom+v/2,f"{v:.1f} ms",ha="center",va="center",color="white",fontsize=9)
            bottom += v
        ax.set_xlim(-0.65,0.65)
        ax.set_xticks([])
        ax.set_title(f"{side} × {side}")
    axes[0].set_ylabel("Sum of convolution medians (ms)")
    fig.legend(*axes[0].get_legend_handles_labels(),loc="outside lower center",ncol=3,frameon=False)
    fig.suptitle("Eight-core convolution gap at measured AVX-512 frequency",fontsize=12,weight="bold")
    save(fig,out,"08_machine_peak_gap")


def memory(rows,out):
    by={(int(r["size"]),int(r["flags"])):r for r in rows}
    fig,(a,b)=plt.subplots(1,2,figsize=(10.8,4.3),layout="constrained")
    x=np.arange(3)
    for i,(flag,field,label) in enumerate(((0,"disjoint_owner_bytes","Disjoint owners, no fusion"),
                                           (15,"disjoint_owner_bytes","Disjoint owners, graph fusion"),
                                           (0,"arena_bytes","Reused arena, no fusion"),
                                           (15,"arena_bytes","Reused arena, graph fusion"))):
        a.bar(x+(i-1.5)*0.19,[int(by[s,flag][field])/MIB for s in SIZES],
              width=0.17,color=COLORS[i],label=label)
    a.set_xticks(x,labels=[str(s) for s in SIZES])
    a.set_xlabel("Input side (pixels)")
    a.set_ylabel("Activation reservation (MiB)")
    a.set_title("Without and with lifetime reuse")
    a.legend(fontsize=8,frameon=False)
    saved=np.zeros(3)
    settings=((1,"C2f direct writes"),(2,"SPPF grouping"),(4,"Fused top-down join"),
              (8,"Bottom-up direct writes"),(None,"RGB packing"))
    for (flag,label),color in zip(settings,COLORS):
        vals=([int(by[s,flag]["avoided_copy_bytes"])/MIB for s in SIZES] if flag is not None
              else [s*s*35*4/MIB for s in SIZES])
        b.bar(x,vals,bottom=saved,color=color,label=label)
        saved += vals
    b.set_xticks(x,labels=[str(s) for s in SIZES])
    b.set_xlabel("Input side (pixels)")
    b.set_ylabel("Logical bytes avoided per image (MiB)")
    b.set_title("Eliminated copy and packing passes")
    b.legend(fontsize=8,frameon=False)
    fig.suptitle("Activation storage and data movement",fontsize=13,weight="bold")
    save(fig,out,"09_activation_memory")


def detections(images,out):
    fig,axes=plt.subplots(2,2,figsize=(8.7,7.7),layout="constrained")
    for i,label in enumerate(("bus","zidane")):
        for j,(mode,name) in enumerate((("torch","Standard PyTorch"),("native","P4 + original head"))):
            ax=axes[i,j]
            ax.imshow(mimage.imread(images / label / mode / "detections.png"))
            ax.set_title(f"{label.capitalize()} | {name}")
            ax.axis("off")
    fig.suptitle("Representative detections at 640 × 640",fontsize=13,weight="bold")
    save(fig,out,"10_detection_examples")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--images", type=Path, required=True)
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    entries=read(args.data/"latency.csv")
    data={(int(r["size"]),int(r["threads"]),r["mode"],r["scope"]):r for r in entries}
    workers=read(args.data/"operators.csv")
    kernel_rows=read(ROOT/"docs/yolov8s_p4/large-profile-samples.csv.gz")
    latency_lines(data,args.out)
    scaling(data,args.out)
    utilization(data,workers,args.out)
    fusions(read(args.data/"fusions.csv"),args.out)
    progression(data,args.out)
    breakdown(read(args.data/"stages.csv"),kernel_rows,args.out)
    gap(workers,args.out)
    memory(read(args.data/"arenas.csv"),args.out)
    detections(args.images,args.out)


if __name__ == "__main__":
    main()
