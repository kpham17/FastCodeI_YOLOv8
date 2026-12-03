import os

# Set PyTorch thread count before importing torch or initializing operations
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import time
import torch
import torch.nn as nn
from torch.utils.flop_counter import FlopCounterMode 
#import pandas as pd
#from tabulate import tabulate

def setup_single_thread():
    """Forces PyTorch and CPU backends to use a single thread."""
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)


def benchmark_op(op, x, warmup=5, iters=100):
    """
    Measures CPU execution time using high-precision wall-clock timing.
    """
    # Warmup runs to hit warm CPU cache state
    for _ in range(warmup):
        _ = op(x)

    flop_counter = FlopCounterMode(display=False)  # Mute print statements

    with flop_counter:
        start_time = time.perf_counter()
        for _ in range(iters):
            _ = op(x)
        end_time = time.perf_counter()
    # 3. EXTRACT RESULTS
    total_flops = flop_counter.get_total_flops() / iters
    

    # Calculate average time per iteration in milliseconds
    avg_time_ms = ((end_time - start_time) / iters) * 1000
    return avg_time_ms, total_flops


def run_benchmarks():
    setup_single_thread()

    device = torch.device("cpu")
    print(f"Running benchmarks on: CPU")
    print(f"PyTorch Thread Count: {torch.get_num_threads()}")
    print(f"PyTorch Version: {torch.__version__}\n")

    # Define operations to benchmark
    operations = {
        "Conv1x1 (s1, p0)": lambda c_in, c_out: nn.Conv2d(c_in, c_out, kernel_size=1, stride=1, padding=0, bias=False).to(device),
        "Conv3x3 (s1, p1)": lambda c_in, c_out: nn.Conv2d(c_in, c_out, kernel_size=3, stride=1, padding=1, bias=False).to(device),
        "Conv3x3 (s2, p1)": lambda c_in, c_out: nn.Conv2d(c_in, c_out, kernel_size=3, stride=2, padding=1, bias=False).to(device),
        "SiLU": lambda c_in, c_out: nn.SiLU().to(device)
    }

    # Configuration space: Batch, Channels, Height, Width
    test_configs = [
        # Small / Early Layers
        {"N": 1, "C": 64, "H": 320, "W": 320},
        # Mid-level Features
        {"N": 1, "C": 128, "H": 160, "W": 160},
        # High-channel / Bottleneck Layers
        {"N": 1, "C": 512, "H": 40, "W": 40},
    ]

    results = []

    for config in test_configs:
        N, C, H, W = config["N"], config["C"], config["H"], config["W"]
        input_shape_str = f"({N}, {C}, {H}, {W})"
        x = torch.randn(N, C, H, W, device=device)

        for op_name, op_factory in operations.items():
            op = op_factory(C, C)
            op.eval()

            with torch.no_grad():
                time_ms, flops = benchmark_op(op, x)

            print(
                f"Input Shape (N, C, H, W) : {input_shape_str}, Operation : {op_name}, Execution Time (ms) : {time_ms:.4f}, FLOPS: {flops}"
            )

    # Format into pandas dataframe for tabular display
    
if __name__ == "__main__":
    run_benchmarks()