#!/usr/bin/env python3
"""Standard eager CPU FP32 YOLOv8s inference from the original checkpoint."""
from yolov8s_end_to_end import main


if __name__ == "__main__":
    main("torch")
