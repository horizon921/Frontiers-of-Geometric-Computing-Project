import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

DATA_ROOT = os.path.join(
    ROOT, "data", "raw", "shapenetcore_partanno_segmentation_benchmark_v0_normal"
)
