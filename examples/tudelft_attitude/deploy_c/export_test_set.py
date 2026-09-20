#!/usr/bin/env python3
"""Export the REAL held-out test set (log08.csv, H=400, eval-stride=4 --
identical to what every reported pico v3 H=400 number in RESULTS.md used)
as a flat binary file, for a full end-to-end evaluation of the C port
against the actual test metric, not just a short correctness check.

Needs torch + this repo's four_sm/dataset.py on the path, plus log08.csv
from the TU Delft dataset (data.4tu.nl/datasets/
f474ef0a-6ef1-4ea1-a958-4827c4eadf60) placed at DATA_DIR/Test/log08.csv --
neither the dataset nor the ~320MB output binary are committed to this
repo (regenerate locally with this script instead)."""
import sys
import struct
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent.parent / "src"))  # .../4SM/src
sys.path.insert(0, str(HERE.parent))                         # .../examples/tudelft_attitude

from dataset import AttitudeFilterDataset, TARGET_SCALE

DATA_DIR = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "test_data"
H = 400
EVAL_STRIDE = 4
OUT_BIN = HERE / "test_windows.bin"

csv_path = DATA_DIR / "Test" / "log08.csv"
ds = AttitudeFilterDataset(csv_path, history=H, stride=EVAL_STRIDE)
print(f"test windows: {len(ds)} (H={H}, eval_stride={EVAL_STRIDE}, {csv_path.name})")

# Binary layout per window: H*6 float32 (scaled obs_hist, row-major [H][6])
# + 2 float32 (UNSCALED target in degrees, i.e. target_scaled / 0.05 --
# matches train.py's _eval mae_deg = mae/0.05 exactly, done once here
# instead of in the C harness).
with open(OUT_BIN, "wb") as f:
    f.write(struct.pack("<iii", len(ds), H, 6))  # header: n_windows, H, obs_dim
    for i in range(len(ds)):
        obs_hist, target = ds[i]
        obs_flat = obs_hist.numpy().astype("<f4").tobytes()
        target_deg = (target.numpy() / TARGET_SCALE).astype("<f4").tobytes()
        f.write(obs_flat)
        f.write(target_deg)

size_mb = OUT_BIN.stat().st_size / 1e6
print(f"wrote {OUT_BIN} ({size_mb:.1f} MB)")
