"""Windowed dataset over the TU Delft neuromorphic-attitude-estimation flight
logs (Stroobants, De Wagter, de Croon, RA-L 2025 -- github.com/tudelft/
neuromorphic_att_est_and_control, data at data.4tu.nl/datasets/
f474ef0a-6ef1-4ea1-a958-4827c4eadf60).

Real Crazyflie 2.0 flight telemetry, 500Hz, manual attitude-control flights.
Same fixed-horizon/varied-past-context filtering-probe convention used
throughout event-ssm-edge (data_filter.py/data_event_filter.py): a window of
H past raw IMU readings -> the attitude state at the end of the window. This
is the repo's own "attitude estimation" task (bp_snn_control_crazyflie_
attitude.yaml): gyro.x/y/z + acc.x/y/z -> stateEstimate.pitch/roll.

Train/Validation/Test split: log00-log06 (7 logs) / log07 / log08. The
dataset itself ships no official split (the repo's own README just says
"organize into Train/Test/Validation folders"), so this is our own
documented choice, not a reproduction of the paper's exact protocol -- any
comparison to their reported numbers is directional, not apples-to-apples.
The 4 "_snn" variant logs (flights with the SNN controller active alongside
PID) are excluded, to keep the comparison to a single flight-dynamics
distribution (manual PID-only attitude control).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import ConcatDataset, Dataset

INPUT_COLUMNS = ["gyro.x", "gyro.y", "gyro.z", "acc.x", "acc.y", "acc.z"]
TARGET_COLUMNS = ["stateEstimate.pitch", "stateEstimate.roll"]

# Matches the repo's own input_scaling for this task (configs/bp_snn_control_
# crazyflie_attitude.yaml): gyro in deg/s scaled by 0.01, acc in G scaled ~1.
INPUT_SCALE = np.array([0.01, 0.01, 0.01, 1.0, 1.0, 0.3], dtype=np.float32)
TARGET_SCALE = np.array([0.05, 0.05], dtype=np.float32)  # degrees -> ~radian-ish range


class AttitudeFilterDataset(Dataset):
    def __init__(self, csv_path: Path, history: int, stride: int = 1):
        df = pd.read_csv(csv_path)
        obs = df[INPUT_COLUMNS].to_numpy(dtype=np.float32) * INPUT_SCALE
        target = df[TARGET_COLUMNS].to_numpy(dtype=np.float32) * TARGET_SCALE
        self.obs = torch.from_numpy(obs)
        self.target = torch.from_numpy(target)
        self.H = int(history)
        self.stride = int(stride)
        n = len(df)
        self.n_windows = max(0, (n - self.H) // self.stride)
        assert self.n_windows > 0, f"{csv_path}: too short ({n} rows) for history {self.H}"

    def __len__(self) -> int:
        return self.n_windows

    def __getitem__(self, i: int):
        start = i * self.stride
        H = self.H
        obs_hist = self.obs[start:start + H]           # (H, 6)
        target = self.target[start + H - 1]             # (2,) -- state at the window's last step
        return obs_hist, target


def build_splits(data_dir: Path, history: int, train_stride: int = 4, eval_stride: int = 1):
    """train_stride subsamples overlapping windows (947k rows of real flight
    data produces far more windows than the event pipeline's ~40k -- a stride
    of 4 keeps epoch cost reasonable without shrinking real coverage, since
    consecutive windows overlap by H-1 anyway and add little new signal at
    stride 1 for a first look)."""
    data_dir = Path(data_dir)

    def _mk(split: str, stride: int):
        paths = sorted((data_dir / split).glob("*.csv"))
        assert paths, f"no CSVs found in {data_dir / split}"
        return ConcatDataset([AttitudeFilterDataset(p, history, stride=stride) for p in paths])

    return {
        "train": _mk("Train", train_stride),
        "valid": _mk("Validation", eval_stride),
        "test": _mk("Test", eval_stride),
    }
