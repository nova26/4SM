#!/usr/bin/env python3
"""Train/eval one architecture on the TU Delft real-flight attitude-
estimation task (gyro+acc -> pitch/roll). Mirrors event-ssm-edge's
train_filter.py/train_event_filter.py structure and reporting conventions.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from dataset import build_splits  # noqa: E402
from models import FILTER_BUILDERS  # noqa: E402

# Free, safe throughput on Ampere+ (this cluster's A100 nodes): TF32 tensor
# cores for float32 matmuls, ~1e-3-relative-precision tradeoff standard
# practice accepts for training. No effect on Turing/older cards (silently
# ignored), no correctness risk unlike the torch.compile path tried and
# reverted in models.py.
torch.set_float32_matmul_precision("high")


def _make_loader(ds, bs, shuffle):
    # drop_last=True: a variable-size last batch is one of the extra shapes
    # that made torch.compile (models.py's S4MFilter) blow its recompile
    # budget and stall instead of speeding things up -- see models.py's
    # compile comment. Keeping every batch the same size removes that axis
    # of variation for free (a few dropped samples out of tens of thousands
    # of windows, not a real data loss).
    return DataLoader(ds, batch_size=bs, shuffle=shuffle, num_workers=0, pin_memory=True, drop_last=True)


@torch.no_grad()
def _eval(model, loader, criterion, device):
    model.eval()
    loss_sum, n_batches = 0.0, 0
    abs_err_sum = torch.zeros(2)
    n_items = 0
    for obs, target in loader:
        obs, target = obs.to(device), target.to(device)
        pred = model(obs)
        loss_sum += criterion(pred, target).item()
        n_batches += 1
        abs_err_sum += (pred - target).abs().sum(dim=0).cpu()
        n_items += obs.shape[0]
    mae = (abs_err_sum / max(n_items, 1))
    # Undo the 0.05 target scaling (dataset.py TARGET_SCALE) to report degrees.
    mae_deg = mae / 0.05
    return loss_sum / max(n_batches, 1), {
        "pitch_mae_deg": mae_deg[0].item(), "roll_mae_deg": mae_deg[1].item(),
        "mean_mae_deg": mae_deg.mean().item(),
    }


def build_model(cfg):
    if cfg.model == "s4m":
        return FILTER_BUILDERS["s4m"](
            n_layers=cfg.n_layers, d_model=cfg.d_model, state_dim=cfg.state_dim,
            gate_hidden=cfg.gate_hidden, feat_dim=cfg.feat_dim, c_hidden=cfg.c_hidden, c_rank=cfg.c_rank,
            conv_kernel=cfg.conv_kernel, dt_min=cfg.dt_min, dt_max=cfg.dt_max, syn_alpha=cfg.syn_alpha,
            gate_temp=cfg.gate_temp, lif_tau=cfg.lif_tau, dropout=cfg.dropout,
            max_seq_len=float(cfg.history), use_z_gate=cfg.use_z_gate,
        )
    if cfg.model == "lstm":
        return FILTER_BUILDERS["lstm"](d_model=cfg.d_model, lstm_hidden=cfg.lstm_hidden,
                                        n_layers=cfg.lstm_layers, dropout=cfg.dropout)
    if cfg.model == "mlp":
        return FILTER_BUILDERS["mlp"](d_model=cfg.d_model, mlp_hidden=cfg.mlp_hidden, dropout=cfg.dropout)
    raise ValueError(cfg.model)


def train(cfg):
    device = torch.device(cfg.device)
    print(f"device: {device}  model: {cfg.model}  history: {cfg.history}")

    splits = build_splits(Path(cfg.data_dir), history=cfg.history,
                           train_stride=cfg.train_stride, eval_stride=cfg.eval_stride)
    train_loader = _make_loader(splits["train"], cfg.batch_size, shuffle=True)
    valid_loader = _make_loader(splits["valid"], cfg.batch_size, shuffle=False)
    test_loader = _make_loader(splits["test"], cfg.batch_size, shuffle=False)
    print(f"train windows: {len(splits['train'])}  valid: {len(splits['valid'])}  test: {len(splits['test'])}")

    model = build_model(cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"model params: {n_params:,}")

    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=0.0)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.epochs, eta_min=cfg.min_lr)
    criterion = nn.MSELoss()

    ckpt_dir = Path(cfg.checkpoint_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = ckpt_dir / "best.pt"
    log_path = Path(cfg.log_dir) / f"{cfg.run_name}.jsonl"
    log_path.parent.mkdir(parents=True, exist_ok=True)

    best_val = float("inf")
    best_epoch = -1
    epoch_times = []

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        t0 = time.time()
        tot, n = 0.0, 0
        for obs, target in train_loader:
            obs, target = obs.to(device), target.to(device)
            optimizer.zero_grad()
            pred = model(obs)
            loss = criterion(pred, target)
            loss.backward()
            if cfg.clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.clip)
            optimizer.step()
            tot += loss.item()
            n += 1
        scheduler.step()
        tr_loss = tot / max(n, 1)

        va_loss, va_metrics = _eval(model, valid_loader, criterion, device)
        elapsed = time.time() - t0
        epoch_times.append(elapsed)
        lr_now = scheduler.get_last_lr()[0]
        msg = (f"epoch {epoch:3d}/{cfg.epochs} | lr={lr_now:.2e} | tr={tr_loss:.5f} va={va_loss:.5f} | "
               f"pitch={va_metrics['pitch_mae_deg']:.3f}deg roll={va_metrics['roll_mae_deg']:.3f}deg | {elapsed:.1f}s")
        if va_loss < best_val:
            best_val = va_loss
            best_epoch = epoch
            torch.save({"epoch": epoch, "model_state_dict": model.state_dict(),
                        "val_loss": va_loss, "val_metrics": va_metrics, "config": vars(cfg)}, ckpt_path)
            msg += "  [BEST]"
        print(msg)
        with log_path.open("a") as f:
            f.write(json.dumps({"epoch": epoch, "lr": lr_now, "train_loss": tr_loss, "val_loss": va_loss,
                                 "val_metrics": va_metrics, "elapsed_sec": elapsed}) + "\n")

    print(f"\nbest val_loss={best_val:.5f} @ epoch {best_epoch}")

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    te_loss, te_metrics = _eval(model, test_loader, criterion, device)
    print(f"\nTEST loss={te_loss:.5f}  pitch={te_metrics['pitch_mae_deg']:.3f}deg "
          f"roll={te_metrics['roll_mae_deg']:.3f}deg mean={te_metrics['mean_mae_deg']:.3f}deg")

    summary = {
        "run_name": cfg.run_name, "model": cfg.model, "history": cfg.history,
        "n_params": n_params, "best_val_loss": best_val, "best_epoch": best_epoch,
        "val_metrics": ckpt["val_metrics"],
        "test_loss": te_loss, "test_metrics": te_metrics,
        "mean_epoch_sec": sum(epoch_times) / max(len(epoch_times), 1),
        "config": vars(cfg),
    }
    with (Path(cfg.log_dir) / f"{cfg.run_name}_summary.json").open("w") as f:
        json.dump(summary, f, indent=2, default=str)
    return summary


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=str, default="s4m", choices=["s4m", "lstm", "mlp"])
    p.add_argument("--history", type=int, default=100, help="past-context window length in 500Hz ticks")

    p.add_argument("--d-model", type=int, default=64)
    p.add_argument("--dropout", type=float, default=0.1)

    p.add_argument("--n-layers", type=int, default=2)
    p.add_argument("--state-dim", type=int, default=128)
    p.add_argument("--feat-dim", type=int, default=16)
    p.add_argument("--gate-hidden", type=int, default=32)
    p.add_argument("--c-hidden", type=int, default=32)
    p.add_argument("--c-rank", type=int, default=32)
    p.add_argument("--conv-kernel", type=int, default=4)
    p.add_argument("--dt-min", type=float, default=1e-3)
    p.add_argument("--dt-max", type=float, default=0.2)
    p.add_argument("--syn-alpha", type=float, default=0.85)
    p.add_argument("--gate-temp", type=float, default=1.0)
    p.add_argument("--lif-tau", type=float, default=2.0)
    p.add_argument("--no-z-gate", dest="use_z_gate", action="store_false",
                    help="disable the Mamba-style output gate (on by default) -- architecture ablation")

    p.add_argument("--lstm-hidden", type=int, default=90)
    p.add_argument("--lstm-layers", type=int, default=1)
    p.add_argument("--mlp-hidden", type=int, default=224)

    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--min-lr", type=float, default=1e-6)
    p.add_argument("--clip", type=float, default=1.0)
    p.add_argument("--train-stride", type=int, default=4)
    p.add_argument("--eval-stride", type=int, default=1)

    p.add_argument("--data-dir", type=str, default=str(ROOT / "data" / "datasets"))
    p.add_argument("--checkpoint-dir", type=str, default=str(ROOT / "checkpoints" / "run"))
    p.add_argument("--log-dir", type=str, default=str(ROOT / "logs"))
    p.add_argument("--run-name", type=str, default="att_filter")

    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


if __name__ == "__main__":
    cfg = parse_args()
    torch.manual_seed(cfg.seed)
    train(cfg)
