#!/usr/bin/env python3
"""Export a trained pico v3 S4MFilter checkpoint to a C header (weights) plus
a reference input/output sequence (for bit-exact validation of the C port).
Run from this directory: `python3 export.py`. Needs torch + this repo's
four_sm on the path (not needed at all by the generated C code itself --
this script is the only place PyTorch is involved)."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent.parent / "src"))       # .../4SM/src
sys.path.insert(0, str(HERE.parent))                              # .../examples/tudelft_attitude
import torch
from models import S4MFilter

CKPT = str(HERE / "picov3_h400_best.pt")
OUT_H = str(HERE / "pico_weights.h")
OUT_REF = str(HERE / "pico_reference.h")

ckpt = torch.load(CKPT, map_location="cpu", weights_only=False)
cfg = ckpt["config"]
sd = ckpt["model_state_dict"]

m = S4MFilter(n_layers=1, d_model=8, state_dim=16, gate_hidden=2, feat_dim=2,
              c_hidden=2, c_rank=2, conv_kernel=4, dt_min=cfg["dt_min"], dt_max=cfg["dt_max"],
              syn_alpha=cfg["syn_alpha"], gate_temp=cfg["gate_temp"], lif_tau=cfg["lif_tau"],
              dropout=0.0, max_seq_len=float(cfg["history"]), use_z_gate=True)
m.load_state_dict(sd)
m.eval()
for p in m.parameters():
    p.requires_grad_(False)


def cfloat(v):
    # Always a valid C float literal -- %.9g on an exact integer (e.g. 0.0,
    # 1.0) produces "0"/"1" with no decimal point or exponent, and "0f" is
    # not valid C syntax (needs "0.0f").
    s = f"{float(v):.9g}"
    if "." not in s and "e" not in s and "E" not in s:
        s += ".0"
    return s + "f"


def carr(name, tensor, dtype="float"):
    flat = tensor.detach().reshape(-1).tolist()
    vals = ", ".join(cfloat(v) for v in flat)
    shape_comment = "x".join(str(s) for s in tensor.shape)
    return f"static const {dtype} {name}[{len(flat)}] = {{ {vals} }}; // shape {shape_comment}\n"


lines = ["#pragma once", "// Auto-generated from picov3sweep_s4m_h400/best.pt -- DO NOT EDIT BY HAND.", ""]
for key, t in sd.items():
    cname = key.replace(".", "_")
    lines.append(carr(cname, t))

lines.append(f"#define LIF_TAU {cfloat(cfg['lif_tau'])}")
lines.append(f"#define LIF_V_THRESHOLD 1.0f")
lines.append(f"#define LIF_V_RESET 0.0f")
lines.append(f"#define SYN_ALPHA {cfloat(cfg['syn_alpha'])}")
lines.append(f"#define GATE_TEMP {cfloat(cfg['gate_temp'])}")
lines.append(f"#define DT_MIN {cfloat(cfg['dt_min'])}")
lines.append(f"#define DT_MAX {cfloat(cfg['dt_max'])}")
lines.append(f"#define CONV_KERNEL 4")
lines.append(f"#define D_MODEL 8")
lines.append(f"#define STATE_DIM 16")
lines.append(f"#define FEAT_DIM 2")
lines.append(f"#define GATE_HIDDEN 2")
lines.append(f"#define C_HIDDEN 2")
lines.append(f"#define C_RANK 2")
lines.append(f"#define OBS_DIM 6")
lines.append(f"#define OUT_DIM 2")

with open(OUT_H, "w") as f:
    f.write("\n".join(lines) + "\n")
print(f"wrote {OUT_H}")

# ---- Reference sequence for bit-exact validation ----
torch.manual_seed(12345)
T = 300
B = 1
seq = torch.randn(T, B, 6)

m.reset_state(B, torch.device("cpu"))
with torch.no_grad():
    outs = [m.step(seq[:, 0][t:t+1] if False else seq[t]).clone() for t in range(T)]
    # seq[t] is already (B,6)

ref_lines = ["#pragma once", "// Reference input sequence + expected outputs from the real PyTorch model.", "// C port must match every tick to within float32 precision.", ""]
ref_lines.append(f"#define REF_T {T}")
inp_flat = seq.reshape(-1).tolist()
ref_lines.append(carr("ref_input", seq).rstrip())
out_stack = torch.stack(outs, dim=0)  # (T, B, 2)
ref_lines.append(carr("ref_output", out_stack).rstrip())

with open(OUT_REF, "w") as f:
    f.write("\n".join(ref_lines) + "\n")
print(f"wrote {OUT_REF}")
print(f"Reference sequence: T={T}, first output: {outs[0].tolist()}, last output: {outs[-1].tolist()}")
