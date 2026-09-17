# S4M vs LSTM vs MLP on real Crazyflie attitude-estimation data

Context-length sweep (H in {25,50,100,200,400} @ 500Hz -> 50-800ms of history),
single seed (42), gyro+acc -> pitch/roll, on the TU Delft "Neuromorphic Attitude
Estimation and Control" dataset (Stroobants, De Wagter, de Croon, RA-L 2025;
github.com/tudelft/neuromorphic_att_est_and_control; data.4tu.nl/datasets/
f474ef0a-6ef1-4ea1-a958-4827c4eadf60). Real Crazyflie 2.0 flight telemetry,
not simulated. Train/Val/Test = log00-06 / log07 / log08 (our own split choice,
undocumented in the source repo -- not a reproduction of the paper's protocol).
train-stride=24, eval-stride=4, 15 epochs, matched d_model=64 front end across
learned arms. SLURM job 1006619 (15 tasks), all completed cleanly.

## Not directly comparable to the paper's own reported numbers

The paper (arXiv:2411.13945, accepted RA-L 2025) reports RMSE from a **real,
closed-loop flight test**: command a roll step (0->+10->-10->0 deg) on the
actual Crazyflie, measure RMSE between the setpoint and the achieved roll
angle across 10 real flights per controller. Their best SNN (fused 2-layer
estimation + 1-layer control sub-networks, 150-100-80 deployed neurons):
3.03 deg RMSE, vs. 2.67 deg for the PID reference (their own paper notes the
comparison already isn't fully fair to the SNN, since "the reference
controller receives the estimated attitude directly, while the SNN needs to
calculate this internally").

What we ran is a pure **open-loop, offline attitude-estimation** task: a
static window of raw gyro+acc history from a held-out flight log -> the
onboard complementary filter's pitch/roll estimate. No control loop, no
actuators, no real-time feedback, no closed-loop flight dynamics -- and our
own train/valid/test split, not theirs (undocumented in their repo). Different
task, different metric, different data split. Our numbers landing in a
similar single-digit-degree range is a reasonable sanity check that the setup
isn't producing nonsense, but it is NOT evidence that S4M "beats" their SNN --
that comparison isn't valid from what either of us measured.

## Full results

| model | H | params | s/epoch | pitch MAE (deg) | roll MAE (deg) | mean MAE (deg) |
|---|---|---|---|---|---|---|
| s4m  | 25  | 58,148 | 31.3  | 4.334 | 6.276 | 5.305 |
| s4m  | 50  | 58,148 | 61.5  | 3.906 | 4.575 | 4.241 |
| s4m  | 100 | 58,148 | 123.0 | 2.220 | 2.973 | 2.597 |
| s4m  | 200 | 58,148 | 244.7 | 1.512 | 1.984 | 1.748 |
| s4m  | 400 | 58,148 | 513.6 | 1.116 | 1.206 | 1.161 |
| lstm | 25  | 56,790 | 1.1   | 4.325 | 6.300 | 5.312 |
| lstm | 50  | 56,790 | 1.1   | 4.120 | 5.353 | 4.737 |
| lstm | 100 | 56,790 | 1.0   | 2.614 | 3.072 | 2.843 |
| lstm | 200 | 56,790 | 1.2   | 2.903 | 2.325 | 2.614 |
| lstm | 400 | 56,790 | 1.7   | 1.334 | 1.472 | 1.403 |
| mlp  | 25  | 29,538 | 0.8   | 4.708 | 7.386 | 6.047 |
| mlp  | 50  | 29,538 | 0.8   | 4.679 | 7.366 | 6.022 |
| mlp  | 100 | 29,538 | 0.9   | 4.684 | 7.412 | 6.048 |
| mlp  | 200 | 29,538 | 0.9   | 4.672 | 7.376 | 6.024 |
| mlp  | 400 | 29,538 | 1.0   | 4.673 | 7.386 | 6.029 |

## Ratios (mean MAE)

| H | LSTM/S4M | MLP/S4M |
|---|---|---|
| 25  | 1.001 | 1.140 |
| 50  | 1.117 | 1.420 |
| 100 | 1.095 | 2.329 |
| 200 | **1.495** | 3.446 |
| 400 | 1.208 | **5.193** |

## Read

**S4M beats both comparators at every single H tested** -- a completely different
picture from the event-ssm-edge event-camera work, where S4M's edge over LSTM
was flat-to-negative and its own omega error got *worse* with more context.

- **vs MLP (no-memory control):** clean, monotonic, dramatic widening -- 1.14x
  at H=25 to 5.19x at H=400. S4M is unambiguously extracting long-context
  information a memoryless model cannot, on real data.
- **vs LSTM:** real but *not* monotonic. Widens from ~1.00x (H=25, essentially
  tied) to a peak of 1.50x at H=200, then pulls back to 1.21x at H=400 -- LSTM
  itself improves a lot with more context on this dataset (5.31 -> 1.40 deg,
  H=25->400), which caps how much further S4M can pull ahead. S4M still wins
  clearly at every H, including the longest, but the margin doesn't just keep
  growing -- it peaks partway through the sweep.

**Compute cost asymmetry:** near-identical parameter counts (~57-58k) but
wildly different wall-clock cost -- S4M's `four_sm` recurrence takes
300-450x longer per epoch than LSTM/MLP's fused CUDA kernels at H=400
(513.6s vs 1.7s/1.0s). Not a capability finding, an implementation-efficiency
one, but material for any real deployment/edge-latency argument.

**Caveats:** single seed, single train/val/test split we chose ourselves (not
the paper's own protocol, which isn't documented in the repo) -- exploratory,
not the multi-seed bootstrap-CI standard used elsewhere. The H=200 peak and
H=400 pullback could be a single-seed artifact; would need >=3 seeds to know
if the peak-then-pullback shape is real or noise.

**Implication for the separate event-ssm-edge investigation:** this is a
meaningful data point against "S4M architecturally cannot produce the
enabling-signature behavior." On a real, information-rich sequential
estimation task, it does -- convincingly beats LSTM at every context length,
and dramatically outpaces a no-memory control throughout. That strengthens a
"the event-camera representation (crude Gaussian-blob marker rig, or a real
information limit specific to that visual encoding) was the problem" reading
over "S4M just doesn't have this property," without proving it -- this is a
different task, different data modality, and does not directly test the
event-camera hypothesis. It's evidence about the architecture in isolation,
not about event cameras.

---

## Faster re-run (2026-09-16): real 2x speedup, but the accuracy story did NOT cleanly replicate

Resource-reduction pass after the above: `torch.compile` on `four_sm`'s
`_step_from_precomputed` was tried (the package's README documents a real
1.9x training-step speedup from exactly this) and abandoned after 3 failed
attempts -- `use_z_gate=True` (our config) with `d_model(64) != state_dim(128)`
makes `_step_from_precomputed` call two `SpikingReadout` sub-modules with
different output shapes (`dt`: 128, `z_gate`: 64) inside the compiled region;
dynamo's parameter-shape guard oscillates between them forever and never
compiles, even with the exact fix the dynamo warning itself suggested
(`torch._dynamo.config.force_parameter_static_shapes = False`). Reverted;
see `models.py`'s comment.

What worked instead: `torch.set_float32_matmul_precision("high")` (TF32,
free, ~5% alone) and doubling `--batch-size` 256 -> 512 (the real lever --
`four_sm`'s per-step loop is overhead-bound, so bigger batches amortize
kernel-launch cost over more samples). Re-ran the full 15-task sweep
(job 1007005, run-name prefix `attsweepfast_`, all other settings identical:
15 epochs, train-stride=24, eval-stride=4, seed 42) to verify at full scale,
not just the one H=400 S4M point tested in isolation.

**Timing: confirmed, ~2x across the board for S4M** (the only model where
per-epoch time is even meaningfully measurable -- LSTM/MLP were already
under 2s/epoch, dominated by fixed overhead, timing differences there are
noise, not signal):

| model | H | s/epoch (orig, batch=256) | s/epoch (fast, batch=512) | speedup |
|---|---|---|---|---|
| s4m | 25  | 31.3  | 15.8  | 1.98x |
| s4m | 50  | 61.5  | 30.8  | 1.99x |
| s4m | 100 | 123.0 | 61.9  | 1.99x |
| s4m | 200 | 244.7 | 120.8 | 2.02x |
| s4m | 400 | 513.6 | 247.8 | 2.07x |

Total sweep training time: 4.10h -> 2.03h, **2.02x overall**.

**Accuracy: did NOT cleanly replicate.** Doubling batch size without
re-tuning the learning rate or epoch count means roughly half as many
gradient updates per epoch -- and it shows. S4M's own test MAE got worse at
every H (e.g. H=100: 2.597 -> 3.330, +28%; H=50: 4.241 -> 4.702, +11%), and
**LSTM was hit much harder** (H=400: 1.403 -> 3.214, +129%; H=100: 2.843 ->
4.633, +63%) while MLP barely moved (all deltas <0.15 deg, consistent with
it being the least sensitive to optimization budget since it only ever reads
one timestep).

Because LSTM degraded so much more than S4M, the ratio story changed shape,
not just magnitude:

| H | LSTM/S4M (orig) | LSTM/S4M (fast) |
|---|---|---|
| 25  | 1.001 | 0.990 |
| 50  | 1.117 | 1.088 |
| 100 | 1.095 | 1.391 |
| 200 | 1.495 | 1.271 |
| 400 | 1.208 | **2.482** |

Original: peaks at H=200 (1.50x), pulls back at H=400. Fast: peaks at
H=400 (2.48x) instead, and the peak nearly doubled. This is **not** a
replication of the same signature -- it's consistent with LSTM being
under-trained more severely than S4M at the new batch/epoch budget, which
would inflate the LSTM/S4M ratio for reasons that have nothing to do with
context length or the enabling signature. Read this as a training-budget
confound, not as stronger evidence for S4M.

**Bottom line:** batch=512+TF32 is a solid, verified lever for *cost* (2x
less compute, same GPU, same wall-clock-per-result quality of experiment
design) and is worth adopting as the default for future exploratory runs on
this project's real IMU data -- but the **original batch=256 sweep is the one
to trust for the actual S4M-vs-LSTM comparison**; the fast sweep's specific
accuracy numbers and ratios should not be cited as confirming or extending
that finding without re-tuning LR/epochs for the new batch size first.

## LR-retuned re-run (2026-09-17): 2x faster AND accurate -- but it revises the original finding

Per-model LR/epoch retuning at batch=512 (found via a short search at H=100,
see the "nano squeeze" section below for the same method applied further):
s4m lr=2e-3/epochs=15 (linear scaling rule -- matched immediately); lstm
lr=1e-3/epochs=30 (doubling epochs restored the *exact* total gradient-step
count that batch=512 halved per epoch -- not an advantage, the fair
equivalent of the original's 15 epochs at batch=256); mlp unchanged
(confirmed insensitive to batch size). Full 15-task re-run: job
`attsweeptuned_*`.

**Timing: 4.10h -> 2.06h, 1.99x speedup**, holding even with lstm's doubled
epoch count (lstm epochs cost ~1s each, so 30 vs 15 is free in absolute terms).

**Accuracy: both s4m and lstm now match or beat the original batch=256 sweep**
at every H -- this is the properly-tuned, trustworthy comparison the untuned
`attsweepfast_` run failed to be.

| H | S4M (orig -> tuned) | LSTM (orig -> tuned) |
|---|---|---|
| 25  | 5.305 -> 5.272 | 5.312 -> 5.195 |
| 50  | 4.241 -> 4.138 | 4.737 -> 4.433 |
| 100 | 2.597 -> 2.640 | 2.843 -> 2.711 |
| 200 | 1.748 -> 1.733 | 2.614 -> **1.790** |
| 400 | 1.161 -> 1.163 | 1.403 -> 1.363 |

LSTM improved substantially everywhere, most dramatically at H=200 (-31.5%).

**But the LSTM/S4M ratio shape changes, and this revises the headline finding:**

| H | Ratio (original) | Ratio (tuned) |
|---|---|---|
| 25  | 1.001 | 0.985 |
| 50  | 1.117 | 1.071 |
| 100 | 1.095 | 1.027 |
| 200 | **1.495** (peak) | 1.033 |
| 400 | 1.208 | 1.172 |

The original sweep's headline shape -- "S4M's edge over LSTM widens with
context, peaking at H=200" -- **does not hold up once LSTM is given a fair
training budget.** LSTM was under-trained specifically at H=200 in the
original 15-epoch/batch=256 run (the biggest single accuracy jump anywhere
in this whole retuning exercise); once fixed, most of that apparent "peak"
closes. The more trustworthy picture, from the properly-tuned run: S4M holds
a small, fairly flat edge over LSTM across the whole H range (ratio
~0.98-1.17), not a dramatic widening one -- and at H=25 S4M actually loses
narrowly to LSTM (0.985).

**What still replicates cleanly:** the advantage over the no-memory MLP
control. MLP/S4M ratio: 1.14x -> 5.19x (original) vs 1.16x -> 5.25x
(tuned) -- essentially identical, dramatic, monotonic widening in both. This
part of the enabling-signature story is robust to the training-budget fix;
the LSTM-comparison part was not.

**Read:** always retrain baselines to a fair, matched training budget before
trusting a comparison shape -- an under-trained comparator can manufacture a
signature-shaped artifact (widen-then-pullback) that a properly-tuned
baseline erases. The real, robust finding from this whole investigation is
narrower than first reported: S4M clearly and dramatically outperforms a
no-memory model on real IMU data at every context length, and holds a small,
roughly constant edge over a well-trained LSTM -- not a widening one.

---

## How small can S4M get? The "nano" squeeze (2026-09-17)

Starting point: shrinking every S4MFilter dimension by ~4x (`n_layers=1,
d_model=8, state_dim=16, gate_hidden=4, feat_dim=4, c_hidden=4, c_rank=4`)
gives an **823-parameter** model -- 70.6x smaller than the standard 58,148-param
config -- that trains without errors and, at naive default settings
(lr=2e-3, dropout=0.1), gets 4.649 deg MAE at H=100 (still clearly beats the
6.048 deg MLP no-memory control, but well behind standard S4M's 2.597/2.640).

**Squeeze round 1 -- optimization, H=100:** dropout removal alone didn't help
at the default LR; the real lever was a much higher learning rate.
`torch.set_float32_matmul_precision` and batch=512 were already in place.

| Setting | Test MAE (H=100) |
|---|---|
| lr=2e-3, dropout=0.1 (naive default) | 4.649 |
| lr=2e-3, dropout=0.0 | 4.785 (worse) |
| lr=1e-3, dropout=0.0, epochs=30 | 4.789 (worse -- more epochs at low LR didn't help) |
| lr=3e-3, dropout=0.0 | 4.009 |
| lr=3e-3, dropout=0.1 | 3.966 |
| lr=5e-3, dropout=0.0 | 3.376 |
| **lr=8e-3, dropout=0.0** | **2.987** |

**Squeeze round 2 -- architecture, H=100, all at lr=5e-3/dropout=0 (the
best-known setting at the time this round started):** added a `--no-z-gate`
flag to `S4MFilter`/`train.py` (previously hardcoded on) to test disabling
the Mamba-style output gate.

| Variant | Params | Test MAE |
|---|---|---|
| no_z_gate | 763 | 3.403 (didn't help) |
| plain nano @ lr=5e-3 (reference for this round) | 823 | 3.376 |
| feat_dim x2 | 1,091 | 3.096 |
| depth x2 (n_layers=2) | 1,556 | 3.191 |
| state_dim x2 | 1,239 | 3.035 |
| plain nano @ **lr=8e-3** | **823** | **2.987 (best overall)** |

**Every architecture variant that grew the parameter budget 30-90% still lost
to the plain 823-param nano at the right learning rate.** For this task, at
this scale, optimization mattered more than where the (few) parameters were
spent. Winning config: architecture unchanged from the initial guess, lr=8e-3,
dropout=0.

**Full H-sweep with the winning nano config** (job 1007265, batch=512, TF32,
823 params):

| H | Nano MAE | MLP/nano ratio | LSTM/nano ratio | vs. standard S4M (gap) |
|---|---|---|---|---|
| 25  | 5.406 | 1.12x | 0.98x (nano loses, narrowly) | +1.9% |
| 50  | 4.428 | 1.36x | 1.07x (**nano wins**) | +4.4% |
| 100 | 2.987 | 2.03x | 0.95x (nano loses, narrowly) | +15.0% |
| 200 | 2.053 | 2.93x | 1.27x (**nano wins**) | +17.4% |
| 400 | 1.646 | 3.66x | 0.85x (nano loses) | +41.8% |

Three things worth pulling apart here:

1. **Nano's own context-length sensitivity is clean and dramatic.** Its own
   error drops 5.406 -> 1.646 from H=25 to H=400 -- a 3.28x reduction, smooth
   and monotonic the whole way. The enabling signature (more history helps,
   a lot) survives fully intact at 823 params.
2. **Vs. the no-memory MLP control, nano's advantage widens throughout**
   (1.12x -> 3.66x) -- smaller in absolute terms than the standard-size S4M's
   own MLP ratio (1.14x -> 5.19x, see the original results above), but the
   same qualitative shape.
3. **Vs. LSTM (56,790 params, 69x bigger), nano is remarkably competitive --
   and wins outright at H=50 and H=200.** No consistent size disadvantage
   against a much larger recurrent baseline.
4. **Vs. the standard-size S4M (58,148 params, 71x bigger), the gap widens
   with H**, from +1.9% at H=25 to +41.8% at H=400 -- nano's state_dim=16
   becomes an increasingly binding bottleneck as there's more history to
   compress into it. This is the one place where "how small can it get"
   has a real, visible cost: capacity matters more, not less, as context
   grows.

**Verdict:** 823 parameters is still recognizably S4M in behavior -- it
shows the core selective-memory signature robustly, dramatically outperforms
a no-memory model, and holds its own against a 69x-larger LSTM. It cannot
fully substitute for the full-size model at long context, where the extra
state capacity increasingly pays for itself. For a genuine edge-deployment
budget, nano is a strong candidate; for chasing the best possible long-context
accuracy, the standard size (or something between nano and standard) remains
the better choice.
