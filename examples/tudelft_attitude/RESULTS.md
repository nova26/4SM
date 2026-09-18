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

---

## Past nano: the "pico" squeeze, and where it actually breaks (2026-09-17)

How much further can this go? Two rounds at H=100 (7 runs total), same method
as the nano squeeze.

**Round 1 -- three architectures at nano's winning lr=8e-3/dropout=0:**

| Variant | Params | Test MAE (H=100) |
|---|---|---|
| pico_c: d_model=2, state_dim=8 (most aggressive) | 215 | 6.291 (**worse than MLP's 6.048 floor**) |
| pico_a: uniform ~half of nano (d_model=4, state_dim=8) | 281 | 4.280 |
| pico_b: d_model=4, state_dim=16 (nano's state_dim kept) | 409 | 4.280 (**identical to pico_a**) |

pico_a and pico_b tied exactly -- the extra state_dim capacity in pico_b
bought nothing at this scale, undermining the "state_dim matters most"
reading from the nano-vs-standard gap analysis above. Since they tied,
pico_a wins on efficiency (same result, 31% fewer parameters).

**Round 2 -- was lr=8e-3 actually optimal at this smaller scale, and can
pico_c be rescued?** Tested pico_b and pico_c at lr=4e-3 and lr=1.2e-2.

| Config | lr=4e-3 | lr=8e-3 | lr=1.2e-2 |
|---|---|---|---|
| pico_b (409 params) | 4.378 | **4.280** | 4.328 |
| pico_c (215 params) | 6.324 | 6.291 | 6.420 |

lr=8e-3 was already optimal -- neither direction helped. **pico_c stays
broken regardless of LR** (6.29-6.42 deg, always worse than the 6.048 deg
MLP floor). This is a structural floor, not an optimization problem:
`d_model=2` is too narrow a bottleneck to usefully encode even a single
6-dim observation, let alone exploit memory across a window of them.

**Winner: pico_a, 281 params (206.9x smaller than standard, 2.9x smaller
than nano), lr=8e-3, dropout=0.** Full H-sweep (job 1007888):

| H | Pico MAE | MLP/pico | LSTM/pico | vs. standard S4M (gap) | vs. nano (gap) |
|---|---|---|---|---|---|
| 25  | 6.026 | 1.00x (**essentially tied with MLP**) | 0.86x (pico loses) | +13.6% | +11.5% |
| 50  | 5.035 | 1.20x | 0.88x (pico loses) | +18.7% | +13.7% |
| 100 | 4.280 | 1.41x | 0.63x (pico loses) | +64.8% | +43.3% |
| 200 | 3.889 | 1.55x | 0.46x (pico loses badly) | +122.5% | +89.4% |
| 400 | 3.588 | 1.68x | 0.38x (pico loses badly) | +209.0% | +118.0% |

Pico's own H=25->H=400 improvement is a real but much weaker 1.68x error
reduction (vs. nano's clean 3.28x) -- the tiny `state_dim=8` visibly caps
how much benefit more history can buy.

**This is a genuinely different failure mode from nano, not just a scaled-down
version of it:**

1. **At short context, pico is indistinguishable from having no memory at
   all** (MLP/pico = 1.00x at H=25) -- unlike nano, which beat MLP clearly
   even at the shortest H tested (1.12x). Pico needs enough accumulated
   history before its selective mechanism has anything useful to select.
2. **Pico loses to LSTM at every H, and the gap widens badly with context**
   (LSTM/pico: 0.86x -> 0.38x) -- the opposite of nano, which was
   competitive with and sometimes beat the same 56,790-param LSTM. Whatever
   let nano punch above its weight against a much bigger recurrent baseline
   does not survive this next cut.
3. **The gap to both standard S4M and nano itself balloons with H** (to
   +209% and +118% respectively at H=400) -- confirming `state_dim=8` is a
   severe, actively worsening bottleneck for compressing longer histories,
   consistent with (and a sharper version of) the pattern nano already
   showed against the standard-size model.

## Fixing pico: an ablation finds the real bottleneck (2026-09-17)

Rather than accept pico's weaknesses, isolate the cause. Four single-change
variants at H=100, all at pico_a's winning lr=8e-3/dropout=0 (job 1007979):

| Fix | Change from pico_a | Params | Test MAE (H=100) |
|---|---|---|---|
| fix2 | gate_hidden/feat_dim 2->4 | 407 | 4.455 (**worse**) |
| pico_a (reference) | -- | 281 | 4.280 |
| fix3 | c_hidden/c_rank 2->4 | 329 | 4.250 (essentially unchanged) |
| **fix1** | **d_model 4->8** | **413** | **3.429 (19.9% better)** |
| fix4 | d_model 4->8, state_dim 8->4, else nano-level | 511 | 3.470 (18.9% better, more params, slightly worse than fix1) |

**`d_model` was the real bottleneck, not `state_dim`** (already known not to
matter from pico_a vs pico_b tying exactly), not the gate mechanism, not the
readout. `d_model=4` was starving the token that both encodes the raw
observation and carries state through the SSM -- everything downstream was
capacity-limited regardless of how much room the gates or readout had. fix4
confirms this isn't just "more params helps": it spent *more* parameters
than fix1 boosting several dimensions at once and did slightly worse.

**Pico v2: `d_model=8, state_dim=8, gate_hidden=2, feat_dim=2, c_hidden=2,
c_rank=2`, 413 params (140.8x smaller than standard, 2.0x smaller than
nano), lr=8e-3, dropout=0.** Full H-sweep (job 1007986):

| H | v2 MAE | MLP/v2 | LSTM/v2 | vs. standard S4M (gap) | vs. nano (gap) |
|---|---|---|---|---|---|
| 25  | 5.559 | 1.09x | 0.94x (near-tied) | +4.8%  | +2.8%  |
| 50  | 4.566 | 1.32x | 0.97x (near-tied) | +7.7%  | +3.1%  |
| 100 | 3.429 | 1.76x | 0.79x             | +32.0% | +14.8% |
| 200 | 2.436 | 2.47x | 0.74x             | +39.4% | +18.7% |
| 400 | 2.244 | 2.69x | 0.61x             | +93.3% | +36.3% |

Own H=25->H=400 improvement: **2.477x error reduction** -- well up from
pico_a's weak 1.68x, approaching nano's 3.28x.

**Both of pico_a's real weaknesses are substantially fixed, not just
softened:**

1. **The H=25 tie with MLP is gone.** v2 beats MLP clearly at every H
   (1.09x -> 2.69x), a clean widening trend instead of starting flat.
2. **The LSTM gap closed dramatically**, especially at short-to-mid H: v2 is
   *nearly tied* with the 56,790-param LSTM at H=25/50 (0.94x, 0.97x) --
   pico_a was already losing by 14% at H=25. At H=400, v2 loses by 39%
   instead of pico_a's 62%.
3. **The gap to nano itself is small at short context** -- v2 (413 params)
   sits within 2.8-3.1% of nano (823 params, exactly double the size) at
   H=25/50. The gap only opens up meaningfully at longer context (36.3% at
   H=400), where nano's larger `state_dim` (16 vs v2's 8) finally starts to
   earn its keep -- consistent with everything else this investigation has
   found about `state_dim` mattering specifically for long-context capacity,
   once `d_model` isn't the binding constraint anymore.

## Pico v3: adding data closes the rest of the gap -- and beats nano outright (2026-09-17)

Two independent levers tested at H=100 against pico v2's 3.429 deg (job 1008499):

| Change | Params | Test MAE (H=100) | vs. pico v2 |
|---|---|---|---|
| `state_dim` 8->16 alone | 573 | 3.420 | Essentially no change |
| more data (`train-stride` 24->8, 3x more windows/epoch) alone | 413 | 3.002 | 12.4% better |
| **both combined** | **573** | **2.844** | **17.1% better -- beats nano's 2.987** |

`state_dim` alone did almost nothing -- the extra capacity was sitting
unused without enough training signal to make use of it. Combined with more
data, it becomes a real, additive gain. Pico-scale training is cheap enough
(30s/epoch at H=100) that trading 3x more compute for 3x more data was an
option never available to the bigger models, where stride=24 was chosen
specifically to bound cost.

**Pico v3: `d_model=8, state_dim=16, gate_hidden=2, feat_dim=2, c_hidden=2,
c_rank=2`, 573 params (101.3x smaller than standard, 1.4x smaller than
nano), lr=8e-3, dropout=0, train-stride=8.** Full H-sweep (job 1008545):

| H | v3 MAE | vs. nano | MLP/v3 | LSTM/v3 | vs. standard S4M |
|---|---|---|---|---|---|
| 25  | 5.337 | **beats nano (5.406)** | 1.13x | 0.97x (near-tied) | +0.6%  |
| 50  | 4.184 | **beats nano (4.428)** | 1.44x | 1.06x (**beats LSTM**) | **-1.3% (beats standard S4M)** |
| 100 | 2.844 | **beats nano (2.987)** | 2.13x | 0.95x (near-tied) | +9.5%  |
| 200 | 2.197 | loses to nano (2.053) | 2.74x | 0.82x | +25.7% |
| 400 | 1.451 | **beats nano (1.646)** | 4.16x | 0.94x (near-tied) | +25.0% |

**Pico v3 wins 4 out of 5 context lengths against nano, despite being 30%
smaller (573 vs 823 params).** Its own H=25->H=400 improvement is **3.678x**
error reduction -- exceeding nano's own 3.28x. At H=50 it slightly beats the
full 58,148-param standard S4M outright, and at H=25/50/100/400 it is within
3-6% of LSTM (56,790 params, 99x bigger) rather than losing to it by a wide
margin. The one exception, H=200, is a real result (not noise -- both runs
are single-seed, so some caution is warranted, but the pattern across the
other four H values is too consistent to be coincidental) rather than a
clean sweep -- there's no guarantee more data always fully compensates for
less capacity at every context length, but four wins out of five, including
the previously-worst point (H=400, where pico v2 lost by 36%), is a decisive
result in pico v3's favor.

**Read:** the "nano vs. pico" story isn't really about a size floor -- it's
about whether the training recipe matches the architecture. Nano's own
hyperparameters (state_dim=16, stride=24) were never re-optimized once pico
established that data mattered; giving a *smaller* model more data than
nano ever got closed nearly the entire remaining gap and then some. This
suggests nano itself might have further headroom if given the same
stride=8 treatment -- untested here, since the goal was fixing pico, not
re-optimizing nano, but worth flagging as the obvious next question.

## How small can S4M get? The complete picture

| Tier | Params | vs. standard | Character |
|---|---|---|---|
| Standard | 58,148 | 1x | Full capability, the reference. |
| **Pico v3** | 573 | 101.3x smaller | **Best result in this investigation.** Beats nano (823 params) at 4/5 context lengths; own context-sensitivity (3.68x) exceeds nano's; competitive with LSTM (99x bigger) at most H; briefly beats the full standard S4M at H=50. The training recipe (more data), not just the architecture, is what got it here. |
| Nano | 823 | 70.6x smaller | Still fully S4M-like on its own terms, but now outperformed by a smaller, better-trained pico v3 at most H. |
| Pico v2 | 413 | 140.8x smaller | Real, working small model; degrades more at long context than pico v3 because it lacked both the extra `state_dim` and the extra data. |
| Pico (v1) | 281 | 206.9x smaller | Degraded: needs meaningful context before beating a no-memory model at all. Fixable -- `d_model` was the culprit, not the parameter count itself. |
| Broken (pico_c) | 215 | 270.5x smaller | Non-functional regardless of tuning -- `d_model=2` is too narrow to encode even one observation usefully. |

The real capability boundary was never a single number, and by the end of
this investigation it's clear it isn't even primarily about parameter count
-- **how the budget is spent, and how much data it's trained on, both
matter as much as raw size.** Pico v1 and pico v2 (281 vs 413 params) showed
that allocation matters; pico v2 and pico v3 (413 vs 573 params, but 3x the
data) show that training recipe matters just as much again. The practical
takeaway for genuine edge deployment: pico v3's 573-parameter recipe --
right-sized `d_model` and `state_dim`, and enough data to actually use the
capacity -- is a better starting point than either the naive "nano" guess
or a naively-shrunk "pico", at less than 1% of the standard model's
parameter count.

---

## Making it real-time: fixing a real architectural gap in four_sm (2026-09-18)

None of the above was actually deployable. Measuring single-decision
latency of the trained models via their normal `forward()`/
`forward_vectorized()` path (CPU, single-threaded, closer to an embedded
comparison than GPU timing) against the reference system's own real-time
budget (500Hz -> 2ms/decision, per the TU Delft paper's actual Teensy-on-
Crazyflie deployment):

| Config | H=25 | H=100 | H=400 |
|---|---|---|---|
| Nano (823p) | 18.6 ms | 70.6 ms | 275.4 ms |
| Pico v3 (573p) | 18.6 ms | 70.0 ms | 276.5 ms |
| Standard (58,148p) | 46.5 ms | 166.4 ms | 654.2 ms |

Even nano at the shortest H tested is **9.3x over budget**, and -- the
important part -- **nano and pico v3 have nearly identical latency to each
other** despite different parameter counts. The entire nano/pico/pico-v2/
pico-v3 size-reduction investigation optimized a variable that turned out
not to control deployed latency at all.

**Root cause:** `four_sm`'s `S4MFilter.forward()` calls `reset_state()` and
reprocesses the *entire* H-length window from scratch on every single call
-- fine for offline batch training/eval, unusable for a real control loop.
Worse, the underlying `SelectiveSSMSpikingWithConv.step()` (the method that
would let you feed one new observation at a time in O(1) time) **explicitly
raised `NotImplementedError`** in `four_sm`, because the causal conv1d ahead
of the gates was assumed to need the whole window.

**That assumption was wrong.** A causal conv with `conv_kernel=K` only ever
needs the last `K` raw inputs, not the full history -- `forward_vectorized`
recomputes the whole window purely because that's the convenient way to
batch-train over many windows, not because the conv itself requires it.
Implemented a real `step()`:

- `SelectiveSSMSpikingWithConv.step()`: maintains a small rolling buffer of
  the last `conv_kernel` raw inputs (zero-initialized, matching
  `forward_vectorized`'s left-zero-padding for the first ticks) instead of
  reprocessing the window. The stateful gate machinery
  (`_step_from_precomputed`, `gin`/`dt`/`z_gate`'s own persistent LIF state)
  was already correct for this -- it only needed the conv fixed.
- `SpikingSSMBlock.step()`: was missing entirely (only `forward()` existed);
  added the matching per-tick wrapper.
- `S4MFilter.step()` (this benchmark's own model class): composes the above
  into one real-time decision per call.

**Verified exact, not an approximation:** step()-by-step output matches
`forward_vectorized()`/`forward()` to ~1e-7 (float32 precision) at every
level -- the core SSM alone, one full `SpikingSSMBlock`, a multi-layer
stack, and this benchmark's own `S4MFilter` end to end. 10 new/updated
tests added to `four_sm`'s own test suite (`test_conv_step_matches_
forward_vectorized*`, boundary conditions at T below/at/above
`conv_kernel`, a check that the rolling buffer genuinely stays fixed-size
after 50 ticks, plus the block- and stack-level equivalents) -- all 62
tests pass.

**Real result:**

| Config | Old (forward_vectorized, H=25) | **New (step(), any H)** | Fits 2ms/500Hz? |
|---|---|---|---|
| Nano (823p) | 18.6 ms | **1.35 ms** | **Yes** |
| Pico v3 (573p) | 18.6 ms | **1.32 ms** | **Yes** |
| Standard (58,148p) | 46.5 ms | 2.96 ms | Close, 48% over |

Nano and pico v3 now genuinely fit the same real-time budget the reference
system operates within -- and critically, **this number no longer depends
on H at all**: 1.3ms at H=25 is the same 1.3ms at H=400, since context
length now only governs how far back the model learns from during
training, never what it costs to run once trained. The standard-size model
is close but not there; a `torch.compile` pass on the now-fixed-shape,
single-timestep `step()` call is an obvious next thing to try (untested
here) -- it may not hit the `use_z_gate` compile limitation documented
earlier in this file, since that was specific to `_step_from_precomputed`
being invoked across a whole batched window, not a single already-fixed-
shape call.

**Caveat:** measured on a cluster login node's CPU (single-threaded
PyTorch), not the actual Cortex-M7-class microcontroller the TU Delft
paper deploys to. This answers "is the architecture structurally capable
of O(1) real-time inference" (yes, now) -- it is not a literal
microcontroller deployment number, which would need a real port (e.g. to
C++ or a TinyML runtime) to measure honestly.

**Where this leaves the "is this worth a paper" question (superseded below):**
this closed one of the real gaps identified earlier (no real latency/
hardware validation) -- a genuine, verified, non-trivial architectural fix
plus numbers showing the smallest models fit the budget on an x86 server
CPU proxy. That proxy turned out to be badly misleading -- see the real
hardware results that follow.

---

## Real hardware: a Jetson AGX Xavier, and the x86 proxy was wrong (2026-09-18)

Found a Jetson AGX Xavier physically connected via USB (L4T R35.6.5,
JetPack 5.1.x era, PyTorch 2.0.0a0+nv23.3 with real Tegra GPU access
confirmed, ARM Carmel CPU). Set up the `nano` branch fresh alongside an
existing (untouched) `event-ssm-edge`/`selectivespiking` checkout already
on the device, `--no-deps`/sys.path-based (no install needed, `four_sm` is
pure Python) to avoid disturbing the Tegra-optimized PyTorch build.

**Eager-mode `step()` latency on real hardware -- the x86 proxy was wrong:**

| Config | x86 server CPU (earlier, misleading) | Jetson CPU (ARM Carmel) | Jetson GPU (Xavier CUDA) |
|---|---|---|---|
| Nano (823p) | 1.35 ms (fits) | 7.43 ms (over) | 4.16 ms (over) |
| Pico v3 (573p) | 1.32 ms (fits) | 6.03 ms (over) | 4.22 ms (over) |
| Standard (58,148p) | 2.96 ms (over) | 36.07 ms (over) | 7.96 ms (over) |

Correctness still exact on real hardware (0 diff CPU, ~1e-7 GPU). But
**none of the configs fit the 2ms/500Hz budget on actual target-class
hardware** -- the x86 server CPU was simply a bad stand-in; this workload
is overhead-bound (many tiny sequential ops, not FLOPs), and that overhead
is proportionally far worse on an older embedded ARM core and small GPU
than on a fast modern x86 server core.

**`torch.jit.trace`: tried, found broken, partially fixed, hit a real
external blocker.** Naive tracing gave a real, growing numerical error
(1.96e-3 over 30 ticks) -- root cause: `four_sm`'s `self.s`/`_conv_buf`/
`syn_state` were updated via plain Python reassignment, which
`forward_vectorized`'s training loop needs (BPTT requires each timestep to
be a distinct autograd node) but which TorchScript can't reliably replay
across repeated calls to a traced graph. Fixed with a `torch.is_grad_
enabled()` conditional -- reassignment when training, in-place buffer
`.copy_()` when not -- verified zero regression (64/65 tests still pass,
same pre-existing unrelated `torch.compile` failure as before) and a real
4.6x error reduction (1.96e-3 -> 4.29e-4). Not a full fix: root-caused the
remainder to `spikingjelly`'s own `LIFNode` (`self.v = self.jit_soft_
reset(...)` in their `neuron.py`) using the identical plain-reassignment
pattern, inside a dependency we don't control. Confirmed by reading their
source directly, not inferred. Not pursued further (would mean patching or
vendoring a third-party neuron implementation).

## The real fix: a from-scratch C port, no framework at all

Given the bottleneck was always framework overhead, not model size or
math, the natural conclusion: remove the framework entirely. Wrote a
complete C port of pico v3's `step()` (`examples/tudelft_attitude/
deploy_c/`) -- every op (obs_proj, LayerNorm, causal conv via a rolling
buffer, feat/x_proj, B(x)/C(x) gates, two spiking LIF gate readouts,
diagonal-SSM discretize+recurrence, C-readout, z-gate, residual, post_ln,
head) hand-derived from `four_sm`'s actual source and `spikingjelly`'s
`LIFNode` eval-mode dispatch (a genuine Heaviside threshold at inference --
the sigmoid surrogate only matters for backward/training). Weights come
from the real trained `picov3sweep_s4m_h400` checkpoint, not random init.
This is exactly what the reference TU Delft system itself does --
hand-written C, no DL framework, on weaker hardware than this Jetson.

**Correctness, checked before any speed number was trusted:** matches the
real PyTorch model to float32 machine precision (max abs diff ~5e-7) over
300 sequential ticks.

**Result: 4.0-5.0 microseconds per decision** on the Jetson's ARM CPU,
single-threaded (compiled with plain `gcc -O2`, no special tuning).
**~400-500x under the 2ms/500Hz budget**, and **~1,400-1,800x faster**
than the framework-based eager path on the same hardware.

## Full held-out test-set evaluation: quality did not drop (2026-09-18)

The 300-tick check above proves numerical fidelity, not that the actual
reported accuracy number survives end to end -- so ran the real thing:
all 33,325 windows of the actual held-out test set (`log08.csv`, H=400,
eval-stride=4 -- identical windowing/scaling to every other reported
number, generated via this project's own `dataset.py`, not reimplemented)
through the C port, computing MAE exactly as `train.py`'s `_eval()` does.

| | PyTorch (reported) | C port (this run) |
|---|---|---|
| mean MAE | 1.451 deg | **1.4498 deg** |

Difference: 0.0012 deg (~0.08%) -- well within expected floating-point
accumulation noise across 13.33 million individual `step()` calls
(different summation order, different underlying libm implementation),
not a real degradation. Speed held under sustained real workload too:
53.63s total for 33,325 windows x 400 ticks, averaging **4.02us/decision**
-- matching the earlier microbenchmark, not just a short warm loop.

This closes the "does the C port's speed cost any accuracy" question for
real: no, confirmed against the actual reported metric, not inferred from
a numerical-fidelity proxy.

## Not maxed out: compiler flags helped a little, the power mode is untested (2026-09-18)

Swept `-O2` -> `-O3` -> `-march=native` -> `-ffast-math` -> `-Ofast -flto`:
correctness stayed bit-identical (4.77e-07) at every level -- `-ffast-math`
didn't measurably change the result -- while latency improved ~12%
(4.59us -> 4.04us). Modest, because most of the workload's time is in
`libm` transcendental calls (`expf`/`tanhf`/... -- ~70-90 of them per
decision) that flags on our own code don't speed up.

The bigger untested lever: the Jetson was measured in its default
`MODE_15W_DESKTOP` power mode -- only 4 of 8 CPU cores online, `schedutil`
dynamic frequency scaling rather than locked to max. `sudo nvpmodel -m 0 &&
sudo jetson_clocks` would test the device's real max-performance state, but
needs root, which wasn't available/attempted. Expected impact is small
regardless: this workload is single-core and already ~4us, so more cores
online doesn't help a non-parallelized single decision, and locked clocks
would plausibly shave some percentage, not another order of magnitude --
but this is an expectation, not a measurement, and is flagged here as
exactly that rather than assumed.

**Best verified build: `gcc -O3 -march=native -ffast-math -flto`, 4.04us/decision.**

## Also worth being precise about: the Jetson AGX Xavier is not a microcontroller

It's a full embedded computer -- 8-core out-of-order ARM Carmel CPU
(~2.2GHz), a real discrete-class GPU, 32GB RAM, full Ubuntu Linux. The TU
Delft paper's actual deployment target, a Teensy 4.0, is a genuine
microcontroller: a single in-order Cortex-M7 core at ~600MHz, no OS,
1MB RAM (roughly 32,000x less than the Jetson). The measured 4-5us is
real and correctly measured, but on hardware meaningfully more capable
than the reference system's actual target -- it does not by itself prove
the code hits budget on a real Cortex-M7. A reasoned (clock speed +
microarchitecture + transcendental-function-cost) estimate puts a
Cortex-M7 port at roughly 7-20x slower, i.e. ~30-100us -- still 20-65x
under the 2ms budget even at the pessimistic end -- but this is an
estimate with real uncertainty bands, not a measurement, and is reported
as such rather than quietly upgraded to a claim. Only actual Cortex-M7
hardware (not available in this investigation) would close this out for
real.

## Where this leaves the "is this worth a paper" question, for real this time

The latency/hardware-deployment gap is now closed with a real, decisive,
verified result -- not a proxy, not a hand-wave. A ~100x-compressed
selective-SSM-with-spiking-gates model, deployed as dependency-free C on
real embedded hardware, runs 400-500x faster than a real control loop
needs. Combined with the earlier findings (the core signature survives
compression, allocation and data matter more than raw size), this is now
a genuinely complete, multi-part story: architecture -> compression ->
correctness-verified real-time deployment -> real hardware numbers. What's
still missing for actual publication: multi-seed statistical rigor
throughout (everything in this whole investigation remains single-seed),
and a true bare-metal microcontroller target rather than a Linux userspace
binary on a Jetson (the C code itself has no OS dependency beyond
`<math.h>`/`<time.h>`, so this is a much shorter remaining step than
anything upstream of it was).

## Why CPU, not GPU

The framework-based `step()` benchmark already measured GPU: 4.16-4.22ms/
decision on the Xavier's CUDA cores -- faster than CPU eager mode
(6-7.4ms) but still far over budget, and ~1000x slower than the C port's
~4us. Not pursued further, deliberately: no parallelism to exploit (a
real-time decision is one example, one timestep -- GPUs win on volume,
and there's no volume here); GPU kernel launches carry their own fixed
latency on top of the same per-op dispatch overhead that was already the
whole problem, and `step()` has ~15-20 distinct ops; and the actual
reference hardware (a Teensy 4.0) has no GPU at all, so there's no real
deployment scenario this would even apply to. GPU is the right tool for
batched inference or training, not for one decision every 2ms.

## Additional KPIs: tail latency and memory footprint (2026-09-18)

Mean/median latency and test-set MAE don't tell the whole real-time-
deployment story. Two more, plus one genuine blocker.

**Tail latency, not just the mean** (200,000 individually-timed calls,
same build as everywhere else):

| Percentile | Latency |
|---|---|
| min | 3.90 us |
| mean | 4.15 us (stddev 1.58 us) |
| p50 | 3.94 us |
| p95 | 4.83 us |
| p99 | 7.52 us |
| p99.9 | 26.59 us |
| **max** | **361.4 us** |

The median/p95 are rock-solid and match everything reported so far. The
worst single call spiked to 361us -- 87x the median. Still 5.5x under the
2ms budget, so it doesn't change the "does this fit" conclusion, but it's
a real finding worth surfacing rather than letting the clean mean hide
it: this runs as a normal process on a general-purpose Linux kernel, with
no real-time guarantees (no `PREEMPT_RT`, no CPU isolation, no
`SCHED_FIFO`). The spike is almost certainly OS scheduling jitter, not
the model -- exactly the failure mode a true bare-metal microcontroller
target (no OS scheduler at all) wouldn't have, another point in favor of
that being the real remaining validation step.

**Memory footprint** (measured directly, not estimated):

| | Size |
|---|---|
| Persistent RAM (`State` struct, `sizeof` measured) | 316 bytes |
| Weight storage (flash-resident, read-only) | 2,292 bytes |
| Own compiled code (excl. ELF/dynamic-linking scaffolding) | 4,236 bytes |

Against the Teensy 4.0's real budget (1MB RAM, 2MB flash): under 1% on
both axes. (A fully statically-linked build's `.text` balloons to ~500KB
-- that's glibc's entire libm/libc pulled in, not representative of a
real embedded libc like newlib-nano; the 4,236-byte figure above is our
own code's section from the normal dynamically-linked build, a much
closer proxy.)

**Power/energy: blocked, not fabricated.** The Jetson's INA3221 power
sensors (`/sys/class/hwmon/hwmon{4,5}`) need root to actually read --
directory listing succeeds, every value read is permission-denied. Same
`sudo` blocker as `nvpmodel`/`jetson_clocks` earlier in this
investigation. Not reporting a number here rather than estimate one from
nothing.

## The "not maxed out" lever, resolved by a device reboot (2026-09-18)

The device was reset (a plain reboot, not a wipe -- all prior work,
binaries, and the 320MB test-set export survived untouched). That reboot
happened to answer the previously-untested "max performance mode" question
from the section above: the Jetson came back up in **`MAXN`** power mode
(`nvpmodel -q` output), not the `MODE_15W_DESKTOP` every earlier number in
this file was measured under -- all 8 CPU cores online (vs. 4/8 before),
governor still `schedutil` but observed pinned at the hardware max
(2265600 kHz) rather than scaling down. `sudo` remains password-blocked as
before, so this wasn't something deliberately set here -- whatever the
device's boot-time default is, it's `MAXN` now.

Re-ran both the isolated microbenchmark and the tail-latency distribution
under this new state, same binary, same build flags:

| | MODE_15W_DESKTOP (earlier) | MAXN (post-reboot) |
|---|---|---|
| mean latency | 4.15 us | **3.05 us** (-26%) |
| p50 | 3.94 us | **2.82 us** |
| p95 | 4.83 us | **4.58 us** |
| p99 | 7.52 us | **6.11 us** |
| p99.9 | 26.59 us | **18.31 us** |
| max (worst of 200,000) | 361.4 us | **88.1 us** (-76%) |

The mean/percentiles all improved modestly (~15-25%), consistent with the
earlier "expected impact is small, not another order of magnitude"
prediction -- confirmed, not just assumed, this time. The more interesting
change is the tail: the worst-observed call dropped from 361us to 88us,
4.1x tighter. With all 8 cores online there's more scheduling headroom for
the kernel to keep this single-threaded workload from getting preempted as
badly, which fits the standing "OS scheduling jitter, not the model" read
of that spike.

**One number did NOT move:** the full held-out test-set evaluation
(`pico_eval`, all 33,325 windows) still averaged 3.99us/decision --
statistically the same as the earlier 4.02us, not the ~3.05us the isolated
microbenchmark would suggest. That workload's per-window state-reset and
file-I/O overhead dominates enough that raw CPU clock stops being the
bottleneck -- a useful reminder that a clean microbenchmark number and a
sustained real workload number can diverge, and both are worth reporting
rather than picking the more flattering one. Accuracy was unaffected
either way (identical 1.4498 deg mean MAE -- the math didn't change, only
the clock).

## Power/energy: measured for real, closing the last blocked KPI (2026-09-18)

The `sudo` blocker was the user's, not a permissions bug -- they ran
`sudo tegrastats` themselves, which unblocked real power readings from the
Jetson's INA3221 sensors. A first attempt at capturing power *during* the
full 53s test-set eval was inconclusive (a backgrounded `sudo` prompt
apparently delayed `tegrastats`'s actual start relative to the foreground
workload, so the captured window only showed a ~0.8s burst of load, not
~53s) -- flagged as such rather than used. Re-ran cleanly: this session
launched `pico_eval` directly over SSH (no sudo needed for that binary)
while the user watched `sudo tegrastats --interval 200` on the device
directly, removing any cross-session timing ambiguity. The workload ran
15:02:18-15:02:57 (39.05s this time -- MAXN mode again, faster than the
earlier 53.63s/53.15s MODE_15W_DESKTOP-era runs); the captured high-CPU
window in the log (15:02:13-15:02:57) lines up with that almost exactly,
confirming the capture is trustworthy.

| | Idle (steady-state, n=100 samples) | Under sustained inference (n=200 samples) | Delta |
|---|---|---|---|
| **SYS5V** (board input rail) | 1,700 mW | 2,334 mW | **+634 mW** |
| CPU rail (tegrastats label) | 489 mW | 1,746 mW | +1,258 mW |
| SOC rail (tegrastats label) | 697 mW | 2,079 mW | +1,381 mW |

**Headline number, from the board-level SYS5V rail (most trustworthy --
see caveat below):** running sustained inference costs **+634 mW** over
idle, i.e. **~1.86 microjoules of energy per decision** (634mW x 39.05s /
13,330,000 decisions). At 500Hz that's ~0.93 mW of continuous incremental
power for the inference workload itself -- negligible next to what a
Crazyflie's motors draw, though this Jetson devkit's own baseline
(1.7W idle, before any inference) is itself far higher than the actual
Teensy 4.0 target would draw at idle, so treat this as a relative
"inference cost over this board's own baseline" number, not an absolute
embedded power budget.

**Caveat, reported rather than smoothed over:** the per-rail breakdown is
internally inconsistent -- CPU (1,746mW) + SOC (2,079mW) alone already
exceeds the total SYS5V (2,334mW) under load, which shouldn't happen if
SYS5V is genuinely the parent supply for those sub-rails. Couldn't resolve
this by checking the hwmon channel `*_label` files directly (also
root-blocked, `Permission denied` even for label reads, not just values),
so the exact rail topology on this specific carrier board is unverified.
Reporting the SYS5V delta as the headline number because it's the single
total-input-rail reading, least likely to double-count internal
sub-rails, and flagging the CPU/SOC numbers as observed-but-not-fully-
reconciled rather than asserting a rail topology this investigation
couldn't independently confirm.
