// From-scratch C port of pico v3's S4MFilter.step() -- no PyTorch, no
// libtorch, no framework at all. Bypasses the entire class of dispatch/
// kernel-launch overhead this whole investigation found dominates
// wall-clock latency. Weights come from a real trained checkpoint
// (picov3sweep_s4m_h400/best.pt), exported by export.py -- not random
// initialization.
//
// Math verified against four_sm's actual source (core.py, readout.py,
// blocks.py, functional.py) and spikingjelly's LIFNode eval-mode dispatch
// (jit_eval_single_step_forward_hard_reset_decay_input, since this model
// uses v_reset=0.0/decay_input=True/eval mode -- a genuine Heaviside
// threshold, no surrogate gradient needed for inference).
//
// Correctness is checked against a real PyTorch-generated reference
// sequence (pico_reference.h) before any latency number is trusted --
// same discipline as every other step()-vs-reference check in this project.

#include <stdio.h>
#include <string.h>
#include <math.h>
#include <time.h>

#include "pico_weights.h"
#include "pico_reference.h"

typedef struct {
    float s[STATE_DIM];
    float conv_buf[D_MODEL][CONV_KERNEL];  // oldest .. newest, per channel
    float gin_lif_v[GATE_HIDDEN];
    float gin_syn[1];
    float dt_lif_v[GATE_HIDDEN];
    float dt_syn[STATE_DIM];
    float zgate_lif_v[GATE_HIDDEN];
    float zgate_syn[D_MODEL];  // z_gate's out_dim == readout_dim == D_MODEL
} State;

static void reset_state(State *st) {
    memset(st, 0, sizeof(State));
}

static inline float silu(float x) { return x / (1.0f + expf(-x)); }

static inline float softplus(float x) {
    // log1p(exp(x)), guarded against overflow for large x (matches
    // PyTorch's F.softplus threshold behavior closely enough for float32).
    if (x > 20.0f) return x;
    return log1pf(expf(x));
}

static inline float sigmoidf_(float x) { return 1.0f / (1.0f + expf(-x)); }

// y = W x + b.  W is row-major [out_dim][in_dim], matching nn.Linear.weight.
static void linear(const float *W, const float *b, const float *x, float *y, int out_dim, int in_dim) {
    for (int o = 0; o < out_dim; o++) {
        float acc = b[o];
        for (int i = 0; i < in_dim; i++) acc += W[o * in_dim + i] * x[i];
        y[o] = acc;
    }
}

// PyTorch LayerNorm: biased variance, eps=1e-5 (the default four_sm relies on).
static void layernorm(const float *gamma, const float *beta, const float *x, float *y, int n) {
    float mean = 0.0f;
    for (int i = 0; i < n; i++) mean += x[i];
    mean /= (float) n;
    float var = 0.0f;
    for (int i = 0; i < n; i++) { float d = x[i] - mean; var += d * d; }
    var /= (float) n;
    float inv_std = 1.0f / sqrtf(var + 1e-5f);
    for (int i = 0; i < n; i++) y[i] = (x[i] - mean) * inv_std * gamma[i] + beta[i];
}

// LIF neuron, single step, eval-mode hard-reset/decay-input path (spikingjelly
// neuron.py: jit_eval_single_step_forward_hard_reset_decay_input). Real
// threshold, not the sigmoid surrogate -- surrogate gradients only matter for
// backward/training, never for a forward-only deployed step.
static float lif_step(float *v, float x) {
    float v_new = *v + (x - (*v - LIF_V_RESET)) / LIF_TAU;
    float spike = (v_new >= LIF_V_THRESHOLD) ? 1.0f : 0.0f;
    *v = LIF_V_RESET * spike + (1.0f - spike) * v_new;
    return spike;
}

// SpikingReadout: enc(Linear) -> LIF -> dec(Linear) -> syn_state EMA.
// syn_state is updated in place; out receives the same (post-EMA) values.
static void spiking_readout(const float *enc_W, const float *enc_b, const float *dec_W, const float *dec_b,
                             float *lif_v, float *syn_state, int in_dim, int hidden, int out_dim,
                             const float *x, float *out) {
    float z[GATE_HIDDEN];
    linear(enc_W, enc_b, x, z, hidden, in_dim);
    float spk[GATE_HIDDEN];
    for (int i = 0; i < hidden; i++) spk[i] = lif_step(&lif_v[i], z[i]);
    float y[STATE_DIM];  // sized for the largest out_dim actually used (dt's 16)
    linear(dec_W, dec_b, spk, y, out_dim, hidden);
    for (int i = 0; i < out_dim; i++) {
        syn_state[i] = SYN_ALPHA * syn_state[i] + (1.0f - SYN_ALPHA) * y[i];
        out[i] = syn_state[i];
    }
}

// One real-time decision: obs[OBS_DIM] -> out[OUT_DIM]. O(1), no allocation.
static void step(State *st, const float *obs, float *out) {
    float tok[D_MODEL];
    linear(obs_proj_weight, obs_proj_bias, obs, tok, D_MODEL, OBS_DIM);

    float normed[D_MODEL];
    layernorm(layers_0_norm_weight, layers_0_norm_bias, tok, normed, D_MODEL);

    // Causal conv via a rolling buffer -- same trick as four_sm's own
    // step() fix: only the last CONV_KERNEL raw inputs are ever needed.
    for (int c = 0; c < D_MODEL; c++) {
        for (int k = 0; k < CONV_KERNEL - 1; k++) st->conv_buf[c][k] = st->conv_buf[c][k + 1];
        st->conv_buf[c][CONV_KERNEL - 1] = normed[c];
    }
    float x_conv[D_MODEL];
    for (int c = 0; c < D_MODEL; c++) {
        float acc = layers_0_ssm_conv1d_bias[c];
        for (int k = 0; k < CONV_KERNEL; k++)
            acc += layers_0_ssm_conv1d_weight[c * CONV_KERNEL + k] * st->conv_buf[c][k];
        x_conv[c] = acc;
    }

    float f0[FEAT_DIM], f1[FEAT_DIM];
    linear(layers_0_ssm_feat_0_weight, layers_0_ssm_feat_0_bias, x_conv, f0, FEAT_DIM, D_MODEL);
    for (int i = 0; i < FEAT_DIM; i++) f0[i] = silu(f0[i]);
    linear(layers_0_ssm_feat_2_weight, layers_0_ssm_feat_2_bias, f0, f1, FEAT_DIM, FEAT_DIM);
    for (int i = 0; i < FEAT_DIM; i++) f1[i] = silu(f1[i]);

    float xmix[FEAT_DIM];
    linear(layers_0_ssm_x_proj_weight, layers_0_ssm_x_proj_bias, f1, xmix, FEAT_DIM, FEAT_DIM);
    for (int i = 0; i < FEAT_DIM; i++) xmix[i] = tanhf(xmix[i]);

    float b_sel[STATE_DIM];
    linear(layers_0_ssm_b_in_weight, layers_0_ssm_b_in_bias, xmix, b_sel, STATE_DIM, FEAT_DIM);
    for (int i = 0; i < STATE_DIM; i++) b_sel[i] = softplus(b_sel[i]);

    float c0[C_HIDDEN], c0n[C_HIDDEN], c_low_rank[C_RANK];
    linear(layers_0_ssm_c_network_0_weight, layers_0_ssm_c_network_0_bias, xmix, c0, C_HIDDEN, FEAT_DIM);
    layernorm(layers_0_ssm_c_network_1_weight, layers_0_ssm_c_network_1_bias, c0, c0n, C_HIDDEN);
    for (int i = 0; i < C_HIDDEN; i++) c0n[i] = silu(c0n[i]);
    linear(layers_0_ssm_c_network_3_weight, layers_0_ssm_c_network_3_bias, c0n, c_low_rank, C_RANK, C_HIDDEN);
    for (int i = 0; i < C_RANK; i++) c_low_rank[i] = tanhf(c_low_rank[i]);

    float gin_raw[1];
    spiking_readout(layers_0_ssm_gin_enc_weight, layers_0_ssm_gin_enc_bias,
                     layers_0_ssm_gin_dec_weight, layers_0_ssm_gin_dec_bias,
                     st->gin_lif_v, st->gin_syn, FEAT_DIM, GATE_HIDDEN, 1, xmix, gin_raw);
    float gin = sigmoidf_(gin_raw[0] / GATE_TEMP);

    float dt_raw[STATE_DIM];
    spiking_readout(layers_0_ssm_dt_enc_weight, layers_0_ssm_dt_enc_bias,
                     layers_0_ssm_dt_dec_weight, layers_0_ssm_dt_dec_bias,
                     st->dt_lif_v, st->dt_syn, FEAT_DIM, GATE_HIDDEN, STATE_DIM, xmix, dt_raw);
    float dt[STATE_DIM];
    for (int i = 0; i < STATE_DIM; i++) {
        float v = softplus(dt_raw[i] + layers_0_ssm_dt_bias[i]);
        if (v < DT_MIN) v = DT_MIN;
        if (v > DT_MAX) v = DT_MAX;
        dt[i] = v;
    }

    // u_proj reads normed (post-LayerNorm, pre-conv) -- matches
    // SpikingSSMBlock.step() calling self.ssm.step(normed_t, normed_t).
    float u_vec[STATE_DIM];
    linear(layers_0_ssm_u_proj_weight, layers_0_ssm_u_proj_bias, normed, u_vec, STATE_DIM, D_MODEL);

    for (int i = 0; i < STATE_DIM; i++) {
        float a = -expf(layers_0_ssm_logA[i]);
        float x = a * dt[i];
        float phi = expf(x);
        if (phi > 1.0f - 1e-6f) phi = 1.0f - 1e-6f;
        float beta;
        if (fabsf(a) < 1e-6f) beta = dt[i];
        else beta = expm1f(x) / a;
        float Bx = layers_0_ssm_b[i] * b_sel[i] * gin;
        float inj = beta * (Bx * u_vec[i]);
        st->s[i] = phi * st->s[i] + inj;
    }

    float c_inter[C_RANK];
    for (int r = 0; r < C_RANK; r++) {
        float acc = 0.0f;
        for (int i = 0; i < STATE_DIM; i++) acc += st->s[i] * layers_0_ssm_c_proj_left[i * C_RANK + r];
        c_inter[r] = acc * c_low_rank[r];
    }
    float y_ssm[D_MODEL];
    for (int o = 0; o < D_MODEL; o++) {
        float acc = 0.0f;
        for (int r = 0; r < C_RANK; r++) acc += c_inter[r] * layers_0_ssm_c_proj_right[r * D_MODEL + o];
        y_ssm[o] = acc;
    }

    float zgate_raw[D_MODEL];
    spiking_readout(layers_0_ssm_z_gate_enc_weight, layers_0_ssm_z_gate_enc_bias,
                     layers_0_ssm_z_gate_dec_weight, layers_0_ssm_z_gate_dec_bias,
                     st->zgate_lif_v, st->zgate_syn, FEAT_DIM, GATE_HIDDEN, D_MODEL, xmix, zgate_raw);
    for (int i = 0; i < D_MODEL; i++) y_ssm[i] *= sigmoidf_(zgate_raw[i] / GATE_TEMP);

    float block_out[D_MODEL];
    for (int i = 0; i < D_MODEL; i++) block_out[i] = tok[i] + y_ssm[i];  // dropout=0 in eval

    float post[D_MODEL];
    layernorm(post_ln_weight, post_ln_bias, block_out, post, D_MODEL);

    linear(head_weight, head_bias, post, out, OUT_DIM, D_MODEL);
}

int main(void) {
    State st;

    // ---- Correctness: replay the real PyTorch-generated reference sequence ----
    reset_state(&st);
    float max_abs_diff = 0.0f;
    for (int t = 0; t < REF_T; t++) {
        float obs[OBS_DIM];
        for (int i = 0; i < OBS_DIM; i++) obs[i] = ref_input[t * OBS_DIM + i];
        float out[OUT_DIM];
        step(&st, obs, out);
        for (int i = 0; i < OUT_DIM; i++) {
            float diff = fabsf(out[i] - ref_output[t * OUT_DIM + i]);
            if (diff > max_abs_diff) max_abs_diff = diff;
        }
    }
    printf("Correctness: max abs diff over %d ticks vs PyTorch reference = %.6e  -> %s\n",
           REF_T, max_abs_diff, max_abs_diff < 1e-3f ? "CORRECT" : "MISMATCH");
    if (max_abs_diff >= 1e-3f) {
        printf("ABORTING latency measurement -- correctness check failed.\n");
        return 1;
    }

    // ---- Latency: single-decision, O(1), no framework overhead at all ----
    reset_state(&st);
    float obs[OBS_DIM] = {0.1f, -0.2f, 0.05f, 0.3f, -0.1f, 0.02f};
    float out[OUT_DIM];
    for (int i = 0; i < 100; i++) step(&st, obs, out);  // warmup

    const int N = 200000;  // fine-grained: each call is expected to be microseconds, not ms
    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    for (int i = 0; i < N; i++) step(&st, obs, out);
    clock_gettime(CLOCK_MONOTONIC, &t1);
    double elapsed_s = (t1.tv_sec - t0.tv_sec) + (t1.tv_nsec - t0.tv_nsec) * 1e-9;
    double per_call_us = (elapsed_s / N) * 1e6;
    printf("Latency: %.4f us/decision over %d calls (%.6f ms)  -- 500Hz/2ms budget: %s\n",
           per_call_us, N, per_call_us / 1000.0, per_call_us / 1000.0 < 2.0 ? "FITS" : "OVER");
    return 0;
}
