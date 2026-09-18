// Full held-out test-set evaluation of the C port -- reads test_windows.bin
// (33,325 real windows from log08.csv, H=400, eval-stride=4 -- exported by
// export_test_set.py using this project's own dataset.py, so windowing and
// scaling are byte-identical to every other reported pico v3 H=400 number)
// and reports mean MAE in degrees, computed exactly the way train.py's
// _eval() does: per-dim MAE (pitch, roll) each averaged over all windows,
// then those two averaged together.
//
// This is the piece that closes the "does accuracy carry over end to end"
// question for real, not just via a 300-tick numerical-fidelity spot check.

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>

#include "pico_weights.h"

// ---- (identical to pico_step.c -- kept in sync by hand; small enough
// that duplicating rather than sharing a header keeps this file
// self-contained for anyone reading just the eval harness) ----
typedef struct {
    float s[STATE_DIM];
    float conv_buf[D_MODEL][CONV_KERNEL];
    float gin_lif_v[GATE_HIDDEN];
    float gin_syn[1];
    float dt_lif_v[GATE_HIDDEN];
    float dt_syn[STATE_DIM];
    float zgate_lif_v[GATE_HIDDEN];
    float zgate_syn[D_MODEL];
} State;

static void reset_state(State *st) { memset(st, 0, sizeof(State)); }
static inline float silu(float x) { return x / (1.0f + expf(-x)); }
static inline float softplus(float x) { return x > 20.0f ? x : log1pf(expf(x)); }
static inline float sigmoidf_(float x) { return 1.0f / (1.0f + expf(-x)); }

static void linear(const float *W, const float *b, const float *x, float *y, int out_dim, int in_dim) {
    for (int o = 0; o < out_dim; o++) {
        float acc = b[o];
        for (int i = 0; i < in_dim; i++) acc += W[o * in_dim + i] * x[i];
        y[o] = acc;
    }
}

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

static float lif_step(float *v, float x) {
    float v_new = *v + (x - (*v - LIF_V_RESET)) / LIF_TAU;
    float spike = (v_new >= LIF_V_THRESHOLD) ? 1.0f : 0.0f;
    *v = LIF_V_RESET * spike + (1.0f - spike) * v_new;
    return spike;
}

static void spiking_readout(const float *enc_W, const float *enc_b, const float *dec_W, const float *dec_b,
                             float *lif_v, float *syn_state, int in_dim, int hidden, int out_dim,
                             const float *x, float *out) {
    float z[GATE_HIDDEN];
    linear(enc_W, enc_b, x, z, hidden, in_dim);
    float spk[GATE_HIDDEN];
    for (int i = 0; i < hidden; i++) spk[i] = lif_step(&lif_v[i], z[i]);
    float y[STATE_DIM];
    linear(dec_W, dec_b, spk, y, out_dim, hidden);
    for (int i = 0; i < out_dim; i++) {
        syn_state[i] = SYN_ALPHA * syn_state[i] + (1.0f - SYN_ALPHA) * y[i];
        out[i] = syn_state[i];
    }
}

static void step(State *st, const float *obs, float *out) {
    float tok[D_MODEL];
    linear(obs_proj_weight, obs_proj_bias, obs, tok, D_MODEL, OBS_DIM);

    float normed[D_MODEL];
    layernorm(layers_0_norm_weight, layers_0_norm_bias, tok, normed, D_MODEL);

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
    for (int i = 0; i < D_MODEL; i++) block_out[i] = tok[i] + y_ssm[i];

    float post[D_MODEL];
    layernorm(post_ln_weight, post_ln_bias, block_out, post, D_MODEL);

    linear(head_weight, head_bias, post, out, OUT_DIM, D_MODEL);
}

int main(void) {
    FILE *f = fopen("test_windows.bin", "rb");
    if (!f) { fprintf(stderr, "cannot open test_windows.bin\n"); return 1; }

    int n_windows, hist, obs_dim;
    if (fread(&n_windows, sizeof(int), 1, f) != 1 ||
        fread(&hist, sizeof(int), 1, f) != 1 ||
        fread(&obs_dim, sizeof(int), 1, f) != 1) {
        fprintf(stderr, "bad header\n"); return 1;
    }
    printf("test_windows.bin: n_windows=%d H=%d obs_dim=%d\n", n_windows, hist, obs_dim);
    if (hist != 400 || obs_dim != OBS_DIM) {
        fprintf(stderr, "unexpected header shape (expected H=400, obs_dim=%d)\n", OBS_DIM);
        return 1;
    }

    float *obs_hist = malloc(sizeof(float) * hist * obs_dim);
    double abs_err_sum[2] = {0.0, 0.0};

    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);

    for (int w = 0; w < n_windows; w++) {
        if (fread(obs_hist, sizeof(float), (size_t) hist * obs_dim, f) != (size_t) hist * obs_dim) {
            fprintf(stderr, "truncated file at window %d\n", w); return 1;
        }
        float target[2];
        if (fread(target, sizeof(float), 2, f) != 2) { fprintf(stderr, "truncated target at window %d\n", w); return 1; }

        State st;
        reset_state(&st);
        float out[OUT_DIM];
        for (int t = 0; t < hist; t++) {
            step(&st, &obs_hist[t * obs_dim], out);
        }
        // Unscale prediction the same way export_test_set.py unscaled the
        // target (divide by TARGET_SCALE=0.05) -- matches train.py's
        // mae_deg = mae/0.05 exactly.
        float pred_deg[2] = { out[0] / 0.05f, out[1] / 0.05f };
        abs_err_sum[0] += fabsf(pred_deg[0] - target[0]);
        abs_err_sum[1] += fabsf(pred_deg[1] - target[1]);

        if ((w + 1) % 5000 == 0) printf("  ... %d/%d windows\n", w + 1, n_windows);
    }
    clock_gettime(CLOCK_MONOTONIC, &t1);
    double elapsed = (t1.tv_sec - t0.tv_sec) + (t1.tv_nsec - t0.tv_nsec) * 1e-9;

    double pitch_mae = abs_err_sum[0] / n_windows;
    double roll_mae = abs_err_sum[1] / n_windows;
    double mean_mae = (pitch_mae + roll_mae) / 2.0;

    printf("\n=== Full test-set evaluation (C port, %d real windows) ===\n", n_windows);
    printf("pitch MAE: %.4f deg\n", pitch_mae);
    printf("roll  MAE: %.4f deg\n", roll_mae);
    printf("mean  MAE: %.4f deg\n", mean_mae);
    printf("(PyTorch reference for this exact checkpoint/split: mean MAE = 1.451 deg)\n");
    printf("Total eval time: %.2f s (%.1f windows/s, %.2f us/decision average)\n",
           elapsed, n_windows / elapsed, (elapsed / ((double) n_windows * hist)) * 1e6);

    free(obs_hist);
    fclose(f);
    return 0;
}
