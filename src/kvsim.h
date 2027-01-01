/* kvsim.h -- TEST ONLY (compiled with -DKVSIM): a compressed KV cache, simulated on the CPU
 * path, to measure a format's quality before any kernel is written for it.
 *
 * The rows are replaced by what the compressed cache would give back, then kept in float16
 * as usual; the bytes are computed, never allocated. Run with Q36_KV=f16.
 *
 *   KVSIM_K, KVSIM_V   the format of the keys / values (f16 when unset):
 *     q8r q6r q5r q4r  symmetric b-bit blocks of 32 (absmax, float16 scale) after random signs +
 *                      Walsh-Hadamard over the head (8.5 / 6.5 / 5.5 / 4.5 bits a value)
 *     q4               llama.cpp q4_0, not rotated (4.5 bits)
 *     tq4 tq3 tq2      TurboQuant-style: rotated, the row's norm in float16, each value the nearest
 *                      Lloyd-Max level for a Gaussian (b bits + 16/head_dim bits)
 *     c4 c3 c8         per channel (KIVI keys): min/max in float16 per channel over a group of
 *                      KVSIM_G positions (b + 32/G bits)
 *     c4r              c4 on the rotated rows
 *     i8               the GPU paged KV's mode 8: int8, one float scale a row (absmax/127), not rotated (8.25 bits)
 *     l4 l3            the GPU's modes 44/35 per side: rotated, Lloyd-Max levels times each 32's RMS (f16 scale here)
 *   KVSIM_G     positions per channel group (default 32)
 *   KVSIM_WIN   the last WIN positions stay float16 (default 0)
 *   KVSIM_SINK  the first SINK positions stay float16 (default 0)
 *
 * When a row is compressed: a position is compressed once it is WIN positions behind the
 * newest row (per channel: when its whole group is). Rows of the current step that already
 * fall outside the window are compressed BEFORE the step's attention reads them, so a long
 * prompt chunk reads its own older rows compressed too (stricter than a cache that keeps a
 * chunk in float16 while it is read). A per-layer mark keeps each row compressed exactly once. */
#ifndef KVSIM_H
#define KVSIM_H
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include "kv16.h"

enum { KS_F16 = 0, KS_Q8R, KS_Q6R, KS_Q5R, KS_Q4R, KS_Q4, KS_TQ4, KS_TQ3, KS_TQ2, KS_C4, KS_C3, KS_C8, KS_C4R, KS_I8, KS_L4, KS_L3, KS_N };
static const char *ks_names[KS_N] = { "f16", "q8r", "q6r", "q5r", "q4r", "q4", "tq4", "tq3", "tq2", "c4", "c3", "c8", "c4r", "i8", "l4", "l3" };
static int ks_init, ks_fmt[2], ks_G = 32, ks_win, ks_sink;
static int ks_mark[512][2];   /* per layer and K/V: positions [0, mark) are done (compressed, or kept as sink) */

static int ks_parse(const char *e) {
    if (!e || !*e) return KS_F16;
    for (int i = 0; i < KS_N; i++) if (!strcmp(e, ks_names[i])) return i;
    fprintf(stderr, "[kvsim] unknown format '%s'\n", e); exit(2);
}
static inline int ks_chan(int f) { return f == KS_C4 || f == KS_C3 || f == KS_C8 || f == KS_C4R; }
static inline int ks_on(void) {
    if (!ks_init) {
        ks_fmt[0] = ks_parse(getenv("KVSIM_K")); ks_fmt[1] = ks_parse(getenv("KVSIM_V"));
        if (getenv("KVSIM_G")) ks_G = atoi(getenv("KVSIM_G"));
        if (ks_G < 1 || ks_G > 1024) { fprintf(stderr, "[kvsim] KVSIM_G 1..1024\n"); exit(2); }
        ks_win = getenv("KVSIM_WIN") ? atoi(getenv("KVSIM_WIN")) : 0;
        ks_sink = getenv("KVSIM_SINK") ? atoi(getenv("KVSIM_SINK")) : 0;
        ks_init = 1;
        if (ks_fmt[0] || ks_fmt[1])
            fprintf(stderr, "[kvsim] TEST KV cache: K %s, V %s, group %d, first %d and last %d positions float16\n",
                    ks_names[ks_fmt[0]], ks_names[ks_fmt[1]], ks_G, ks_sink, ks_win);
    }
    return ks_fmt[0] || ks_fmt[1];
}

static void ks_fwht(float *x, int n) {
    for (int h = 1; h < n; h <<= 1)
        for (int i = 0; i < n; i += h << 1)
            for (int j = i; j < i + h; j++) { float a = x[j], b = x[j + h]; x[j] = a + b; x[j + h] = a - b; }
    const float s = 1.f / sqrtf((float)n);
    for (int i = 0; i < n; i++) x[i] *= s;
}
static inline float ks_sign(int layer, int which, int i) {   /* the same hash as kv_k8v4.h */
    uint32_t h = (uint32_t)(layer * 2 + which) * 0x9E3779B1u ^ (uint32_t)i * 0x85EBCA77u;
    h ^= h >> 15; h *= 0x2C1B3C6Du; h ^= h >> 12;
    return (h & 1) ? -1.f : 1.f;
}
static void ks_rot(float *x, int n, int layer, int which) { for (int i = 0; i < n; i++) x[i] *= ks_sign(layer, which, i); ks_fwht(x, n); }
static void ks_unrot(float *x, int n, int layer, int which) { ks_fwht(x, n); for (int i = 0; i < n; i++) x[i] *= ks_sign(layer, which, i); }
static inline float ks_h(float x) { return kv16_to(kv16_from(x)); }

/* symmetric b-bit block: b == 4 is llama's q4_0 (d = signed absmax / -8, levels -8..7) */
static void ks_block(float *x, int n, int b) {
    float amax = 0, mx = 0;
    for (int i = 0; i < n; i++) { float a = fabsf(x[i]); if (a > amax) { amax = a; mx = x[i]; } }
    if (b == 4) {
        float d = mx / -8.f; const float id = d ? 1.f / d : 0.f; d = ks_h(d);
        for (int i = 0; i < n; i++) { int q = (int)(int8_t)(x[i] * id + 8.5f); if (q > 15) q = 15; x[i] = (float)(q - 8) * d; }
        return;
    }
    const float L = (float)((1 << (b - 1)) - 1);
    float d = amax / L; const float id = d ? 1.f / d : 0.f; d = ks_h(d);
    for (int i = 0; i < n; i++) x[i] = roundf(x[i] * id) * d;
}
/* Lloyd-Max levels (positive half) for a unit Gaussian */
static const float ks_lm2[2] = { 0.4528f, 1.5104f };
static const float ks_lm3[4] = { 0.2451f, 0.7560f, 1.3439f, 2.1520f };
static const float ks_lm4[8] = { 0.1284f, 0.3881f, 0.6568f, 0.9424f, 1.2562f, 1.6181f, 2.0690f, 2.7326f };
static void ks_tq(float *x, int n, int b) {   /* x already rotated */
    const float *lv = b == 4 ? ks_lm4 : b == 3 ? ks_lm3 : ks_lm2; const int nl = 1 << (b - 1);
    double ss = 0; for (int i = 0; i < n; i++) ss += (double)x[i] * x[i];
    const float nrm = (float)sqrt(ss); if (nrm == 0) return;
    const float sc = sqrtf((float)n) / nrm;
    /* the stored scale: chosen so the reconstruction's projection on x is exact (least squares) */
    double num = 0, den = 0;
    for (int i = 0; i < n; i++) {
        float u = fabsf(x[i] * sc); int k = 0;
        while (k + 1 < nl && fabsf(u - lv[k + 1]) < fabsf(u - lv[k])) k++;
        const float y = x[i] < 0 ? -lv[k] : lv[k];
        num += (double)y * x[i]; den += (double)y * y; x[i] = y;
    }
    const float d = ks_h(den > 0 ? (float)(num / den) : 0.f);
    for (int i = 0; i < n; i++) x[i] *= d;
}
/* one row of format f (a per-token format), in place */
static void ks_lmq(float *x, int n, int b) {   /* mine_kvq.cuh mkq_code: nearest level of x / RMS */
    const float *lv = b == 4 ? ks_lm4 : ks_lm3; const int nl = 1 << (b - 1);
    float e = 0; for (int i = 0; i < n; i++) e += x[i] * x[i];
    const float gs = ks_h(sqrtf(e / n));   /* stored as float16 (3.5 / 4.5 bits a value) */
    for (int i = 0; i < n; i++) {
        const float a = gs > 0 ? fabsf(x[i]) / gs : 0; int k = 0;
        while (k + 1 < nl && a > 0.5f * (lv[k] + lv[k + 1])) k++;
        x[i] = (x[i] < 0 ? -lv[k] : lv[k]) * gs;
    }
}
static void ks_row(float *x, int dim, int layer, int which, int f) {
    if (f == KS_F16) return;
    if (f == KS_I8) {
        float a = 0; for (int i = 0; i < dim; i++) a = fmaxf(a, fabsf(x[i]));
        const float sc = a / 127.f, inv = sc > 0 ? 1.f / sc : 0.f;
        for (int i = 0; i < dim; i++) { int q = (int)rintf(x[i] * inv); q = q > 127 ? 127 : q < -127 ? -127 : q; x[i] = q * sc; }
        return;
    }
    const int rot = f != KS_Q4 && (dim & (dim - 1)) == 0;
    if (rot) ks_rot(x, dim, layer, which);
    if (f == KS_TQ4 || f == KS_TQ3 || f == KS_TQ2) ks_tq(x, dim, f == KS_TQ4 ? 4 : f == KS_TQ3 ? 3 : 2);
    else if (f == KS_L4 || f == KS_L3) for (int o = 0; o < dim; o += 32) ks_lmq(x + o, dim - o < 32 ? dim - o : 32, f == KS_L4 ? 4 : 3);
    else {
        const int b = f == KS_Q8R ? 8 : f == KS_Q6R ? 6 : f == KS_Q5R ? 5 : 4;
        for (int o = 0; o < dim; o += 32) ks_block(x + o, dim - o < 32 ? dim - o : 32, b);
    }
    if (rot) ks_unrot(x, dim, layer, which);
}
/* npos rows (pointers) x dim, per channel asymmetric b-bit, min and step in float16 */
static void ks_group(float **rows, int npos, int dim, int b, int layer, int which, int rot) {
    if (rot) for (int t = 0; t < npos; t++) ks_rot(rows[t], dim, layer, which);
    const float L = (float)((1 << b) - 1);
    for (int ch = 0; ch < dim; ch++) {
        float lo = rows[0][ch], hi = lo;
        for (int t = 1; t < npos; t++) { float v = rows[t][ch]; if (v < lo) lo = v; if (v > hi) hi = v; }
        const float d = ks_h((hi - lo) / L), mn = ks_h(lo);
        for (int t = 0; t < npos; t++) {
            int q = d ? (int)roundf((rows[t][ch] - mn) / d) : 0; if (q < 0) q = 0; if (q > (int)L) q = (int)L;
            rows[t][ch] = mn + q * d;
        }
    }
    if (rot) for (int t = 0; t < npos; t++) ks_unrot(rows[t], dim, layer, which);
}

/* One layer's step: positions [pos_base, pos_base + S) are in k / vv (float, already float16-rounded,
 * S*KV rows of dim), the earlier ones in the cache (uint16 at cache16 + at(h, t)). Compresses every
 * position that has left the window and is not yet done, in the cache or in the step's rows. */
typedef int64_t (*ks_at_fn)(const void *m, int layer, int h, int t);
static void ks_step(const void *m, ks_at_fn at, int layer, uint16_t *K16, uint16_t *V16,
                    float *k, float *vv, int S, int KV, int dim, int pos_base) {
    if (layer >= 512) return;
    if (pos_base == 0) ks_mark[layer][0] = ks_mark[layer][1] = 0;
    const int hi = pos_base + S - ks_win;
    for (int w = 0; w < 2; w++) {
        const int f = ks_fmt[w]; if (f == KS_F16) continue;
        const int lo = ks_mark[layer][w] > ks_sink ? ks_mark[layer][w] : ks_sink;
        uint16_t *C = w ? V16 : K16; float *X = w ? vv : k;
        int h2 = hi;
        if (ks_chan(f)) h2 = lo + (hi - lo > 0 ? (hi - lo) / ks_G * ks_G : 0);
        if (h2 <= lo) continue;
        const int npos = h2 - lo;
        float *buf = malloc((size_t)npos * dim * sizeof(float));
        float **rp = malloc((size_t)npos * sizeof(float *));
        if (!buf || !rp) { fprintf(stderr, "[kvsim] out of memory\n"); exit(1); }
        for (int h = 0; h < KV; h++) {
            for (int t = lo; t < h2; t++) {
                float *d = buf + (int64_t)(t - lo) * dim; rp[t - lo] = d;
                if (t < pos_base) kv16_unpack(d, C + at(m, layer, h, t), dim);
                else memcpy(d, X + ((int64_t)(t - pos_base) * KV + h) * dim, (size_t)dim * sizeof(float));
            }
            if (ks_chan(f)) {
                const int b = f == KS_C3 ? 3 : f == KS_C8 ? 8 : 4;
                for (int g = 0; g < npos; g += ks_G) ks_group(rp + g, ks_G, dim, b, layer, w, f == KS_C4R);
            } else for (int t = 0; t < npos; t++) ks_row(rp[t], dim, layer, w, f);
            for (int t = lo; t < h2; t++) {
                float *d = rp[t - lo];
                if (t < pos_base) kv16_pack(C + at(m, layer, h, t), d, dim);
                else { float *o = X + ((int64_t)(t - pos_base) * KV + h) * dim; memcpy(o, d, (size_t)dim * sizeof(float)); kv16_round(o, dim); }
            }
        }
        free(buf); free(rp);
        ks_mark[layer][w] = h2;
    }
}
#endif
