/* kv_k8v4.h -- the KV cache with 8-bit keys and 4-bit values (Q36_KV=k8v4, the default).
 *
 * Each K and V head row (k_head_dim values, a multiple of 32 and a power of 2) is rotated
 * before it is stored: random signs, then a normalised Walsh-Hadamard transform. The rotation
 * spreads a few large channels over the whole head, so 32-value blocks with one scale hold it
 * well. Keys are stored in ggml's q8_0 layout (a float16 scale, 32 int8: 34 bytes a block),
 * values in q4_0 (a float16 scale, 16 bytes of nibbles: 18 bytes a block, element j in the
 * low nibble of byte j and element j+16 in the high one), with ggml's own rounding.
 *
 * Reading needs no un-rotation of the rows: the rotation R is orthogonal, so q.k = (Rq).(Rk)
 * and the attention rotates each query once (kvq_rotate) and scores it against the stored
 * rows as they are; the values' weighted sum is taken in the rotated space and rotated back
 * once a head (kvq_unrotate). Measured on Qwen3-Coder-30B-A3B (2,048-token prompt, 64 scored
 * tokens, the simulation in sparecore-kvtest): KL 0.014 from the float16 cache, the same top
 * token 93.8% of the time, 39 KiB a token instead of 96. */
#ifndef KV_K8V4_H
#define KV_K8V4_H
#include <math.h>
#include <stdint.h>
#include <string.h>
#include "kv16.h"

#define KVQ_BLK   32
#define KVQ_KBYTES 34   /* q8_0 block */
#define KVQ_VBYTES 18   /* q4_0 block */
#define KVQ_MAXD  256   /* largest head the attention's stack buffers take */

/* bytes of n values (n a multiple of 32) of K (which 0) or V (which 1) */
static inline size_t kvq_bytes(int which, int64_t n) { return (size_t)(n / KVQ_BLK) * (which ? KVQ_VBYTES : KVQ_KBYTES); }

/* the sign of dimension i for (layer, K or V): a fixed hash, the same in every run and build */
static inline float kvq_sign(int layer, int which, int i) {
    uint32_t h = (uint32_t)(layer * 2 + which) * 0x9E3779B1u ^ (uint32_t)i * 0x85EBCA77u;
    h ^= h >> 15; h *= 0x2C1B3C6Du; h ^= h >> 12;
    return (h & 1) ? -1.f : 1.f;
}
static inline void kvq_fwht(float *x, int n) {   /* normalised: its own inverse */
    for (int h = 1; h < n; h <<= 1)
        for (int i = 0; i < n; i += h << 1)
            for (int j = i; j < i + h; j++) { const float a = x[j], b = x[j + h]; x[j] = a + b; x[j + h] = a - b; }
    const float s = 1.f / sqrtf((float)n);
    for (int i = 0; i < n; i++) x[i] *= s;
}
/* R x = H (signs * x); R^T y = signs * (H y) */
static inline void kvq_rotate(float *x, int n, int layer, int which) {
    for (int i = 0; i < n; i++) x[i] *= kvq_sign(layer, which, i);
    kvq_fwht(x, n);
}
static inline void kvq_unrotate(float *x, int n, int layer, int which) {
    kvq_fwht(x, n);
    for (int i = 0; i < n; i++) x[i] *= kvq_sign(layer, which, i);
}

static inline void kvq_put_scale(uint8_t *b, float d) { const uint16_t h = kv16_from(d); memcpy(b, &h, 2); }
static inline float kvq_get_scale(const uint8_t *b) { uint16_t h; memcpy(&h, b, 2); return kv16_to(h); }

/* one head row (n values) into its blocks: dst is the row's first byte */
static inline void kvq_put_row(uint8_t *dst, const float *src, int n, int layer, int which) {
    float x[KVQ_MAXD];
    memcpy(x, src, (size_t)n * sizeof(float));
    kvq_rotate(x, n, layer, which);
    for (int b = 0; b < n; b += KVQ_BLK) {
        const float *v = x + b;
        if (!which) {   /* q8_0 (quantize_row_q8_0_ref) */
            uint8_t *o = dst + (size_t)(b / KVQ_BLK) * KVQ_KBYTES;
            float amax = 0;
            for (int i = 0; i < KVQ_BLK; i++) { const float a = fabsf(v[i]); if (a > amax) amax = a; }
            const float d = amax / 127.f, id = d ? 1.f / d : 0.f;
            kvq_put_scale(o, d);
            for (int i = 0; i < KVQ_BLK; i++) o[2 + i] = (uint8_t)(int8_t)roundf(v[i] * id);
        } else {        /* q4_0 (quantize_row_q4_0_ref) */
            uint8_t *o = dst + (size_t)(b / KVQ_BLK) * KVQ_VBYTES;
            float amax = 0, mx = 0;
            for (int i = 0; i < KVQ_BLK; i++) { const float a = fabsf(v[i]); if (a > amax) { amax = a; mx = v[i]; } }
            const float d = mx / -8.f, id = d ? 1.f / d : 0.f;
            kvq_put_scale(o, d);
            for (int j = 0; j < KVQ_BLK / 2; j++) {
                int q0 = (int)(int8_t)(v[j] * id + 8.5f), q1 = (int)(int8_t)(v[j + 16] * id + 8.5f);
                if (q0 > 15) q0 = 15; if (q1 > 15) q1 = 15;
                o[2 + j] = (uint8_t)(q0 | (q1 << 4));
            }
        }
    }
}

/* q . k for a rotated query and a stored key row */
static inline float kvq_dot_k(const float *q, const uint8_t *row, int n) {
    float sum = 0;
    for (int b = 0; b < n; b += KVQ_BLK) {
        const uint8_t *o = row + (size_t)(b / KVQ_BLK) * KVQ_KBYTES;
        const int8_t *c = (const int8_t *)(o + 2);
        float s = 0;
        for (int i = 0; i < KVQ_BLK; i++) s += q[b + i] * (float)c[i];
        sum += s * kvq_get_scale(o);
    }
    return sum;
}
/* y += a * v for a stored value row, y in the rotated space */
static inline void kvq_axpy_v(float *y, float a, const uint8_t *row, int n) {
    for (int b = 0; b < n; b += KVQ_BLK) {
        const uint8_t *o = row + (size_t)(b / KVQ_BLK) * KVQ_VBYTES;
        const float ad = a * kvq_get_scale(o);
        float *yb = y + b;
        for (int j = 0; j < KVQ_BLK / 2; j++) {
            yb[j]      += ad * (float)((o[2 + j] & 15) - 8);
            yb[j + 16] += ad * (float)((o[2 + j] >> 4) - 8);
        }
    }
}
#endif
