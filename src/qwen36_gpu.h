/* The Metal side of the Qwen3.6 engine, as the C code sees it.
 *
 * qwen36.c owns the model and the order of operations; qwen36_metal.m owns
 * only Metal objects. Tensors live in shared (unified) memory and stay on the
 * GPU across a whole forward pass: the C code reads them back only where it
 * must (router choices, logits).
 *
 * Operations are encoded into one command batch, in order. q36_gpu_flush()
 * starts the GPU on what was encoded so far; q36_gpu_sync() also waits for
 * it. Nothing written by the GPU is valid on the CPU before a sync, and a
 * tensor the GPU may still read must not be rewritten by the CPU. */
#ifndef QWEN36_GPU_H
#define QWEN36_GPU_H
#include <stddef.h>
#include <stdio.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

typedef struct q36_tensor q36_tensor;
typedef struct q36_map q36_map;

int q36_gpu_init(void);          /* 1 ready, 0 no usable Metal device */
/* Totals since the start: the dispatches encoded, and the GPU's busy time in the batches that completed. */
void q36_gpu_account(uint64_t *dispatches, double *gpu_ms);
/* While on, each dispatch runs in a batch of its own and is timed by kernel (slow: to find where the time goes);
 * the report prints the kernels by their time per token, and starts the counts again. */
void q36_gpu_profile(int on);
void q36_gpu_profile_report(FILE *f, int tokens);
/* Fast kernels for prompt batches and decode sum in another order, so their
 * results differ from the exact ones in the last bits. QWEN36_METAL_EXACT=1 (read
 * by q36_gpu_init) or q36_gpu_set_exact(1) keeps the exact kernels everywhere. */
void q36_gpu_set_exact(int on);
int q36_gpu_is_exact(void);
void q36_gpu_cleanup(void);
const char *q36_gpu_device_name(void);   /* the initialized device's name, "none" before */
/* Without q36_gpu_init: the system's default Metal device ("" when there is none),
 * and whether the kernels compile on it, with nothing else required of the device
 * (tests/test_qwen36_kernels.c on GitHub's Apple Paravirtual device). Single-threaded,
 * like the rest of this layer except q36_tensor_new and q36_tensor_free. */
const char *q36_gpu_default_device_name(void);
int q36_gpu_compile_check(void);

q36_tensor *q36_tensor_new(size_t bytes);    /* zero filled */
q36_tensor *q36_tensor_view(q36_tensor *base, size_t offset, size_t bytes);
void q36_tensor_free(q36_tensor *t);
void *q36_tensor_data(q36_tensor *t);
size_t q36_tensor_bytes(const q36_tensor *t);
q36_tensor *q36_tensor_upload(const void *data, size_t bytes);   /* new + copy */

/* Read-only file mapping (page aligned), seen by the GPU without a copy.
 * Views are served from reusable windows of 64 MiB, and a view larger than that
 * gets a window of its own: the GPU keeps only the windows a batch uses
 * resident, never the whole file. The mapping must outlive the q36_map and all
 * of its views. */
q36_map *q36_map_new(const void *base, size_t bytes);
q36_tensor *q36_map_view(q36_map *m, size_t offset, size_t bytes);
/* A view in a window of its own, of the pages it touches only: for a file whose other bytes the
 * GPU must not hold resident (a GGUF keeps its experts between its dense tensors). */
q36_tensor *q36_map_view_own(q36_map *m, size_t offset, size_t bytes);
void q36_map_free(q36_map *m);

int q36_gpu_flush(void);
int q36_gpu_sync(void);
/* q36_gpu_flush, and q36_gpu_wait_mark(mark) then waits until the GPU has done
 * what was encoded before the mark, while it runs what is encoded after: the
 * CPU can read those results meanwhile. The mark is a ticket (0 on failure);
 * up to four can be waited for in any order. */
int q36_gpu_mark(void);
int q36_gpu_wait_mark(int mark);
/* Between q36_gpu_concurrent(1) and (0) the operations encoded may run at the
 * same time: they must not depend on each other, except across a
 * q36_gpu_barrier(), after which everything encoded before is done. Outside a
 * region every operation sees the results of the ones before it. */
void q36_gpu_concurrent(int on);
void q36_gpu_barrier(void);
/* Between q36_gpu_auto_barriers(1) and (0) the operations go to a concurrent encoder with a barrier before each,
 * so each still sees the ones before it, except inside a q36_gpu_together(1) .. (0) group: the operations of one
 * group (one dispatch each, none reading what another writes) may run at the same time, after all the ones before
 * the group. Outside auto barriers q36_gpu_together does nothing. */
void q36_gpu_auto_barriers(int on);
void q36_gpu_together(int on);
/* q36_gpu_flush, and the GPU time of the batch in ms is added to *ms at the
 * next sync (COLI_TIMERS). */
int q36_gpu_flush_timed(double *ms);
/* Keeps the GPU clocks up for `seconds` from now, 0 stops: the graph renews
 * it during prefill and at every decode step (see q36_keepalive). */
void q36_gpu_keepalive(double seconds);
uint64_t q36_gpu_keepalive_runs(void);   /* keep-alive dispatches completed so far */

/* Shape of one layer's stateful core (rows = tokens in the batch). */
typedef struct {
    int rows, hidden;
    int q_heads, kv_heads, head_dim, q_head_dim, rotary;    /* attention */
    int v_heads, k_heads, k_dim, v_dim, conv_kernel, conv_dim; /* DeltaNet */
    int pos, cap;               /* first position of the batch, KV capacity */
    int snap;                   /* DeltaNet: copy the state after this many rows (0: none) */
    /* DeltaNet as llama.cpp's GGUF files store it: value head h reads key head h % k_heads,
     * not h / (v_heads / k_heads) (tiled), and the A_log weights hold A = -exp(A_log) (a_direct) */
    int tiled, a_direct;
} q36_shape;

/* Dense trunk. plain=0: Qwen gamma (1+w); plain=1: w. */
int q36_rmsnorm(q36_tensor *y, q36_tensor *x, q36_tensor *w, int rows, int dim, float eps, int plain);
int q36_dot_i8(q36_tensor *y, q36_tensor *x, q36_tensor *q, q36_tensor *sc, int rows, int in, int out);
/* One part of every head of a projection, in a fast prompt batch: output o
 * takes weight row (o / group) * stride + o % group, group a multiple of 32
 * (the query halves of heads that hold a query and a gate: group = head size,
 * stride = twice that). The matrix kernel only: 0, with nothing encoded, in
 * exact mode, for 8 rows or fewer, or for shapes it does not take. */
int q36_dot_i8_heads(q36_tensor *y, q36_tensor *x, q36_tensor *q, q36_tensor *sc, int rows, int in, int out, int group,
                     int stride);
/* The first out columns of a fast prompt product, into rows ldy wide: the CPU
 * computes the others. The matrix kernel only, 0 with nothing encoded where it
 * does not apply, as q36_dot_i8_heads. */
int q36_dot_i8_cols(q36_tensor *y, int ldy, q36_tensor *x, q36_tensor *q, q36_tensor *sc, int rows, int in, int out);
int q36_gate(q36_tensor *y, q36_tensor *x, q36_tensor *z, int n, int silu);
int q36_add(q36_tensor *y, q36_tensor *x, q36_tensor *r, int n);
/* Decode's attention inputs in one dispatch (fast mode, one row, heads of 128 rotated whole): q36_attn_split, the
 * heads' norms (qn, kn: NULL for none), q36_attn_rope (rot: NULL for none) and q36_attn_kv. 0 with nothing encoded
 * where it does not apply. */
int q36_attn_prep(q36_tensor *query, q36_tensor *gate, q36_tensor *key, q36_tensor *kc, q36_tensor *vc, q36_tensor *q,
                  q36_tensor *k, q36_tensor *v, q36_tensor *qn, q36_tensor *kn, q36_tensor *rot, float eps,
                  const q36_shape *s);
/* Decode's merged steps (fast mode, up to Q36_ROW_ROWS rows; 0 with nothing encoded where they do not apply):
 * sum = x + r and y = rmsnorm(sum) * (1 + w), the bits of q36_add then q36_rmsnorm; */
int q36_add_rmsnorm(q36_tensor *sum, q36_tensor *y, q36_tensor *x, q36_tensor *r, q36_tensor *w, int rows, int dim,
                    float eps);

/* Gated DeltaNet. ring: conv history; state: high then low plane, or the
 * high plane only where q36_dn_high_only: fast mode, and a shape its kernels
 * take (the exact kernels need the low plane). */
int q36_dn_high_only(const q36_shape *s);
int q36_dn_aux(q36_tensor *decay, q36_tensor *beta, q36_tensor *x, q36_tensor *a, q36_tensor *b,
               q36_tensor *alog, q36_tensor *dt, const q36_shape *s);
/* With s->snap, conv and delta also write the conv history and the state as
 * they are after that many rows into snap (same layout as ring and state). */
int q36_dn_conv(q36_tensor *y, q36_tensor *ring, q36_tensor *x, q36_tensor *w, q36_tensor *snap,
                const q36_shape *s);
int q36_dn_l2(q36_tensor *y, q36_tensor *x, const q36_shape *s);
int q36_dn_delta(q36_tensor *out, q36_tensor *state, q36_tensor *qk, q36_tensor *conv,
                 q36_tensor *decay, q36_tensor *beta, q36_tensor *snap, const q36_shape *s);

/* Gated attention. rot: rows x rotary/2 (cos, sin) pairs. */
int q36_attn_split(q36_tensor *query, q36_tensor *gate, q36_tensor *key, q36_tensor *q, q36_tensor *k,
                   const q36_shape *s);
int q36_attn_rope(q36_tensor *x, q36_tensor *rot, int heads, const q36_shape *s);
/* The KV cache holds floats, or halves (2 bytes) where q36_kv_half: fast mode
 * and a shape the fast attention kernels take for every batch (eight query
 * heads per KV head). The kernels tell the two apart by the cache's size. */
int q36_kv_half(const q36_shape *s);
int q36_attn_kv(q36_tensor *kc, q36_tensor *vc, q36_tensor *k, q36_tensor *v, const q36_shape *s);
/* scores: scratch of min(rows, Q36_ATTN_CHUNK) * q_heads * cap floats, then as
 * many rows times q_heads times ceil(cap / 32) floats (at least Q36_ATTN_CHUNK *
 * q_heads), or 3 * q_heads * cap for one row, then Q36_ATTN_CHUNK * q_heads. Exact
 * decode runs three parallel steps with the same result. Fast GQA decode can
 * use matrix QK/PV and parallel reductions when geometry and scratch fit
 * (q_heads * (cap + ceil((pos + 1) / 256) * head_dim) floats); it is the only
 * decode a half cache takes, so with less scratch q36_attn returns 0 there;
 * prompt rows run Q36_ATTN_CHUNK at a time on the matrix units, as matrices of
 * 32 query vectors where a KV head serves eight query heads. These fast paths
 * change the sum order. NULL keeps one SIMD group per row and head (float
 * caches only). */
#define Q36_ATTN_CHUNK 64
int q36_attn(q36_tensor *out, q36_tensor *q, q36_tensor *kc, q36_tensor *vc, q36_tensor *scores, const q36_shape *s);
/* Decode's attention of one row in one pass (fast mode, a KV head for every eight query heads, head_dim a multiple of
 * 32 up to 256), with a second dispatch past 128 positions that adds up the parts, ceil((pos + 1) / 128) *
 * q_heads * (head_dim + 2) floats of scratch. Not q36_attn's order of additions. 0, with nothing encoded, for
 * another shape. */
int q36_attn_decode(q36_tensor *out, q36_tensor *q, q36_tensor *kc, q36_tensor *vc, q36_tensor *scratch,
                    const q36_shape *s);

/* MoE. ids are int32. A NULL shared gate weight means a factor of 1. */
/* Router projections are ordered in exact mode; fast mode uses the dense
 * vector/matrix kernels. Softmax and top-k rules are the same in both modes. */
int q36_router_dot(q36_tensor *y, q36_tensor *x, q36_tensor *q, q36_tensor *sc, int rows, int in, int out);
/* Decode: two routers of one row each (the layer's and the next layer's guess) in one dispatch, as two calls of
 * q36_router_dot would compute them. */
int q36_router_dot2(q36_tensor *y, q36_tensor *x, q36_tensor *q, q36_tensor *sc,
                    q36_tensor *y2, q36_tensor *x2, q36_tensor *q2, q36_tensor *sc2, int in, int out);
/* Shared projections use router_dot in exact mode and q36_dot_i8's fast
 * vector or matrix kernels otherwise. */
int q36_shared_dot(q36_tensor *y, q36_tensor *x, q36_tensor *q, q36_tensor *sc, int rows, int in, int out);
/* softmax(logits + bias) per row; logits keeps the sum (bias added in place). */
int q36_router_softmax(q36_tensor *prob, q36_tensor *logits, q36_tensor *bias, int rows, int experts);
/* With fewer eligible experts than topk (a NaN, or the groups), the missing
 * entries get id -1 and weight -1e30, and the others are not renormalized: the
 * caller decides (the CPU engine degrades instead). */
int q36_router_select(q36_tensor *ids, q36_tensor *weights, q36_tensor *prob, int rows, int experts,
                      int topk, int groups, int topk_groups);
int q36_silu_mul(q36_tensor *h, q36_tensor *g, q36_tensor *u, int n);
int q36_shared_gate(q36_tensor *gate, q36_tensor *x, q36_tensor *w, int rows, int hidden);
int q36_scale_rows(q36_tensor *x, q36_tensor *s, int rows, int hidden);
/* shared[row] *= sigmoid(x[row] . w), the sum in parallel (not q36_shared_gate's order); and q36_router_softmax then
 * q36_router_select without groups, their bits, in one dispatch each (see q36_add_rmsnorm). */
int q36_shared_gate_scale(q36_tensor *shared, q36_tensor *x, q36_tensor *w, int rows, int hidden);
int q36_router_pick(q36_tensor *ids, q36_tensor *weights, q36_tensor *prob, q36_tensor *logits, q36_tensor *bias,
                    int rows, int experts, int topk);
/* One row's router in one dispatch (fast mode): logits = w x for a float router w (experts rows of `in`), as
 * q36_dot_f32 with QWEN36_ROUTER4 computes them, then q36_router_pick. 0, with nothing encoded, for another shape. */
int q36_router_one(q36_tensor *ids, q36_tensor *weights, q36_tensor *prob, q36_tensor *logits, q36_tensor *bias,
                   q36_tensor *x, q36_tensor *w, int in, int experts, int topk);

/* Routed experts, by expert: hidden and inter multiples of 64, topk at most 8
 * (other shapes are refused). A slot holds planar int4 gate|up|down and, from
 * byte `scales`, their float scales. The uint32 entries pairs[first..first+n)
 * each name a slot (bits 28..30) and a choice row*topk+k (bits 0..27).
 * h: rows*topk x inter, y: rows*topk x hidden. expert_sum then writes, per
 * row, residual + sum_k weight_k * y_k + shared, k in the router's order. */
int q36_expert_gate_up(q36_tensor *h, q36_tensor *x, q36_tensor *pairs, int first, int n,
                       q36_tensor *const slots[8], int rows, int hidden, int inter, int topk, size_t scales);
int q36_expert_down(q36_tensor *y, q36_tensor *h, q36_tensor *pairs, int first, int n,
                    q36_tensor *const slots[8], int rows, int hidden, int inter, int topk, size_t scales);
int q36_expert_sum(q36_tensor *out, q36_tensor *y, q36_tensor *weights, q36_tensor *shared,
                   q36_tensor *residual, int rows, int hidden, int topk);
/* q36_expert_sum, then normal = rmsnorm(out) * (1 + w) as q36_rmsnorm computes it for up to 8 rows, in one dispatch
 * (fast mode, hidden % 4 == 0). 0, with nothing encoded, for another shape. */
int q36_expert_sum_norm(q36_tensor *out, q36_tensor *normal, q36_tensor *y, q36_tensor *weights, q36_tensor *shared,
                        q36_tensor *residual, q36_tensor *w, int rows, int hidden, int topk, float eps);

/* GGUF matrices: the file's ggml blocks, read as they are (no second quantization). Rows of
 * Q8_0, Q2_K to Q6_K, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_NL or IQ4_XS blocks (ggml_quants.h's type ids); the bytes of a row
 * of n weights, 0 for another type or a partial block. */
uint64_t q36_gq_row_bytes(int type, int n);
/* y[r][o] = scale * sum_i w[o][i] * x[r][i], w out rows of `in` weights (scale: an ".scale"
 * companion, else 1). Exact mode: a thread per output with the CPU's exact-mode sums
 * (gq_matmul_f32: each product rounded, added in input order), so its bits. Fast mode, up to 8
 * rows: a row of weights on up to 32 lanes of a SIMD group spread over its blocks as llama.cpp's
 * matrix-vector kernels spread them, the scales applied to the integer sums (a row's bits do
 * not depend on the batch); more rows on the matrix units, each lane decoding its own weights.
 * 0, with nothing encoded, for a type or shape it does not take. */
int q36_dot_gq(q36_tensor *y, q36_tensor *x, q36_tensor *w, int type, float scale, int rows, int in, int out);
/* The decoded weights of `rows` rows, gq_dequant_row's bits (the decoders' test). */
int q36_gq_dequant(q36_tensor *y, q36_tensor *w, int type, int rows, int in);
/* y[r][o] = sum_i w[o][i] * x[r][i] for a float matrix (a GGUF's F32 router), with the CPU's
 * arithmetic (matmul_f32.h's dot_f32_lanes) in both modes. */
int q36_dot_f32(q36_tensor *y, q36_tensor *x, q36_tensor *w, int rows, int in, int out);
/* y[m] = scale[m] * w[m] x for n = 2 or 3 GGUF matrices of one row of x (in a multiple of 256), in one dispatch with
 * the four-row decode kernels: q36_dot_gq's sums for one row there. 0, with nothing encoded, for a type or shape
 * they do not take. */
int q36_dot_gq3(q36_tensor *const y[3], q36_tensor *x, q36_tensor *const w[3], const int type[3], const float scale[3],
                int in, const int out[3], int n);
/* A GGUF layer's routed experts, bound and paired as for q36_expert_gate_up and q36_expert_down. A
 * slot holds gate (inter rows of hidden), up (the same) and down (hidden rows of inter) as the
 * file's rows, of the types of the layer's three tensors; sg, su and sd are the slots' ".scale"
 * factors (1 without), by slot. Exact mode: a thread per output with the CPU's exact-mode sums.
 * Fast mode: the rows as q36_dot_gq's (a pair's bits do not depend on the others), and prompt
 * batches on the matrix units as q36_expert_gate_up's and q36_expert_down's tiles. */
typedef struct { int gate, up, down; float sg[8], su[8], sd[8]; } q36_gq_experts;
int q36_expert_gate_up_gq(q36_tensor *h, q36_tensor *x, q36_tensor *pairs, int first, int n,
                          q36_tensor *const slots[8], int rows, int hidden, int inter, int topk,
                          const q36_gq_experts *t);
int q36_expert_down_gq(q36_tensor *y, q36_tensor *h, q36_tensor *pairs, int first, int n,
                       q36_tensor *const slots[8], int rows, int hidden, int inter, int topk,
                       const q36_gq_experts *t);
/* Every expert of the layer in memory: experts holds `count` of them, expert e at e * stride (a packed GGUF's slots:
 * gate | up | down as above), and choice c of [first, first + n) computes expert ids[c] (int32, as
 * q36_router_select writes them on the GPU; outside [0, count) it writes zeros). No pairs, so the CPU need not see
 * the router's choice: decode runs a token's layers with no wait between them. Fast mode only (0 in exact mode, with
 * nothing encoded); t's factors of slot 0 apply to every expert. A choice gets the bits q36_expert_*_gq give a pair
 * of that expert in fast mode, up to 8 rows. */
int q36_expert_gate_up_gq_ids(q36_tensor *h, q36_tensor *x, q36_tensor *ids, int first, int n, q36_tensor *experts,
                              uint64_t stride, int count, int rows, int hidden, int inter, int topk,
                              const q36_gq_experts *t);
int q36_expert_down_gq_ids(q36_tensor *y, q36_tensor *h, q36_tensor *ids, int first, int n, q36_tensor *experts,
                           uint64_t stride, int count, int rows, int hidden, int inter, int topk,
                           const q36_gq_experts *t);

#ifdef __cplusplus
}
#endif
#endif
