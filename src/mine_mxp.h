/* mine_mxp.h: cold experts at a lower bit width, one read each (levers 1 and 5).
 *
 * MINE_MXP=<file.mxp> (tools/mxp/mxp_repack.c; off when unset). An expert the file holds is
 * loaded into its RAM slot from its record, at the file's lower-bit types, with one unbuffered
 * read of fewer bytes than the GGUF's three slices. The slot then carries its own types
 * (Slot.mx = 1) and every CPU kernel takes them from the slot's view, not from the layer.
 *
 * What never sees the low-bit form:
 *  - the GPU tiers. A device copy is made from gq_slot_file_rows, which, for an mx slot, reads
 *    the expert's original rows from the GGUF (mine_mxp_file_rows). An expert promoted to VRAM
 *    because it turned hot is promoted at full precision.
 *  - the CUDA tier's warm start: its loads run with mine_mxp_thread_off set.
 * The Vulkan tier's int8 copy (gq_slot_i8) is made from the slot at the slot's own types.
 *
 * A layer takes records in the form it holds its experts: interleaved by 16 where the engine
 * interleaves them (gguf_expert_ilv), the file's rows where it keeps them (with the CUDA tier,
 * gguf_hold_file_rows), provided every record type has the kernels that form needs (gq_r16_of,
 * gq_int_ok); otherwise that layer keeps the GGUF's experts. The first load checks and reports
 * this once. In the file-rows form the CPU path (moe_gq_decode, moe_gq_run) takes each slot's
 * types from its view; a slot type without gq_rows_f8 (Q2_K) runs row by row.
 *
 * Lossy: kept only if Phase 7's gate passes with it.
 * Include in qwen36.c before load_expert_merged (needs Model, GqExp, Slot, g_gg, mine_aio).
 */
#ifndef MINE_MXP_H
#define MINE_MXP_H
#include "mine_mxp_format.h"

typedef struct {
    int state;                         /* 0 unresolved, 1 on, 2 off */
    MineAio f;
    MxpHeader h;
    int32_t *rec;                      /* [n_layer * n_expert] */
    uint8_t layer_on[MXP_MAX_LAYERS];
    int ht[MXP_MAX_LAYERS][3];         /* held types in the slot, per layer */
    int64_t ho[MXP_MAX_LAYERS][3];     /* their offsets in the slot */
    volatile int64_t loads, bytes, wait_ns, device_rereads;
} MineMxp;

static MineMxp g_mxp;
static pthread_mutex_t g_mxp_mx = PTHREAD_MUTEX_INITIALIZER;
static _Thread_local int mine_mxp_thread_off;   /* set around loads whose slot goes to a device */

static int mine_mxp__read(uint64_t off, uint32_t len, void *dst) {
    MineAioReq r; memset(&r, 0, sizeof r);
    r.off = off; r.len = len; r.dst = dst;
    if (mine_aio_submit(&g_mxp.f, &r)) return -1;
    if (mine_aio_wait(&g_mxp.f, &r)) return -1;
    return r.got == len ? 0 : -1;
}

static int mine_mxp__open(Model *m) {
    const char *path = getenv("MINE_MXP");
    if (!path || !*path) return 0;
    const Cfg *c = &m->c;
    const int D = q36_eh(c), I = c->inter, L = c->n_layers, E = c->n_experts;
    if (mine_aio_open(&g_mxp.f, path)) { fprintf(stderr, "[mine] mxp: cannot open %s: off\n", path); return 0; }
    uint8_t *page = (uint8_t *)mine_aio_alloc(MXP_ALIGN);
    if (!page || mine_mxp__read(0, MXP_ALIGN, page)) { fprintf(stderr, "[mine] mxp: cannot read the header: off\n"); goto fail; }
    memcpy(&g_mxp.h, page, sizeof g_mxp.h);
    mine_aio_free(page); page = NULL;
    const MxpHeader *h = &g_mxp.h;
    if (h->magic != MXP_MAGIC || h->version != MXP_VERSION || h->n_layer != L || h->n_expert != E ||
        h->d_model != D || h->d_ff != I || h->rec_bytes % MXP_ALIGN || h->rec_base % MXP_ALIGN) {
        fprintf(stderr, "[mine] mxp: %s does not match this model (layers %d/%d, experts %d/%d, D %d/%d, I %d/%d): off\n",
                path, h->n_layer, L, h->n_expert, E, h->d_model, D, h->d_ff, I);
        goto fail;
    }
    if ((int64_t)(h->bytes[0] + h->bytes[1] + h->bytes[2]) > m->gqe_max) {
        fprintf(stderr, "[mine] mxp: a record is larger than a slot: off\n"); goto fail;
    }
    const uint64_t ib = (uint64_t)L * E * sizeof(int32_t), ib_al = h->rec_base - MXP_ALIGN;
    if (ib_al < ib || ib_al > 0x7fffffffu) { fprintf(stderr, "[mine] mxp: bad index size: off\n"); goto fail; }
    uint8_t *ix = (uint8_t *)mine_aio_alloc((size_t)ib_al);
    if (!ix || mine_mxp__read(MXP_ALIGN, (uint32_t)ib_al, ix)) { mine_aio_free(ix); fprintf(stderr, "[mine] mxp: cannot read the index: off\n"); goto fail; }
    g_mxp.rec = (int32_t *)malloc((size_t)ib);
    if (!g_mxp.rec) { mine_aio_free(ix); goto fail; }
    memcpy(g_mxp.rec, ix, (size_t)ib);
    mine_aio_free(ix);

    const int rows[3] = { I, I, D }, cols[3] = { D, D, I };
    int on = 0, n_rec_on = 0;
    for (int l = 0; l < L; l++) {
        const GqExp *x = &m->gqx[l];
        const int ft[3] = { x->tg, x->tu, x->td }, lh[3] = { x->hg, x->hu, x->hd };
        /* an interleaved layer, or one holding the file's rows (the CUDA tier's: gguf_hold_file_rows);
         * either way the record's types must have the kernels the held form needs (checked below) */
        int ok = 1;
        int64_t at = 0;
        for (int k = 0; k < 3 && ok; k++) {
            const int t = h->type[k];
            if (gq_row_bytes(t, cols[k]) < 0 || (uint64_t)(gq_row_bytes(t, cols[k]) * rows[k]) != h->bytes[k]) { ok = 0; break; }
            /* interleave a matrix where the layer interleaves it; keep file rows where it keeps them */
            const int held = lh[k] != ft[k] ? gq_r16_of(t) : t;
            if (held < 0 || !gq_int_ok(held, cols[k]) || (held != t && rows[k] % 16)) { ok = 0; break; }
            g_mxp.ht[l][k] = held; g_mxp.ho[l][k] = at;
            at += gq_row_bytes(held, cols[k]) * rows[k];
        }
        if (ok && at > m->gqe_max) ok = 0;
        g_mxp.layer_on[l] = (uint8_t)ok;
        on += ok;
        if (ok) for (int e = 0; e < E; e++) n_rec_on += g_mxp.rec[(int64_t)l * E + e] >= 0;
    }
    if (!on) { fprintf(stderr, "[mine] mxp: no layer can take the file's types (%s/%s/%s): off\n",
                       gq_type_name(h->type[0]), gq_type_name(h->type[1]), gq_type_name(h->type[2])); goto fail; }
    fprintf(stderr, "[mine] mxp: %s, %d experts at %s/%s/%s, %llu B a record, %d of %d layers (lossy)\n",
            path, n_rec_on, gq_type_name(h->type[0]), gq_type_name(h->type[1]), gq_type_name(h->type[2]),
            (unsigned long long)h->rec_bytes, on, L);
    return 1;
fail:
    if (page) mine_aio_free(page);
    free(g_mxp.rec); g_mxp.rec = NULL;
    mine_aio_close(&g_mxp.f);
    return 0;
}

static int mine_mxp_ready(Model *m) {
    int st = __atomic_load_n(&g_mxp.state, __ATOMIC_ACQUIRE);
    if (st) return st == 1;
    pthread_mutex_lock(&g_mxp_mx);
    if (!g_mxp.state) __atomic_store_n(&g_mxp.state, mine_mxp__open(m) ? 1 : 2, __ATOMIC_RELEASE);
    st = g_mxp.state;
    pthread_mutex_unlock(&g_mxp_mx);
    return st == 1;
}

/* Load (layer, eid) into s from its record. 1 if loaded (s->mx set), 0 if the caller should load
 * the GGUF's expert (no file, not in it, a layer that cannot take it, or a device-bound load). */
static int mine_mxp_load(Model *m, int layer, int eid, Slot *s) {
    if (mine_mxp_thread_off || !mine_mxp_ready(m) || layer < 0 || layer >= g_mxp.h.n_layer || !g_mxp.layer_on[layer])
        return 0;
    const int32_t r = g_mxp.rec[(int64_t)layer * g_mxp.h.n_expert + eid];
    if (r < 0) return 0;
    static _Thread_local uint8_t *stage;
    static _Thread_local size_t cap;
    const MxpHeader *h = &g_mxp.h;
    if (cap < h->rec_bytes) {
        mine_aio_free(stage);
        stage = (uint8_t *)mine_aio_alloc((size_t)h->rec_bytes);
        cap = stage ? (size_t)h->rec_bytes : 0;
        if (!stage) { fprintf(stderr, "[mine] mxp: out of memory for staging\n"); exit(1); }
    }
    const int64_t t0 = mine_q36__now_ns();
    if (mine_mxp__read(h->rec_base + (uint64_t)r * h->rec_bytes, (uint32_t)h->rec_bytes, stage)) {
        fprintf(stderr, "[mine] mxp: reading layer %d expert %d failed\n", layer, eid); exit(1);
    }
    __atomic_add_fetch(&g_mxp.wait_ns, mine_q36__now_ns() - t0, __ATOMIC_RELAXED);
    __atomic_add_fetch(&g_mxp.loads, 1, __ATOMIC_RELAXED);
    __atomic_add_fetch(&g_mxp.bytes, (int64_t)h->rec_bytes, __ATOMIC_RELAXED);

    const int D = q36_eh(&m->c), I = m->c.inter;
    const int rows[3] = { I, I, D }, cols[3] = { D, D, I };
    const int64_t fo[3] = { 0, (int64_t)h->bytes[0], (int64_t)(h->bytes[0] + h->bytes[1]) };
    const int *ht = g_mxp.ht[layer]; const int64_t *ho = g_mxp.ho[layer];
    int ng[3];
    for (int k = 0; k < 3; k++) {
        ng[k] = ht[k] != h->type[k] ? rows[k] / 16 : 0;
        if (!ng[k]) memcpy(s->gqe + ho[k], stage + fo[k], (size_t)h->bytes[k]);
    }
    #pragma omp parallel for schedule(static) if (!omp_in_parallel() && !tl_loader_thread)
    for (int j = 0; j < ng[0] + ng[1] + ng[2]; j++) {
        const int k = j < ng[0] ? 0 : j < ng[0] + ng[1] ? 1 : 2, g = j - (k > 0 ? ng[0] : 0) - (k > 1 ? ng[1] : 0);
        const int64_t fr = gq_row_bytes(h->type[k], cols[k]), hr = gq_row_bytes(ht[k], cols[k]);
        gq_r16_pack(ht[k], s->gqe + ho[k] + (int64_t)g * 16 * hr, stage + fo[k] + (int64_t)g * 16 * fr, 16, cols[k]);
    }
    s->mx = 1;
    s->is_int4 = 0;
    return 1;
}

/* The held types and offsets of what slot s holds for layer. */
static inline void mine_slot_types(const Model *m, int layer, const Slot *s, int ht[3], int64_t ho[3]) {
    if (s->mx) {
        for (int k = 0; k < 3; k++) { ht[k] = g_mxp.ht[layer][k]; ho[k] = g_mxp.ho[layer][k]; }
        return;
    }
    const GqExp *x = &m->gqx[layer];
    ht[0] = x->hg; ht[1] = x->hu; ht[2] = x->hd;
    ho[0] = 0; ho[1] = x->hb_g; ho[2] = x->hb_g + x->hb_u;
}

/* An mx slot's expert as the GGUF has it (gate | up | down at 0, eb_g, eb_g + eb_u), read into b:
 * what a device tier copies, so VRAM always holds the full-precision expert. */
static void mine_mxp_file_rows(Model *m, int layer, int eid, uint8_t *b) {
    const GqExp *x = &m->gqx[layer];
    int bad;
    if (x->packed) bad = gguf_read(&g_gg, x->packed, b, (int64_t)eid * x->stride, x->eb_g + x->eb_u + x->eb_d);
    else bad = gguf_read(&g_gg, x->g, b, (int64_t)eid * x->eb_g, x->eb_g) ||
               gguf_read(&g_gg, x->u, b + x->eb_g, (int64_t)eid * x->eb_u, x->eb_u) ||
               gguf_read(&g_gg, x->d, b + x->eb_g + x->eb_u, (int64_t)eid * x->eb_d, x->eb_d);
    if (bad) { fprintf(stderr, "[mine] mxp: re-reading layer %d expert %d for a device failed\n", layer, eid); exit(1); }
    __atomic_add_fetch(&g_mxp.device_rereads, 1, __ATOMIC_RELAXED);
}

static void mine_mxp_report(FILE *f) {
    if (g_mxp.state != 1) return;
    fprintf(f, "[mine] mxp: %lld low-bit loads, %.1f MB, %.1f ms waiting; %lld re-read at full precision for a device\n",
            (long long)g_mxp.loads, g_mxp.bytes / 1e6, g_mxp.wait_ns / 1e6, (long long)g_mxp.device_rereads);
}

#endif /* MINE_MXP_H */
