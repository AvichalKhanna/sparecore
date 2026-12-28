/* mine_zgpu.h: RAM experts computed by the device beside the CPU (MINE_ZGPU=1, lever #1 of
 * 2026-12-11).
 *
 * Decode on this machine is bound by how fast the experts outside VRAM are read: the CPU kernel
 * pulls ~13 GB/s of the RAM's ~21-25. The device can read page-locked RAM in place over PCIe
 * (zero-copy) at the same time, so the two together read more per layer than the CPU alone.
 * Each layer, up to MINE_ZGPU_N (default 2) of the token's experts that are already in the RAM
 * cache (never one on disk, never one a loader is still filling) are held, wrapped as device
 * tensors over their slot's bytes (coli_cuda_tensor_host_view: the slot's GGUF rows are the
 * device's layout), and joined to the tier's group for that layer (qt_zgpu_add). The device
 * computes them with its residents while the CPU computes the rest; qt_take sums them in.
 * mine_zgpu_end releases them once the group is taken (its stream synchronized).
 *
 * Same memory: the slots are the RAM cache's own (page-locked at allocation, qwen36.c's
 * mine_zgpu_pin). Numerics: an expert computed on the device rounds as a resident does, so
 * the text may differ from a CPU-only run the way a larger VRAM tier would make it differ.
 * Only on the per-layer path (qt_issue_mode); the device-routed chain (q36cc_dm, on when cache
 * routing is off) is untouched. Include inside qwen36.c after expert_fetch and the tier. */
#ifndef MINE_ZGPU_H
#define MINE_ZGPU_H

#define MINE_ZG_MAX 8
typedef struct {
    int n;
    Slot *s[MINE_ZG_MAX];
    struct ColiCudaTensor *t[MINE_ZG_MAX][3];
} MineZg;

static long long g_zg_picked, g_zg_view_fail, g_zg_layers;

static int mine_zgpu_n(void) {
    static int n = -1;
    if (n < 0) {
        const char *e = getenv("MINE_ZGPU_N");
        n = e && *e ? atoi(e) : 2;
        if (n < 0) n = 0;
        if (n > MINE_ZG_MAX) n = MINE_ZG_MAX;
    }
    return n;
}

#ifdef COLI_CUDA
static void mine_zgpu_free_views(struct ColiCudaTensor **t) {
    for (int j = 0; j < 3; j++) if (t[j]) { coli_cuda_tensor_free(t[j]); t[j] = NULL; }
}

/* Before qt_issue_mode for one row: pick, hold and offer this layer's RAM experts to the
 * device. Every expert picked is held until mine_zgpu_end, whatever the issue decides. */
static void mine_zgpu_begin(Model *m, int layer, const int *idx, int K, MineZg *z) {
    z->n = 0;
    if (!mine_zgpu_on() || !g_gguf) return;
    const int want = mine_zgpu_n(), dev = qt_zgpu_device();
    if (want < 1 || dev < 0) return;
    const GqExp *x = &m->gqx[layer];
    const int D = q36_eh(&m->c), I = m->c.inter;
    for (int k = 0; k < K && z->n < want; k++) {
        const int eid = idx[k];
        if (eid < 0 || qt_is_resident(layer, eid)) continue;
        Slot *s = NULL;
        pthread_mutex_lock(&g_pilot_mx);
        /* a hit only: an expert a loader is still filling stays on the CPU's path, which waits for it */
        if (!(g_pl_on && pl_busy_locked(layer, eid)) && !(g_mpf_nbusy && mpf_busy_locked(layer, eid))) {
            Slot *h = slot_indexed(m, layer, eid);
            if (h && h->zg_reg && !h->mx && h->gqe) { slot_hold(h); s = h; }
        }
        pthread_mutex_unlock(&g_pilot_mx);
        if (!s) continue;
        const uint8_t *b = gq_slot_file_rows(m, layer, s);   /* the slot's own bytes when it holds the file's rows */
        struct ColiCudaTensor *t[3] = { NULL, NULL, NULL };
        const int ok = b == s->gqe &&
            coli_cuda_tensor_host_view(&t[0], b, 100 + x->tg, D, I, dev) &&
            coli_cuda_tensor_host_view(&t[1], b + x->eb_g, 100 + x->tu, D, I, dev) &&
            coli_cuda_tensor_host_view(&t[2], b + x->eb_g + x->eb_u, 100 + x->td, I, D, dev) &&
            qt_zgpu_add(k, t[0], t[1], t[2]);
        if (!ok) {   /* the CPU's path takes it as before */
            mine_zgpu_free_views(t);
            slot_release(s);
            g_zg_view_fail++;
            continue;
        }
        /* the books expert_fetch keeps for a hit, and the tier's offer the CPU path makes */
        ehit_mark(m, layer, eid);
        pthread_mutex_lock(&g_pilot_mx);
        if (s->mpf) { s->mpf = 0; g_mpf_used++; }
        m->hits++; s->used = ++m->clock;
        pthread_mutex_unlock(&g_pilot_mx);
        tier_offer_slot(m, layer, eid, s);
        z->s[z->n] = s;
        for (int j = 0; j < 3; j++) z->t[z->n][j] = t[j];
        z->n++;
    }
    if (z->n) { g_zg_picked += z->n; g_zg_layers++; }
}

/* After qt_take (the device's stream is synchronized there): the views and the holds go. */
static void mine_zgpu_end(MineZg *z) {
    for (int i = 0; i < z->n; i++) { mine_zgpu_free_views(z->t[i]); slot_release(z->s[i]); }
    z->n = 0;
}
#else
static void mine_zgpu_begin(Model *m, int layer, const int *idx, int K, MineZg *z) { (void)m; (void)layer; (void)idx; (void)K; z->n = 0; }
static void mine_zgpu_end(MineZg *z) { z->n = 0; }
#endif

static void mine_zgpu_report(FILE *f) {
    if (!mine_zgpu_on()) return;
    fprintf(f, "[mine] zgpu: %lld RAM experts offered to the device in %lld layer steps (%.2f each), %llu run there; "
               "%lld slots page-locked, %lld refused, %lld views refused (MINE_ZGPU_N=%d)\n",
            g_zg_picked, g_zg_layers, g_zg_layers ? (double)g_zg_picked / g_zg_layers : 0.0, qt_zgpu_done(),
            g_zg_pinned, g_zg_pin_fail, g_zg_view_fail, mine_zgpu_n());
}

/* serve mode, before each DONE: this answer's share (tools/compare_ui.py reads it) */
static void mine_zgpu_turn_report(FILE *f) {
    static long long last_picked;
    static unsigned long long last_done;
    if (!mine_zgpu_on()) return;
    const unsigned long long done = qt_zgpu_done();
    fprintf(f, "[mine] zgpu turn: %llu RAM experts run on the device, %lld offered, %lld slots page-locked\n",
            done - last_done, g_zg_picked - last_picked, g_zg_pinned);
    last_done = done; last_picked = g_zg_picked;
}

#endif /* MINE_ZGPU_H */
