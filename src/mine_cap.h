/* mine_cap.h: the RAM expert cache sized while the engine runs (MINE_AUTOCAP, on when the cache
 * size is automatic: argv[1] 0 or absent, GGUF experts).
 *
 * colibri sizes the cache once, at load, from 88% of the RAM free at that moment. On a machine
 * whose other programs come and go that is a guess: on this laptop (5.9 GB) the same command
 * got 1.95 or 3.4 GB "available" at start depending on what else ran, while the speed came from
 * the slots a layer holds (Qwen3-30B-A3B, packed, 64 tokens: 16 -> 4.96, 24 -> 6.06 tok/s) right
 * up to the point where Windows began paging the cache out (28: 5.3, 32: 2.3).
 *
 * Measured: while the cache fits, Windows keeps ~430-460 MB available; at the paging point it
 * dips to ~240 MB. So once a token: the cache grows by one slot a layer while more than
 * keep + one step + a margin is available and the layers have filled what they have, and gives
 * one slot a layer back when less than keep - 0.15 GB is. keep: MINE_CAP_KEEP_MB (450).
 *
 * Shrinking frees real memory: under g_pilot_mx a layer's least recently used expert is dropped
 * and its last slot moved into the hole, so slots[0..n) stay dense. A slot is moved or dropped
 * only when it holds a finished expert (eid >= 0) nobody computes from (busy 0): a slot being
 * loaded (eid -1, the loader writes it outside the lock) or held is left, and the layer tries
 * again on the next token. The slot arrays are allocated for every expert up front (bookkeeping,
 * a few KB a layer); a slot's weights are allocated when it is first filled, as before. */
#ifndef MINE_CAP_H
#define MINE_CAP_H

static struct {
    int start, min_cap, max_cap, lo, hi, grows, shrinks, tokens, cool, low_run;
    double keep, min_avail, step_gb;
    int layered, moves, lcap_lo, lcap_hi; unsigned last[512]; double score[512];   /* MINE_CAP_LAYERS */
} g_mcap = { .min_avail = 1e9 };

static void mine_cap_free_slot(Slot *s) {   /* the weights a slot holds, as the teardown frees them */
    slot_gqe_free(s);
    free(s->t8); free(s->t8s); free(s->g); free(s->pw); free(s->gs);
    slot_free_i4(s);
    memset(s, 0, sizeof *s);
}

/* layer's cache down to its cap; 1 when done, 0 when a slot in the way is busy or loading.
 * Caller holds g_pilot_mx. */
static int mine_cap_shrink_layer(Model *m, int layer) {
    LCache *lc = &m->cache[layer];
    while (lc->n > lc->cap) {
        const int t = lc->n - 1;
        Slot *ts = &lc->slots[t];
        if (ts->eid < 0 || slot_busy(ts)) return 0;
        const int v = slot_victim(lc, layer, 1);
        if (v < 0) return 0;
        if (v != t) {
            Slot *vs = &lc->slots[v];
            cache_unindex(m, layer, vs);
            mine_cap_free_slot(vs);
            *vs = *ts;                                   /* the tail's expert into the hole */
            if (lc->slot_by_expert && vs->eid >= 0 && lc->slot_by_expert[vs->eid] == t)
                lc->slot_by_expert[vs->eid] = v;
            memset(ts, 0, sizeof *ts);
        } else {
            cache_unindex(m, layer, ts);
            mine_cap_free_slot(ts);
        }
        lc->n--;
    }
    return 1;
}

/* once a token, between steps */
static void mine_cap_tune(Model *m) {
    if (!g_mine_cap_max) return;   /* set where the caches are allocated (qwen36.c) */
    const Cfg *c = &m->c;
    if (!g_mcap.tokens++) {
        g_mcap.max_cap = g_mine_cap_max; g_mcap.start = g_mine_cap_start;
        g_mcap.min_cap = c->topk > 1 ? c->topk : 1;
        const char *e = getenv("MINE_CAP_KEEP_MB");
        g_mcap.keep = (e && *e ? atof(e) : 450.0) / 1000.0;
        int layers = 0; for (int i = 0; i < c->n_layers; i++) layers += m->cache[i].slots != NULL;
        g_mcap.step_gb = (double)layers * (double)mine_zc_cap(m) / 1e9;
        e = getenv("MINE_CAP_LAYERS");
        g_mcap.layered = e && *e == '1';
    }
    /* MINE_CAP_LAYERS=1: each layer's demand misses since the last token, decayed (half-life ~7
     * tokens): where a slot is taken from and given to */
    for (int i = 0; i < c->n_layers && i < 512; i++) {
        const unsigned now = g_mine_lmiss[i];
        g_mcap.score[i] = 0.9 * g_mcap.score[i] + (double)(now - g_mcap.last[i]);
        g_mcap.last[i] = now;
    }
    const double avail = mem_available_gb();
    if (avail < g_mcap.min_avail) g_mcap.min_avail = avail;
    int cap = 0, layers = 0, full = 0, pending = 0, total = 0;
    for (int i = 0; i < c->n_layers; i++) {
        const LCache *lc = &m->cache[i];
        if (!lc->slots) continue;
        layers++; total += lc->cap;
        full += lc->n >= lc->cap;
        pending += lc->n > lc->cap;
    }
    if (layers) cap = (total + layers / 2) / layers;   /* the layers' mean: they differ under MINE_CAP_LAYERS */
    if (!layers) return;
    if (g_mcap.cool > 0) g_mcap.cool--;
    int want = cap;
    g_mcap.low_run = avail < g_mcap.keep - 0.15 ? g_mcap.low_run + 1 : 0;   /* three tokens running: not a passing dip */
    if (g_mine_cap_fixed) ;   /* MINE_AUTOCAP=0 MINE_CAP_LAYERS=1: the total stays as it was at load */
    else if (g_mcap.low_run >= 3 && cap > g_mcap.min_cap) { g_mcap.low_run = 0; want = cap - 1; g_mcap.cool = 16; g_mcap.shrinks++; }
    else if (!g_mcap.cool && !pending && avail > g_mcap.keep + g_mcap.step_gb + 0.10 &&
             full * 10 >= layers * 9 && cap < g_mcap.max_cap) { want = cap + 1; g_mcap.grows++; }
    /* a slot from the layer that misses least to the one that misses most, every 8 tokens, while
     * the busiest misses clearly more (MINE_CAP_LAYERS=1); bounds: top-k and twice the mean */
    int give = -1, take = -1;
    if (g_mcap.layered && want == cap && !pending && g_mcap.tokens % 8 == 0) {
        for (int i = 0; i < c->n_layers && i < 512; i++) {
            const LCache *lc = &m->cache[i];
            if (!lc->slots) continue;
            if (lc->cap > g_mcap.min_cap && (give < 0 || g_mcap.score[i] < g_mcap.score[give])) give = i;
            if (lc->cap < 2 * cap && lc->cap < g_mcap.max_cap && lc->n >= lc->cap &&
                (take < 0 || g_mcap.score[i] > g_mcap.score[take])) take = i;
        }
        if (give < 0 || take < 0 || give == take || g_mcap.score[take] < 2.0 * g_mcap.score[give] + 4.0) give = take = -1;
    }
    if (want == cap && !pending && give < 0) return;
    const int delta = want - cap;
    pthread_mutex_lock(&g_pilot_mx);
    for (int i = 0; i < c->n_layers; i++) {
        LCache *lc = &m->cache[i];
        if (!lc->slots) continue;
        int nc = lc->cap + delta;
        if (i == give) nc--;
        if (i == take) nc++;
        if (nc < g_mcap.min_cap) nc = g_mcap.min_cap;
        if (nc > g_mcap.max_cap) nc = g_mcap.max_cap;
        lc->cap = nc;
        if (lc->n > lc->cap) mine_cap_shrink_layer(m, i);
    }
    pthread_mutex_unlock(&g_pilot_mx);
    if (give >= 0) { g_mcap.moves++; g_mcap.score[take] *= 0.5; }
    g_mcap.lcap_lo = 1 << 30; g_mcap.lcap_hi = 0;
    for (int i = 0; i < c->n_layers; i++) {
        const LCache *lc = &m->cache[i];
        if (!lc->slots) continue;
        if (lc->cap < g_mcap.lcap_lo) g_mcap.lcap_lo = lc->cap;
        if (lc->cap > g_mcap.lcap_hi) g_mcap.lcap_hi = lc->cap;
    }
    if (want < g_mcap.lo || !g_mcap.lo) g_mcap.lo = want;
    if (want > g_mcap.hi) g_mcap.hi = want;
}

static void mine_cap_report(FILE *f) {
    if (!g_mcap.max_cap || !g_mcap.tokens) return;
    fprintf(f, "[mine] autocap: %d slots/layer at load, range %d-%d over the run, %d grows, %d shrinks, "
               "available RAM low %.2f GB (keep %.2f GB, step %.2f GB; MINE_AUTOCAP=0: fixed)\n",
            g_mcap.start, g_mcap.lo ? g_mcap.lo : g_mcap.start, g_mcap.hi > g_mcap.start ? g_mcap.hi : g_mcap.start,
            g_mcap.grows, g_mcap.shrinks, g_mcap.min_avail, g_mcap.keep, g_mcap.step_gb);
    if (g_mcap.layered)
        fprintf(f, "[mine] autocap per layer (MINE_CAP_LAYERS=1): %d slot moves, layers now hold %d-%d slots\n",
                g_mcap.moves, g_mcap.lcap_hi ? g_mcap.lcap_lo : g_mcap.start, g_mcap.lcap_hi ? g_mcap.lcap_hi : g_mcap.start);
}

#endif /* MINE_CAP_H */
