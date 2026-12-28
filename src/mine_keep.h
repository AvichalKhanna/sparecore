/* mine_keep.h: which experts stay in the RAM cache (MINE_EVICT, off: colibri's LRU).
 *
 * MINE_EVICT=want: LRU, but the experts of the step under way are not given up for one another. LRU
 * alone evicts them: a layer's misses are read while its hits still carry last token's clock, so the
 * first miss can throw out an expert the same step reads next (measured: 4 reads a token), and the
 * read-ahead (mine_pf.h) does the same to the next layer's. Slot.want marks a resident expert the
 * layer's routing names or the read-ahead predicts; slot_victim passes over it unless nothing else
 * is left. Marks are set anew each time the layer is served.
 *
 * MINE_EVICT=score: the same, and the victim is the expert the router has wanted least lately, not
 * the least recently used one. keep = keep * MINE_KEEP_DECAY + sqrt(p) for every expert at every
 * routed row, p its router probability: an expert that keeps landing just under the top k is likely
 * to be routed soon, which a use clock cannot see. The square root keeps one heavy use from
 * outweighing several light ones.
 *
 * Included by qwen36.c in front of slot_victim; slot_victim and the marks run under g_pilot_mx. The
 * scores are written without it: a loader thread that reads one mid-update gets one eviction order
 * or the other, never a wrong expert. */
#ifndef MINE_KEEP_H
#define MINE_KEEP_H

static struct { int mode, E; float decay, *keep; } g_keep = { .mode = -1 };   /* mode 0 off, 1 want, 2 score */

static int mine_keep_on(void) {
    if (g_keep.mode < 0) {
        const char *e = getenv("MINE_EVICT");
        g_keep.mode = e && !strcmp(e, "want") ? 1 : e && !strcmp(e, "score") ? 2 : 0;
    }
    return g_keep.mode != 0;
}

static void mine_keep_init(int layers, int E) {
    if (!mine_keep_on() || g_keep.mode != 2) return;
    const char *e = getenv("MINE_KEEP_DECAY");
    g_keep.decay = e && *e ? (float)atof(e) : 0.9f;
    free(g_keep.keep);
    g_keep.E = E;
    g_keep.keep = (float *)calloc((size_t)layers * E, sizeof(float));
    if (!g_keep.keep) { fprintf(stderr, "[mine] MINE_EVICT=score: out of memory, only the marks stay on\n"); g_keep.mode = 1; }
}

/* one routed row's router probabilities (all E of them) */
static void mine_keep_note(int layer, const float *p) {
    if (g_keep.mode != 2) return;
    float *k = g_keep.keep + (size_t)layer * g_keep.E;
    for (int e = 0; e < g_keep.E; e++) k[e] = k[e] * g_keep.decay + sqrtf(p[e]);
}

/* whether slot a goes before slot b */
static int mine_keep_before(int layer, const Slot *a, const Slot *b) {
    if (g_keep.mode == 2) {
        const float *k = g_keep.keep + (size_t)layer * g_keep.E;
        if (k[a->eid] != k[b->eid]) return k[a->eid] < k[b->eid];
    }
    return a->used < b->used;
}

/* the layer is served now: mark the experts the CPU needs (id < 0: none), forget its older marks */
static void mine_keep_want(Model *m, int layer, const int *id, int n) {
    if (!mine_keep_on()) return;
    LCache *lc = &m->cache[layer];
    pthread_mutex_lock(&g_pilot_mx);
    for (int i = 0; i < lc->n; i++) lc->slots[i].want = 0;
    for (int k = 0; k < n; k++) {
        Slot *s = id[k] >= 0 ? slot_indexed(m, layer, id[k]) : NULL;
        if (s) s->want = 1;
    }
    pthread_mutex_unlock(&g_pilot_mx);
}

#endif /* MINE_KEEP_H */
