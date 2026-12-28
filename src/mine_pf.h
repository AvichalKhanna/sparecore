/* mine_pf.h: next-layer expert prefetch beside the CUDA chain (MINE_PF, lever 10).
 *
 * Measured (LOG.md, "decode disk"): with the packed layout the drive is busy about half of a
 * decode step, one read at a time, while the host computes its experts and the device runs the
 * next frame; the engine then reads the next layer's misses one by one. colibri's PILOT
 * prefetch would fill that idle time, but it needs the host's forward and turns the chain off,
 * which loses more than it gains (2.9-3.0 tok/s against 3.9).
 *
 * This one runs inside the chain. When the host takes layer i's routes (q36cc_dm_serve) it has
 * layer i's normalized rows xn = x / rms(x) * (1 + w_i), so layer t's router input from the
 * same residual is xn / (1 + w_i) * (1 + w_t): the predictor of the heat profile (step 2:
 * layer i's pre-MoE residual names layer i+1's top 8 with recall 0.87). The top MINE_PF_WIDTH
 * experts of layer t that neither the CUDA tier nor the RAM cache holds go to a queue; loader
 * threads read them into RAM slots while the engine computes, with colibri's own slot protocol
 * (slot_victim, cache_hide, load_expert_merged, cache_publish), so the bytes in a slot are the
 * demand path's. An engine that wants an expert a loader is reading waits for that copy
 * (expert_fetch, g_mpf_busy). A queued expert of a layer the engine has already passed is
 * dropped, not read. Layer 0 of the next token is not predicted (no residual of its own yet).
 *
 * Switches: MINE_PF=1 on (default off until measured), MINE_PF_AHEAD (1: layer i+1; 2: also
 * i+2), MINE_PF_WIDTH (default the model's top-k), MINE_PF_THREADS (default 1). Decode rows only
 * (one row a step); a prompt chunk's routes are left to the demand path.
 * Include in qwen36.c after pilot's loader (slot_victim, load_expert_merged, matmul_d).
 */
#ifndef MINE_PF_H
#define MINE_PF_H

#define MPF_QCAP 256

static struct {
    int state;                        /* 0 unresolved, 1 on, 2 off */
    int ahead, width, threads;
    float minp; long long low_p;   /* MINE_PF_MINP: skip a prediction under this router probability */
    Model *m;
    pthread_mutex_t qmx;              /* the queue */
    pthread_cond_t qcv;
    struct { int layer, eid; } q[MPF_QCAP];
    unsigned r, w;
    volatile int cur;                 /* the layer the engine serves now */
    float *xr, *lg;                   /* engine-thread scratch: [D], [E] */
    long long queued, loaded, stale, had;
    double load_s;
} g_mpf;

static int mine_pf_on(Model *m);

static void *mine_pf__worker(void *arg) {
    const int me = (int)(intptr_t)arg;
    Model *m = g_mpf.m; Cfg *c = &m->c;
    tl_loader_thread = 1;   /* load_expert_merged's loops stay on this thread */
    for (;;) {
        pthread_mutex_lock(&g_mpf.qmx);
        while (g_mpf.r == g_mpf.w) pthread_cond_wait(&g_mpf.qcv, &g_mpf.qmx);
        const int layer = g_mpf.q[g_mpf.r % MPF_QCAP].layer, eid = g_mpf.q[g_mpf.r % MPF_QCAP].eid;
        g_mpf.r++;
        pthread_mutex_unlock(&g_mpf.qmx);

        const int gidx = layer * c->n_experts + eid;
        LCache *lc = &m->cache[layer];
        pthread_mutex_lock(&g_pilot_mx);
        /* passed, already here, or the engine is reading it itself: nothing to do */
        if (layer <= __atomic_load_n(&g_mpf.cur, __ATOMIC_ACQUIRE) || slot_indexed(m, layer, eid) ||
            (g_pl_engine.layer == layer && g_pl_engine.eid == eid)) {
            if (layer <= g_mpf.cur) g_mpf.stale++; else g_mpf.had++;
            m->is_queued[gidx] = 0;
            pthread_mutex_unlock(&g_pilot_mx);
            continue;
        }
        Slot *s;
        if (lc->n < lc->cap) { s = &lc->slots[lc->n++]; slot_ensure_allocated(m, s); }
        else {
            const int v = slot_victim(lc, layer, 0);
            if (v < 0) { m->is_queued[gidx] = 0; pthread_mutex_unlock(&g_pilot_mx); continue; }
            s = &lc->slots[v]; s->pinned = 0;
            if (vkt_ram_first(layer, s->eid)) vkt_ram_gave();
            if (qt_ram_first(layer, s->eid)) g_mine_dup_ev++;
        }
        cache_hide(m, layer, s); s->used = ++m->clock;
        g_mpf_busy[me].layer = layer; g_mpf_busy[me].eid = eid; g_mpf_nbusy++;
        pthread_mutex_unlock(&g_pilot_mx);

        const double t0 = now_s();
        load_expert_merged(m, layer, eid, s);
        const double dt = now_s() - t0;

        pthread_mutex_lock(&g_pilot_mx);
        m->t_disk += dt; g_mpf.load_s += dt; g_mpf.loaded++;
        cache_publish(m, layer, s, eid);
        s->pinned = m->is_pinned[gidx]; s->used = ++m->clock; s->mpf = 1; s->want = (uint8_t)mine_keep_on();
        m->is_queued[gidx] = 0;
        g_mpf_busy[me].layer = -1; g_mpf_busy[me].eid = -1; g_mpf_nbusy--;
        pthread_cond_broadcast(&g_mpf_cv);
        pthread_mutex_unlock(&g_pilot_mx);
    }
    return NULL;
}

static int mine_pf__envi(const char *name, int dflt, int lo, int hi) {
    const char *e = getenv(name);
    int v = e && *e ? atoi(e) : dflt;
    return v < lo ? lo : v > hi ? hi : v;
}

static int mine_pf_on(Model *m) {
    if (g_mpf.state) return g_mpf.state == 1;
    g_mpf.state = 2;
    const char *e = getenv("MINE_PF");
    if (!(e && *e == '1')) return 0;
    const Cfg *c = &m->c;
    g_mpf.ahead = mine_pf__envi("MINE_PF_AHEAD", 1, 1, 3);
    g_mpf.width = mine_pf__envi("MINE_PF_WIDTH", c->topk, 1, 64);
    g_mpf.threads = mine_pf__envi("MINE_PF_THREADS", 1, 1, MPF_MAX_THREADS);
    { const char *e = getenv("MINE_PF_MINP"); g_mpf.minp = e && *e ? (float)atof(e) : 0.f; }
    g_mpf.m = m;
    g_mpf.cur = -1;
    g_mpf.xr = (float *)malloc(sizeof(float) * (size_t)c->hidden);
    g_mpf.lg = (float *)malloc(sizeof(float) * (size_t)c->n_experts);
    if (!g_mpf.xr || !g_mpf.lg) { fprintf(stderr, "[mine] pf: out of memory: off\n"); return 0; }
    pthread_mutex_init(&g_mpf.qmx, NULL);
    pthread_cond_init(&g_mpf.qcv, NULL);
    for (int i = 0; i < MPF_MAX_THREADS; i++) { g_mpf_busy[i].layer = -1; g_mpf_busy[i].eid = -1; }
    for (int i = 0; i < g_mpf.threads; i++) {
        pthread_t t;
        if (pthread_create(&t, NULL, mine_pf__worker, (void *)(intptr_t)i)) {
            fprintf(stderr, "[mine] pf: cannot start a loader thread: off\n");
            return 0;   /* threads already started only ever see an empty queue */
        }
        pthread_detach(t);
    }
    g_mpf.state = 1;   /* no message here: this runs mid-generation, inside the streamed text */
    return 1;
}

/* The engine is at layer i with its normalized rows xn (n rows): queue what the next layers'
 * routers will likely want. Called by the host side of the chain before it computes layer i. */
static void mine_pf_layer(Model *m, int i, const float *xn, int n) {
    /* one row (decode) or a verify's rows (n <= 8, MINE_VGROUP): the same budget of `width` experts
     * a layer, shared over the rows, so a verify queues no more reads than a step */
    if (n < 1 || n > 8 || !mine_pf_on(m)) return;
    const int wr = g_mpf.width / n > 0 ? g_mpf.width / n : 1;
    const Cfg *c = &m->c;
    const int D = c->hidden, E = c->n_experts, L = m->layer_hi;
    __atomic_store_n(&g_mpf.cur, i, __ATOMIC_RELEASE);
    const float *wi = m->L[i].post_ln;
    int added = 0;
    for (int row = 0; row < n; row++, xn += m->c.hidden)
    for (int a = 1; a <= g_mpf.ahead; a++) {
        const int t = i + a;   /* not past the last layer: the next token's routes are not this residual's */
        if (t >= L) break;
        if (q36_dense_l(c, t)) continue;
        const float *wt = m->L[t].post_ln;
        for (int d = 0; d < D; d++) {
            const float den = 1.f + wi[d];
            g_mpf.xr[d] = den != 0.f ? xn[d] / den * (1.f + wt[d]) : 0.f;
        }
        matmul_d(g_mpf.lg, g_mpf.xr, &m->L[t].gate, 1, D, E);
        float lmax = -1e30f, lsum = 0.f;   /* the predicted layer's softmax, for MINE_PF_MINP */
        if (g_mpf.minp > 0.f) {
            for (int e = 0; e < E; e++) if (g_mpf.lg[e] > lmax) lmax = g_mpf.lg[e];
            for (int e = 0; e < E; e++) lsum += expf(g_mpf.lg[e] - lmax);
        }
        for (int k = 0; k < wr && k < E; k++) {   /* top-width, highest first */
            int best = -1;
            for (int e = 0; e < E; e++) if (g_mpf.lg[e] > -1e30f && (best < 0 || g_mpf.lg[e] > g_mpf.lg[best])) best = e;
            if (best < 0) break;
            if (g_mpf.minp > 0.f && expf(g_mpf.lg[best] - lmax) / lsum < g_mpf.minp) { g_mpf.low_p += wr - k; break; }   /* the rest rank lower */
            g_mpf.lg[best] = -1e38f;
            if (qt_ram_first(t, best) || qt_is_resident(t, best)) continue;   /* the device serves it */
            const int gidx = t * E + best;
            pthread_mutex_lock(&g_pilot_mx);
            Slot *have = slot_indexed(m, t, best);
            if (have && mine_keep_on()) have->want = 1;   /* expected next: the reads queued below must not evict it */
            const int skip = have || m->is_queued[gidx];
            if (!skip) m->is_queued[gidx] = 1;
            pthread_mutex_unlock(&g_pilot_mx);
            if (skip) continue;
            pthread_mutex_lock(&g_mpf.qmx);
            if (g_mpf.w - g_mpf.r < MPF_QCAP) {
                g_mpf.q[g_mpf.w % MPF_QCAP].layer = t; g_mpf.q[g_mpf.w % MPF_QCAP].eid = best;
                g_mpf.w++; g_mpf.queued++; added++;
                pthread_mutex_unlock(&g_mpf.qmx);
            } else {
                pthread_mutex_unlock(&g_mpf.qmx);
                pthread_mutex_lock(&g_pilot_mx); m->is_queued[gidx] = 0; pthread_mutex_unlock(&g_pilot_mx);
            }
        }
    }
    if (added) { pthread_mutex_lock(&g_mpf.qmx); pthread_cond_broadcast(&g_mpf.qcv); pthread_mutex_unlock(&g_mpf.qmx); }
}

static void mine_pf_report(FILE *f) {
    if (g_mpf.state != 1) return;
    fprintf(f, "[mine] pf: %d layer(s) ahead, top %d, %d loader(s) | queued %lld, loaded %lld (%.1f ms each), used %lld (%.0f%% of loaded), dropped %lld passed + %lld already in RAM; "
               "the engine waited on a load in flight %lld times (%.1f ms); %lld predictions under MINE_PF_MINP %.3f skipped\n",
            g_mpf.ahead, g_mpf.width, g_mpf.threads, g_mpf.queued, g_mpf.loaded, g_mpf.loaded ? 1e3 * g_mpf.load_s / g_mpf.loaded : 0.0,
            g_mpf_used, g_mpf.loaded ? 100.0 * g_mpf_used / g_mpf.loaded : 0.0, g_mpf.stale, g_mpf.had,
            g_mpf_late, 1e3 * g_mpf_late_s, g_mpf.low_p, g_mpf.minp);
}

#endif /* MINE_PF_H */
