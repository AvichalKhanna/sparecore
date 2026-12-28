/* mine_nw.h: decode that does not wait for the disk (MINE_NW=1, default off; lossy).
 *
 * On the CUDA chain the device routes a step's rows (one token, or a verify's up to 8) and computes the experts the
 * VRAM tier holds; the host computes the others, reading from the disk what the RAM cache lacks while everything
 * waits. With MINE_NW=1 the host computes only what the RAM cache holds when the layer's routes land. A missing
 * expert is skipped and the others keep the router's weights: on real activations that leaves less layer-output
 * error than renormalising or taking the next-best resident (results/LOG.md, 2026-12-22), and it needs nothing
 * from the device, whose share is the same either way.
 *
 * What was missing is read for the rows to come: every skipped expert adds its weight to a wish (halved every
 * MNW_HALF steps), and the loader threads always read the largest wish of any layer into that layer's cache with
 * the prefetcher's slot protocol (mine_pf.h). So the drive works all the time and the engine never waits for it.
 *
 *   MINE_NW_JIT=w      a missing expert whose weight summed over the step's rows reaches w is read at once, the
 *                      engine waiting (default 0: never)
 *   MINE_NW_BG=w       the smallest wish worth a read (default 0.05)
 *   MINE_NW_THREADS=n  loader threads (default 2)
 *
 * Prompts keep their exact routing. Include in qwen36.c after mine_pf.h.
 */
#ifndef MINE_NW_H
#define MINE_NW_H

#define MNW_MAX_THREADS MPF_MAX_THREADS   /* rows MPF_MAX_THREADS .. MPF_BUSY_ROWS-1 of the busy table */
#define MNW_HALF 16

static struct {
    int state;                   /* 0 unresolved, 1 on, 2 off */
    int threads, L, E;
    float jit, bg;
    Model *m;
    pthread_mutex_t mx;          /* wish, clock, tick */
    pthread_cond_t cv;
    float *wish;                 /* [L][E], in units of growth^clock: a wish decays by the clock running on */
    double grow;
    long long slots, have, waited, loaded; double weight, lost, load_s;
} g_nw;

static int mine_nw_on(Model *m);

/* the largest wish not being read now; 0 when none reaches the floor. Caller holds g_nw.mx */
static int mine_nw__next(int *layer, int *eid) {
    const float floor_ = (float)(g_nw.bg * g_nw.grow);
    float best = floor_; int b = -1;
    for (int i = 0; i < g_nw.L * g_nw.E; i++) if (g_nw.wish[i] >= best) { best = g_nw.wish[i]; b = i; }
    if (b < 0) return 0;
    *layer = b / g_nw.E; *eid = b % g_nw.E; g_nw.wish[b] = 0.f;
    return 1;
}

static void *mine_nw__worker(void *arg) {
    const int me = MPF_MAX_THREADS + (int)(intptr_t)arg;   /* the busy table's rows past the prefetcher's */
    Model *m = g_nw.m;
    tl_loader_thread = 1;
    for (;;) {
        int layer, eid;
        pthread_mutex_lock(&g_nw.mx);
        while (!mine_nw__next(&layer, &eid)) pthread_cond_wait(&g_nw.cv, &g_nw.mx);
        pthread_mutex_unlock(&g_nw.mx);

        LCache *lc = &m->cache[layer];
        pthread_mutex_lock(&g_pilot_mx);
        if (qt_is_resident(layer, eid) || slot_indexed(m, layer, eid) || mpf_busy_locked(layer, eid) ||
            (g_pl_engine.layer == layer && g_pl_engine.eid == eid)) { pthread_mutex_unlock(&g_pilot_mx); continue; }
        Slot *s;
        if (lc->n < lc->cap) { s = &lc->slots[lc->n++]; slot_ensure_allocated(m, s); }
        else {
            const int v = slot_victim(lc, layer, 0);
            if (v < 0) { pthread_mutex_unlock(&g_pilot_mx); continue; }
            s = &lc->slots[v]; s->pinned = 0;
            if (qt_ram_first(layer, s->eid)) g_mine_dup_ev++;
        }
        cache_hide(m, layer, s); s->used = ++m->clock;
        g_mpf_busy[me].layer = layer; g_mpf_busy[me].eid = eid; g_mpf_nbusy++;
        pthread_mutex_unlock(&g_pilot_mx);

        const double t0 = now_s();
        load_expert_merged(m, layer, eid, s);
        const double dt = now_s() - t0;

        pthread_mutex_lock(&g_pilot_mx);
        m->t_disk += dt; g_nw.load_s += dt; g_nw.loaded++;
        cache_publish(m, layer, s, eid);
        s->pinned = m->is_pinned[layer * m->c.n_experts + eid]; s->used = ++m->clock;
        g_mpf_busy[me].layer = -1; g_mpf_busy[me].eid = -1; g_mpf_nbusy--;
        pthread_cond_broadcast(&g_mpf_cv);
        pthread_mutex_unlock(&g_pilot_mx);
    }
    return NULL;
}

static int mine_nw_on(Model *m) {
    if (g_nw.state) return g_nw.state == 1;
    g_nw.state = 2;
    const char *e = getenv("MINE_NW");
    if (!(e && *e == '1')) return 0;
    e = getenv("MINE_NW_JIT"); g_nw.jit = e && *e ? (float)atof(e) : 0.f;
    e = getenv("MINE_NW_BG");  g_nw.bg = e && *e ? (float)atof(e) : 0.05f;
    g_nw.threads = mine_pf__envi("MINE_NW_THREADS", 2, 1, MNW_MAX_THREADS);
    g_nw.L = m->c.n_layers; g_nw.E = m->c.n_experts; g_nw.m = m; g_nw.grow = 1.0;
    g_nw.wish = (float *)calloc((size_t)g_nw.L * g_nw.E, sizeof(float));
    if (!g_nw.wish) { fprintf(stderr, "[mine] nw: out of memory: off\n"); return 0; }
    pthread_mutex_init(&g_nw.mx, NULL);
    pthread_cond_init(&g_nw.cv, NULL);
    for (int i = 0; i < g_nw.threads; i++) {
        pthread_t t;
        if (pthread_create(&t, NULL, mine_nw__worker, (void *)(intptr_t)i)) {
            fprintf(stderr, "[mine] nw: cannot start a loader thread: off\n"); return 0;
        }
        pthread_detach(t);
    }
    g_nw.state = 1;
    return 1;
}

/* idx/val: the host's slots of a step (n rows x K, -1 where the device serves the slot or none is left). On
 * return only the experts to compute now are left; the skipped ones' weights joined their wishes. */
static void mine_nw_filter(Model *m, int layer, int n, int K, int *idx, const float *val) {
    const int E = g_nw.E;
    float dem[1024]; uint8_t st[1024];   /* st: 0 not asked, 1 in RAM, 2 read now, 3 skipped */
    int un[8 * 64], nu = 0;
    if (E > 1024 || n * K > 8 * 64) return;
    memset(st, 0, (size_t)E);
    for (int r = 0; r < n * K; r++) {
        const int e = idx[r];
        if (e < 0 || e >= E) continue;
        if (!st[e]) { st[e] = 3; dem[e] = 0.f; un[nu++] = e; }
        dem[e] += val[r];
    }
    if (!nu) return;
    int missing = 0;
    pthread_mutex_lock(&g_pilot_mx);
    for (int j = 0; j < nu; j++) {
        Slot *s = slot_indexed(m, layer, un[j]);
        if (s) { st[un[j]] = 1; s->used = ++m->clock; }   /* the newest: no loader evicts it before its use */
        else if (g_nw.jit > 0.f && dem[un[j]] >= g_nw.jit) { st[un[j]] = 2; g_nw.waited++; }
        else missing++;
    }
    pthread_mutex_unlock(&g_pilot_mx);
    for (int r = 0; r < n * K; r++) {
        const int e = idx[r];
        if (e < 0 || e >= E) continue;
        g_nw.slots++; g_nw.weight += val[r];
        if (st[e] == 3) { idx[r] = -1; g_nw.lost += val[r]; } else g_nw.have++;
    }
    pthread_mutex_lock(&g_nw.mx);
    if (layer == 0 || g_nw.grow == 1.0) {   /* a step on: every wish shrinks against the new ones */
        g_nw.grow *= pow(2.0, 1.0 / MNW_HALF);
        if (g_nw.grow > 1e12) { for (int i = 0; i < g_nw.L * E; i++) g_nw.wish[i] = (float)(g_nw.wish[i] / g_nw.grow); g_nw.grow = 1.0; }
    }
    if (missing) {
        for (int j = 0; j < nu; j++) if (st[un[j]] == 3) g_nw.wish[(size_t)layer * E + un[j]] += (float)(dem[un[j]] * g_nw.grow);
        pthread_cond_broadcast(&g_nw.cv);
    }
    pthread_mutex_unlock(&g_nw.mx);
}

static void mine_nw_report(FILE *f) {
    if (g_nw.state != 1 || !g_nw.slots) return;
    fprintf(f, "[mine] nw: %.1f%% of the host's expert slots were in RAM; %.1f%% of their weight skipped; %lld read while waiting, "
               "%lld in the background (%.2f ms each)\n",
            100.0 * g_nw.have / g_nw.slots, 100.0 * g_nw.lost / g_nw.weight, g_nw.waited, g_nw.loaded,
            g_nw.loaded ? 1e3 * g_nw.load_s / g_nw.loaded : 0.0);
}
#endif /* MINE_NW_H */
