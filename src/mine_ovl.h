/* mine_ovl.h: a decode step's host experts computed while its misses are still on the drive (MINE_OVL).
 *
 * Measured (packed Q2_K_XL, in-frame chain): the host's share of a step is ~105 ms of a ~127 ms token, of
 * which gate+up+act+down are ~40 ms and the rest waits for the drive. qt_cpu_misses held every expert of a
 * layer's share first (the misses read in parallel), offered them to the tier, and only then ran
 * moe_gq_decode on all of them: the experts already in RAM sat idle until the last miss had landed, and the
 * CPU sat idle all that time.
 *
 * Here the experts the RAM cache holds are computed at once, while loader threads (the demand path's own
 * expert_hold, through mine_aio) read the misses; each miss is computed as it lands, a few at a time.
 *
 * Bit-identical to moe_gq_decode: every expert's output is computed into its own rows of GU / H / Y by the
 * same calls on the same inputs (gq_rows_u on the same unit groups, the silu element by element, the hidden's
 * Q8_K blocks and gq_act rows per expert, which never cross an expert: I % 256 == 0 and the act codes are
 * per row), so a row's bits do not depend on which other experts share its batch or its thread. The sum is
 * moe_gq_decode's own loop: expert-id order, out += w * y, after the last expert. The tier still gets its
 * offers in rank order once every miss has landed, before the sum, inside the same layer's share.
 *
 * Taken only where qt_cpu_misses would have used MINE_PLOAD's held set and moe_gq_decode's fast path (its
 * own conditions), and only when at least one expert is still missing; everything else goes the old way.
 * Switches: MINE_OVL=1 on (default off), MINE_OVL_THREADS loader threads (default 4).
 * Include in qwen36.c after moe_gq_decode (gq_rows_u, moe_gq_unit, gq_q8k_on, q36_gq_expert_store).
 */
#if defined(__x86_64__) || defined(__i386__)
#define MINE_OVL_RELAX() __builtin_ia32_pause()
#elif defined(__aarch64__)
#define MINE_OVL_RELAX() __asm__ __volatile__("yield" ::: "memory")
#else
#define MINE_OVL_RELAX() ((void)0)
#endif
#ifndef MINE_OVL_H
#define MINE_OVL_H

#define OVL_MAXT 8
static struct {
    int state;                         /* 0 unresolved, 1 on, 2 off */
    int nt;
    pthread_mutex_t mx, call;          /* mx: the jobs below; call: one share at a time */
    pthread_cond_t cv_job, cv_done;
    Model *m; int layer;
    const int *ids; ColiExpertView *ev;
    int jk[64], njob, next;            /* job j: expert position jk[j]; next: the one a loader takes */
    int fin[64]; volatile int nfin;    /* positions landed, in landing order */
    long long calls, ready, loaded, batches;
    double comp_ms, wait_ms;           /* computing with reads out; waiting with nothing to compute */
} g_ovl = { .mx = PTHREAD_MUTEX_INITIALIZER, .call = PTHREAD_MUTEX_INITIALIZER,
            .cv_job = PTHREAD_COND_INITIALIZER, .cv_done = PTHREAD_COND_INITIALIZER };

static void *mine_ovl__worker(void *arg) {
    (void)arg;
    tl_loader_thread = 1;   /* load_expert_merged's loops stay on this thread */
#ifdef _OPENMP
    omp_set_num_threads(1);
#endif
    pthread_mutex_lock(&g_ovl.mx);
    for (;;) {
        while (g_ovl.next >= g_ovl.njob) pthread_cond_wait(&g_ovl.cv_job, &g_ovl.mx);
        const int k = g_ovl.jk[g_ovl.next++];
        Model *m = g_ovl.m; const int layer = g_ovl.layer, eid = g_ovl.ids[k]; ColiExpertView *v = &g_ovl.ev[k];
        pthread_mutex_unlock(&g_ovl.mx);
        ColiExpertStore store = q36_gq_expert_store(m);
        q36_gq_expert_acquire(&store, layer, eid, v);   /* expert_hold: the demand path's read, held */
        pthread_mutex_lock(&g_ovl.mx);
        g_ovl.fin[g_ovl.nfin] = k;
        __atomic_store_n(&g_ovl.nfin, g_ovl.nfin + 1, __ATOMIC_RELEASE);
        pthread_cond_signal(&g_ovl.cv_done);
    }
    return NULL;
}

static int mine_ovl_on(void) {
    if (g_ovl.state) return g_ovl.state == 1;
    g_ovl.state = 2;
    const char *e = getenv("MINE_OVL");
    if (!(e && *e == '1')) return 0;
    const char *t = getenv("MINE_OVL_THREADS");
    g_ovl.nt = t && *t ? atoi(t) : 4;
    if (g_ovl.nt < 1) g_ovl.nt = 1; if (g_ovl.nt > OVL_MAXT) g_ovl.nt = OVL_MAXT;
    int started = 0;
    for (int i = 0; i < g_ovl.nt; i++) {
        pthread_t th;
        if (pthread_create(&th, NULL, mine_ovl__worker, NULL)) break;
        pthread_detach(th); started++;
    }
    if (!started) return 0;   /* no message: this runs mid-generation */
    g_ovl.nt = started; g_ovl.state = 1;
    return 1;
}

/* expert positions list[0..nb) of this step: their gate+up, silu, hidden codes and down rows, as
 * moe_gq_decode's MINE_KFUSE branch computes each of them */
static void mine_ovl__compute(Model *m, int layer, const int *list, int nb, const int *ids, ColiExpertView *ev, int u,
                              const gq_act *pax, const gq_q8k *xq, gq_act *pah, gq_q8k *hq, float *GU, float *H, float *Y) {
    Cfg *c = &m->c; const int D = q36_eh(c), I = c->inter, gI = I / u, gD = D / u;
    const GqExp *gx = &m->gqx[layer];
    int fd = !xq;   /* gq_act's hidden rows: where a down's type is not one the Q8_K dots read (or no Q8_K at all) */
    for (int j = 0; xq && j < nb; j++) fd |= !gq_q8k_type((int)ev[list[j]].down.block_columns);
    const double t0 = tm_now(); double tgu = t0, tac = t0;
    #pragma omp parallel
    {
        #pragma omp for schedule(static)
        for (int r = 0; r < nb * 2 * gI; r++) {
            int k = list[r / (2 * gI)], rr = (r % (2 * gI)) * u;
            const uint8_t *wg = ev[k].gate.data, *wu = ev[k].up.data;
            const int tg = (int)ev[k].gate.block_columns, tu = (int)ev[k].up.block_columns;
            if (rr < I) gq_rows_u(GU + (int64_t)k * 2 * I + rr, u, pax, xq, wg + (int64_t)rr * gq_row_bytes(tg, D), tg, D);
            else        gq_rows_u(GU + (int64_t)k * 2 * I + rr, u, pax, xq, wu + (int64_t)(rr - I) * gq_row_bytes(tu, D), tu, D);
        }
        #pragma omp masked
        tgu = tm_now();
        #pragma omp for schedule(static)
        for (int q = 0; q < nb * I; q++) {
            const int k = list[q / I], i = q % I;
            float *g = GU + (int64_t)k * 2 * I, *uu = g + I;
            if (gx->sg) g[i] *= gx->sg[ids[k]];
            if (gx->su) uu[i] *= gx->su[ids[k]];
            const float gv = g[i]; H[(int64_t)k * I + i] = (gv / (1.f + expf(-gv))) * uu[i];
        }
        #pragma omp single
        {   /* expert k's blocks and rows only: Q8_K blocks of 256 and act rows never cross an expert */
            for (int j = 0; j < nb; j++) {
                const int k = list[j];
                if (hq) gq_q8k_set(H + (int64_t)k * I, I, hq + (int64_t)k * (I / 256));
                if (fd) {
                    gq_quant_act(H + (int64_t)k * I, I, pah->q + (int64_t)k * I, pah->d + (int64_t)k * (I / 32), pah->s + (int64_t)k * (I / 16));
                    gq_lane_sums(pah->q + (int64_t)k * I, I, pah->l4 + (int64_t)k * (I / 4));
                }
            }
            tac = tm_now();
        }
        #pragma omp for schedule(static)
        for (int r = 0; r < nb * gD; r++) {
            int k = list[r / gD], o = (r % gD) * u;
            gq_act one = *pah; one.S = 1; one.q = pah->q + (int64_t)k * I; one.d = pah->d + (int64_t)k * (I / 32); one.s = pah->s + (int64_t)k * (I / 16);
            one.l4 = pah->l4 ? pah->l4 + (int64_t)k * (I / 4) : NULL;
            const int td = (int)ev[k].down.block_columns;
            gq_rows_u(Y + (int64_t)k * D + o, u, &one, hq ? hq + (int64_t)k * (I / 256) : NULL, (const uint8_t *)ev[k].down.data + (int64_t)o * gq_row_bytes(td, I), td, I);
        }
    }
    const double t1 = tm_now();
    g_mkp.gu += tgu - t0; g_mkp.act += tac - tgu; g_mkp.dn += t1 - tac;
}

/* qt_cpu_misses' GGUF share of one row: mi/mv the K ranks (-1 where the device serves it). 0: done, out
 * holds the share (added as moe_gq_decode adds it); -1: not taken, nothing touched, the old path runs. */
static int mine_ovl_misses(Model *m, int layer, const float *x, const int *mi, const float *mv, int kn, float *out) {
    if (!mine_ovl_on()) return -1;
    Cfg *c = &m->c; const int D = q36_eh(c), K = c->topk, I = c->inter;
    const GqExp *gx = &m->gqx[layer];
    static int nodec = -1; if (nodec < 0) { const char *e = getenv("GQ_NODECODE"); nodec = e && *e == '1'; }
    /* moe_gq_decode's own conditions, so this takes only the steps it would have computed */
    if (nodec || m->cache[layer].cap < K || K > 64 || !gq_int_ok(gx->hg, D) || !gq_int_ok(gx->hu, D) || !gq_int_ok(gx->hd, I)) return -1;
    const int u = moe_gq_unit(gx, D, I);
    if (u == 16 && (I % 16 || D % 16)) return -1;
    int ids[64]; float w[64]; int n = 0;
    for (int k = 0; k < kn; k++) if (mi[k] >= 0) { ids[n] = mi[k]; w[n] = mv[k]; n++; }
    if (n < 2) return -1;
    /* the misses: what the RAM cache does not hold now, or a loader is still reading */
    int pend[64], np = 0, rdy[64], nr = 0;
    pthread_mutex_lock(&g_pilot_mx);
    for (int k = 0; k < n; k++) {
        const int here = slot_indexed(m, layer, ids[k]) && !(g_mpf_nbusy && mpf_busy_locked(layer, ids[k]));
        if (here) rdy[nr++] = k; else pend[np++] = k;
    }
    pthread_mutex_unlock(&g_pilot_mx);
    if (np == 0) return -1;   /* nothing to hide: moe_gq_decode as before */
    if (pthread_mutex_trylock(&g_ovl.call)) return -1;
    /* the step's buffers, all before the first hold: nothing below can fail */
    static gq_act ax, ah; static float *GU, *H, *Y; static gq_q8k *q8; static int ok_cap;
    if (!ok_cap) {
        const int cap = (2 * I > D ? 2 * I : D) * 64;
        GU = falloc((int64_t)cap); H = falloc((int64_t)cap); Y = falloc((int64_t)cap);
        q8 = malloc((size_t)(D / 256 + 64 * (I / 256) + 1) * sizeof *q8);
        ah.cap = 64 * I; ah.I = I;
        ah.q = malloc((size_t)ah.cap); ah.d = malloc((size_t)(ah.cap / 32 + 1) * sizeof(float));
        ah.s = malloc((size_t)(ah.cap / 16 + 1) * sizeof(int32_t)); ah.l4 = malloc((size_t)(ah.cap / 4 + 1) * sizeof(int32_t));
        ok_cap = GU && H && Y && q8 && ah.q && ah.d && ah.s && ah.l4 ? 1 : -1;
    }
    if (ok_cap < 0) { pthread_mutex_unlock(&g_ovl.call); return -1; }
    ah.S = n;
    gq_q8k *xq = NULL, *hq = NULL;
    if (u == 8 && gq_q8k_on(D, I)) { xq = q8; hq = q8 + D / 256; gq_q8k_set(x, D, xq); }
    /* x's gq_act codes for every gate/up the Q8_K dots do not read; the same codes moe_gq_decode makes */
    if (gq_act_set(&ax, x, 1, D)) { pthread_mutex_unlock(&g_ovl.call); return -1; }

    const double t0 = tm_now();
    ColiExpertView ev[64]; memset(ev, 0, sizeof ev);
    /* the ones in RAM held first: a loader's victim (slot_victim, LRU) cannot then be one of them */
    ColiExpertStore store = q36_gq_expert_store(m);
    for (int j = 0; j < nr; j++) q36_gq_expert_acquire(&store, layer, ids[rdy[j]], &ev[rdy[j]]);
    pthread_mutex_lock(&g_ovl.mx);
    g_ovl.m = m; g_ovl.layer = layer; g_ovl.ids = ids; g_ovl.ev = ev;
    for (int j = 0; j < np; j++) g_ovl.jk[j] = pend[j];
    g_ovl.next = 0; __atomic_store_n(&g_ovl.nfin, 0, __ATOMIC_RELEASE); g_ovl.njob = np;
    pthread_cond_broadcast(&g_ovl.cv_job);
    pthread_mutex_unlock(&g_ovl.mx);
    g_ovl.calls++; g_ovl.ready += nr; g_ovl.loaded += np;

    int batch[64], nb = nr, done = 0, taken = 0;
    memcpy(batch, rdy, sizeof(int) * (size_t)nr);
    for (;;) {
        if (nb) {
            const double tc = tm_now();
            mine_ovl__compute(m, layer, batch, nb, ids, ev, u, &ax, xq, &ah, hq, GU, H, Y);
            done += nb; g_ovl.batches++;
            if (taken < np) g_ovl.comp_ms += tm_now() - tc;
        }
        if (done == n) break;
        const double tw = tm_now();
        for (int spin = 0; __atomic_load_n(&g_ovl.nfin, __ATOMIC_ACQUIRE) == taken && spin < 1 << 12; spin++) MINE_OVL_RELAX();
        pthread_mutex_lock(&g_ovl.mx);
        while (g_ovl.nfin == taken) pthread_cond_wait(&g_ovl.cv_done, &g_ovl.mx);
        nb = 0; while (taken < g_ovl.nfin) batch[nb++] = g_ovl.fin[taken++];
        if (taken == np) g_ovl.njob = 0;   /* every job taken and landed: the loaders sleep */
        pthread_mutex_unlock(&g_ovl.mx);
        g_ovl.wait_ms += tm_now() - tw;
        if (taken == np) {   /* all held: the tier's offers in rank order, as MINE_PLOAD made them */
            const double tf = tm_now();
            for (int k = 0; k < n; k++) tier_offer_slot(m, layer, ids[k], (Slot *)ev[k].lease);
            g_offer_ms += tm_now() - tf;
            g_mkp.offer += tm_now() - t0;
        }
    }
    {   /* the old path held each expert twice (MINE_PLOAD, then moe_gq_decode's acquire, a hit): the same
         * count and LRU touch here, so the cache's reported hit rate and its eviction order compare */
        pthread_mutex_lock(&g_pilot_mx);
        for (int k = 0; k < n; k++) { m->hits++; ((Slot *)ev[k].lease)->used = ++m->clock; }
        pthread_mutex_unlock(&g_pilot_mx);
    }
    for (int k = 0; k < n; k++) coli_expert_release(&store, &ev[k]);
    /* moe_gq_decode's sum: expert-id order, the same products */
    const double ts = tm_now();
    int ord[64]; for (int k = 0; k < n; k++) ord[k] = k;
    for (int a = 1; a < n; a++) { int v = ord[a], b = a; while (b > 0 && ids[ord[b - 1]] > ids[v]) { ord[b] = ord[b - 1]; b--; } ord[b] = v; }
    for (int j = 0; j < n; j++) {
        int k = ord[j]; float *ys = Y + (int64_t)k * D;
        if (gx->sd) for (int d = 0; d < D; d++) ys[d] *= gx->sd[ids[k]];
        if (m->L[layer].post_en) rmsnorm_scaled(ys, ys, m->L[layer].post_en, D, c->post_eps);   /* Muse Spark */
        for (int d = 0; d < D; d++) out[d] += w[k] * ys[d];
    }
    g_mkp.sum += tm_now() - ts; g_mkp.steps++; g_mkp.ex += n;
    pthread_mutex_unlock(&g_ovl.call);   /* Y is this call's until here */
    return 0;
}

static void mine_ovl_report(FILE *f) {
    if (g_ovl.state != 1 || !g_ovl.calls) return;
    fprintf(f, "[mine] ovl: %lld shares with reads out, %.2f experts in RAM + %.2f read each, %.2f batches; "
               "%.1f ms computed while reads were out, %.1f ms waiting (%d loaders)\n",
            g_ovl.calls, (double)g_ovl.ready / g_ovl.calls, (double)g_ovl.loaded / g_ovl.calls,
            (double)g_ovl.batches / g_ovl.calls, g_ovl.comp_ms, g_ovl.wait_ms, g_ovl.nt);
}

#endif /* MINE_OVL_H */
