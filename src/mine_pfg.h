/* mine_pfg.h: a prompt chunk's routed experts on the GPU, each expert read once for all the rows
 * routed to it (MINE_PFG; on by default, MINE_PFG=0 turns it off).
 *
 * Why. With the CUDA expert tier on, moe_ex runs a prompt's rows one at a time: each row issues the
 * tier's group for its resident experts and the CPU computes the rest (qt_cpu_misses), so a prompt
 * costs as many decode-sized steps as it has tokens (measured: 2389 tokens in 455 s, 5.2 tok/s, on
 * the GTX 1650 / 6 GB RAM laptop). A chunk of S rows routes S*K expert uses over E experts per layer
 * (2048 rows, K 8, E 128: ~128 rows an expert), so reading each expert once and running all its rows
 * on the device moves ~14 GB a chunk instead of ~0.9 GB a token.
 *
 * How, per layer of a chunk with at least MINE_PFG_MIN rows (default 64):
 *  1. the routing (moe_ex collects it as for its batched paths) is sorted by expert;
 *  2. MINE_PFG_THREADS reader threads (default 6) read the used experts from the packed file
 *     (one aligned unbuffered read each, MINE_DIRECT's reader) into a ring of host buffers, in
 *     expert order, while
 *  3. this thread, per batch of experts whose rows fit MINE_PFG_ROWS (default 8192 routed rows):
 *     uploads the batch's rows grouped by expert, and per expert uploads gate/up/down into one
 *     device staging area (coli_cuda_tensor_upload_at) and runs gate, up (pipe_gemm, the block
 *     formats' tiled GEMM), silu*up and down over its rows; then downloads the batch's outputs
 *     and adds each row's share, times its router weight, into out.
 * Everything on the device goes through the default stream with blocking copies, so an upload
 * into the staging area waits for the kernels that read it before.
 *
 * Numerics: the device's block GEMM rounds as the tier's residents do; a prompt's logits may move
 * in the last bits against the per-row path (the routing itself is unchanged). Any failure (a
 * refused allocation, a read error, a kernel that does not launch) returns 0 and moe_ex runs the
 * layer on the CPU's batched path (moe_gq_run) instead; after an allocation failure MINE_PFG stays
 * off. Include inside qwen36.c after the tier and expert reading code. */
#ifndef MINE_PFG_H
#define MINE_PFG_H

#if defined(COLI_CUDA) && !defined(QWEN36_NO_MAIN)
#include <pthread.h>
#include <sched.h>

static int mine_pfg_min_rows(void) {
    static int n = -1;
    if (n < 0) {
        const char *e = getenv("MINE_PFG"), *mn = getenv("MINE_PFG_MIN");
        if (e && *e == '0') n = 0;
        else { n = mn && *mn ? atoi(mn) : 64; if (n < 2) n = 2; }
    }
    return n;
}
static int mine_pfg_env_int(const char *name, int dflt, int lo, int hi) {
    const char *e = getenv(name);
    int v = e && *e ? atoi(e) : dflt;
    return v < lo ? lo : v > hi ? hi : v;
}

#define MINE_PFG_RING 12

typedef struct {
    int dev, broken;
    float *dX, *dY, *dG, *dU; size_t capR, capGU;   /* rows: routed rows a batch holds; GU: rows one expert holds */
    uint8_t *dW; size_t capW, offU, offD, capWg, capWu, capWd;
    float *hX, *hY;
    uint8_t *ring[MINE_PFG_RING]; size_t ring_cap;
    /* stats, reset by mine_pfg_report */
    double t_read_wait, t_gpu, t_total;   /* ms (tm_now) */ long long rows, experts, layers, chunks, fallbacks; int nl;
} MinePfg;
static MinePfg g_pfg = { .dev = -1 };

/* one layer's reading job: the used experts in order, read into the ring */
typedef struct {
    Model *m; int layer; const int *list; int n;
    int next;                         /* the next list position a reader takes (atomic) */
    int consumed;                     /* positions the consumer is done with (atomic) */
    int ready[MINE_PFG_RING];         /* the list position a ring slot holds, -1 none (atomic) */
    int err, stop;                    /* atomic */
} MinePfgJob;

static int mine_pfg_read_one(Model *m, int layer, int eid, uint8_t *dst, size_t cap) {
    const GqExp *x = &m->gqx[layer];
    const int64_t n = x->eb_g + x->eb_u + x->eb_d;
    if (g_mine_io.on) {
        const uint8_t *o = NULL; int direct = 0;
        if (mine_q36_read_into(x->packed, (int64_t)eid * x->stride, n, dst, cap, &o, &direct)) return 0;
        if (o != dst) memcpy(dst, o, (size_t)n);   /* staged: the thread's buffer, copied before its next read */
        return 1;
    }
    return gguf_read(&g_gg, x->packed, dst, (int64_t)eid * x->stride, n) == 0;
}

static void *mine_pfg_reader(void *arg) {
    MinePfgJob *j = (MinePfgJob *)arg;
    for (;;) {
        if (__atomic_load_n(&j->stop, __ATOMIC_ACQUIRE)) break;
        const int p = __atomic_fetch_add(&j->next, 1, __ATOMIC_ACQ_REL);
        if (p >= j->n) break;
        /* the slot is free once the consumer is past the position that held it before */
        while (p - __atomic_load_n(&j->consumed, __ATOMIC_ACQUIRE) >= MINE_PFG_RING) {
            if (__atomic_load_n(&j->stop, __ATOMIC_ACQUIRE)) return NULL;
            sched_yield();
        }
        const int s = p % MINE_PFG_RING;
        if (!mine_pfg_read_one(j->m, j->layer, j->list[p], g_pfg.ring[s], g_pfg.ring_cap)) {
            fprintf(stderr, "[pfg] reading layer %d expert %d failed\n", j->layer, j->list[p]);
            __atomic_store_n(&j->err, 1, __ATOMIC_RELEASE);
            break;
        }
        __atomic_store_n(&j->ready[s], p, __ATOMIC_RELEASE);
    }
    return NULL;
}

static void mine_pfg_free_all(void) {
    MinePfg *g = &g_pfg;
    if (g->dev >= 0) {
        coli_cuda_pipe_free(g->dev, g->dX); coli_cuda_pipe_free(g->dev, g->dY);
        coli_cuda_pipe_free(g->dev, g->dG); coli_cuda_pipe_free(g->dev, g->dU);
        coli_cuda_pipe_free(g->dev, g->dW);
    }
    g->dX = g->dY = g->dG = g->dU = NULL; g->dW = NULL;
    free(g->hX); free(g->hY); g->hX = g->hY = NULL;
    for (int i = 0; i < MINE_PFG_RING; i++) { mine_aio_free(g->ring[i]); g->ring[i] = NULL; }
    g->capR = g->capGU = g->capW = g->ring_cap = 0;
}

static size_t mine_pfg_pad4(size_t b) { return (b + 3) & ~(size_t)3; }

/* the buffers for a chunk of S rows on this layer's shapes; 0 (and MINE_PFG off for good) if refused */
static int mine_pfg_ensure(Model *m, int layer, int S) {
    MinePfg *g = &g_pfg;
    Cfg *c = &m->c; const int D = q36_eh(c), I = c->inter, K = c->topk;
    const GqExp *x = &m->gqx[layer];
    if (g->dev < 0) {
        g->dev = qt_device0();
        if (g->dev < 0) { g->broken = 1; return 0; }
    }
    const size_t wg = mine_pfg_pad4((size_t)gq_row_bytes(x->tg, D)) * (size_t)I,
                 wu = mine_pfg_pad4((size_t)gq_row_bytes(x->tu, D)) * (size_t)I,
                 wd = mine_pfg_pad4((size_t)gq_row_bytes(x->td, I)) * (size_t)D;
    size_t want_R = (size_t)mine_pfg_env_int("MINE_PFG_ROWS", 8192, 256, 1 << 20);
    if (want_R < (size_t)S) want_R = (size_t)S;            /* one expert's rows always fit a batch */
    if (want_R > (size_t)S * K) want_R = (size_t)S * K;
    const size_t want_GU = (size_t)S, want_W = wg + wu + wd;
    const size_t want_ring = ((size_t)(x->eb_g + x->eb_u + x->eb_d) + 2 * MINE_AIO_ALIGN + MINE_AIO_ALIGN - 1) & ~(size_t)(MINE_AIO_ALIGN - 1);
    int ok = 1;
    if (g->capR < want_R) {
        coli_cuda_pipe_free(g->dev, g->dX); coli_cuda_pipe_free(g->dev, g->dY); free(g->hX); free(g->hY);
        g->dX = (float *)coli_cuda_pipe_alloc(g->dev, want_R * D * sizeof(float));
        g->dY = (float *)coli_cuda_pipe_alloc(g->dev, want_R * D * sizeof(float));
        g->hX = (float *)malloc(want_R * D * sizeof(float));
        g->hY = (float *)malloc(want_R * D * sizeof(float));
        ok = g->dX && g->dY && g->hX && g->hY;
        g->capR = ok ? want_R : 0;
    }
    if (ok && g->capGU < want_GU) {
        coli_cuda_pipe_free(g->dev, g->dG); coli_cuda_pipe_free(g->dev, g->dU);
        g->dG = (float *)coli_cuda_pipe_alloc(g->dev, want_GU * I * sizeof(float));
        g->dU = (float *)coli_cuda_pipe_alloc(g->dev, want_GU * I * sizeof(float));
        ok = g->dG && g->dU;
        g->capGU = ok ? want_GU : 0;
    }
    if (ok && g->capW < want_W) {
        coli_cuda_pipe_free(g->dev, g->dW);
        g->dW = (uint8_t *)coli_cuda_pipe_alloc(g->dev, want_W);
        ok = g->dW != NULL;
        g->capW = ok ? want_W : 0;
    }
    if (ok) { g->capWg = wg; g->capWu = wu; g->capWd = wd; g->offU = wg; g->offD = wg + wu; }
    if (ok && g->ring_cap < want_ring) {
        for (int i = 0; i < MINE_PFG_RING; i++) { mine_aio_free(g->ring[i]); g->ring[i] = NULL; }
        for (int i = 0; ok && i < MINE_PFG_RING; i++) ok = (g->ring[i] = (uint8_t *)mine_aio_alloc(want_ring)) != NULL;
        g->ring_cap = ok ? want_ring : 0;
    }
    if (!ok) {
        fprintf(stderr, "[pfg] device or host memory for %d-row prompt chunks refused: MINE_PFG off, the prompt's experts "
                        "on the CPU's batched path\n", S);
        mine_pfg_free_all();
        g->broken = 1;
    }
    return ok;
}

/* moe_ex asks before it collects the routing: this chunk's experts here? */
static int mine_pfg_able(Model *m, Layer *l, int layer, int S) {
    const int mn = mine_pfg_min_rows();
    if (!mn || S < mn || g_pfg.broken || !g_gguf) return 0;
    if (l->post_en || m->c.muse || mine_crude_mode() || qq_active()) return 0;   /* paths of their own */
    const GqExp *x = &m->gqx[layer];
    return x->packed != NULL && x->sg == NULL && x->su == NULL && x->sd == NULL;   /* per-expert scales: not here */
}

/* The routed experts of S rows (idx/val: S*K, -1 = none) into out (zeroed by the caller). 1 done. */
static int mine_pfg_run(Model *m, int layer, const float *x, int S, float *out, const int *idx, const float *val) {
    MinePfg *g = &g_pfg;
    Cfg *c = &m->c; const int D = q36_eh(c), I = c->inter, K = c->topk, E = c->n_experts;
    const GqExp *gx = &m->gqx[layer];
    if (!mine_pfg_ensure(m, layer, S)) return 0;
    const double t0 = tm_now();
    /* the uses sorted by expert: cnt[e+1]-cnt[e] rows from row cnt[e] */
    int *cnt = calloc((size_t)E + 1, sizeof(int)), *row = malloc(sizeof(int) * (size_t)S * K),
        *fill = malloc(sizeof(int) * (size_t)E), *list = malloc(sizeof(int) * (size_t)E);
    float *wt = malloc(sizeof(float) * (size_t)S * K);
    if (!cnt || !row || !fill || !list || !wt) { free(cnt); free(row); free(fill); free(list); free(wt); return 0; }
    for (int r = 0; r < S * K; r++) if (idx[r] >= 0 && idx[r] < E && val[r] != 0.f) cnt[idx[r] + 1]++;
    for (int e = 0; e < E; e++) cnt[e + 1] += cnt[e];
    memcpy(fill, cnt, sizeof(int) * (size_t)E);
    for (int r = 0; r < S * K; r++)
        if (idx[r] >= 0 && idx[r] < E && val[r] != 0.f) { const int p = fill[idx[r]]++; row[p] = r / K; wt[p] = val[r]; }
    int nu = 0;
    for (int e = 0; e < E; e++) if (cnt[e + 1] > cnt[e]) list[nu++] = e;

    MinePfgJob job;
    memset(&job, 0, sizeof job);
    job.m = m; job.layer = layer; job.list = list; job.n = nu;
    for (int s = 0; s < MINE_PFG_RING; s++) job.ready[s] = -1;
    const int nthr = mine_pfg_env_int("MINE_PFG_THREADS", 6, 1, 32);
    pthread_t th[32]; int nth = 0;
    for (int i = 0; i < nthr && i < nu; i++) if (pthread_create(&th[nth], NULL, mine_pfg_reader, &job) == 0) nth++;
    int ok = nth > 0;

    double t_wait = 0, t_gpu = 0;
    for (int p0 = 0; ok && p0 < nu; ) {
        /* a batch: experts from p0 while their rows fit the buffers */
        int p1 = p0; size_t rows = 0;
        while (p1 < nu) {
            const size_t n = (size_t)(cnt[list[p1] + 1] - cnt[list[p1]]);
            if (rows + n > g->capR && p1 > p0) break;
            rows += n; p1++;
        }
        const int r0 = cnt[list[p0]];   /* the batch's rows are contiguous in the sorted order */
        for (size_t r = 0; r < rows; r++) memcpy(g->hX + r * D, x + (size_t)row[r0 + r] * D, sizeof(float) * (size_t)D);
        double tg = tm_now();
        ok = coli_cuda_pipe_upload(g->dev, g->dX, g->hX, rows * D * sizeof(float));
        t_gpu += tm_now() - tg;
        for (int p = p0; ok && p < p1; p++) {
            const int e = list[p], s = p % MINE_PFG_RING, n = cnt[e + 1] - cnt[e];
            const double tw = tm_now();
            while (__atomic_load_n(&job.ready[s], __ATOMIC_ACQUIRE) != p) {
                if (__atomic_load_n(&job.err, __ATOMIC_ACQUIRE)) { ok = 0; break; }
                sched_yield();
            }
            t_wait += tm_now() - tw;
            if (!ok) break;
            tg = tm_now();
            const uint8_t *b = g->ring[s];
            ColiCudaTensor *tgt = NULL, *tut = NULL, *tdt = NULL;
            ok = coli_cuda_tensor_upload_at(&tgt, g->dW, g->capWg, b, 100 + gx->tg, D, I, g->dev) &&
                 coli_cuda_tensor_upload_at(&tut, g->dW + g->offU, g->capWu, b + gx->eb_g, 100 + gx->tu, D, I, g->dev) &&
                 coli_cuda_tensor_upload_at(&tdt, g->dW + g->offD, g->capWd, b + gx->eb_g + gx->eb_u, 100 + gx->td, I, D, g->dev);
            /* the host buffer is on the device now (blocking copies): the readers may reuse its slot */
            __atomic_store_n(&job.consumed, p + 1, __ATOMIC_RELEASE);
            const float *xe = g->dX + (size_t)(cnt[e] - r0) * D;
            ok = ok && coli_cuda_pipe_gemm(tgt, g->dG, xe, n) && coli_cuda_pipe_gemm(tut, g->dU, xe, n) &&
                 coli_cuda_pipe_silu_mul(g->dev, g->dG, g->dU, (size_t)n * I) &&
                 coli_cuda_pipe_gemm(tdt, g->dY + (size_t)(cnt[e] - r0) * D, g->dG, n);
            if (tgt) coli_cuda_tensor_free(tgt);
            if (tut) coli_cuda_tensor_free(tut);
            if (tdt) coli_cuda_tensor_free(tdt);
            t_gpu += tm_now() - tg;
        }
        if (ok) {
            tg = tm_now();
            ok = coli_cuda_pipe_download(g->dev, g->dY, g->hY, rows * D * sizeof(float));
            t_gpu += tm_now() - tg;
        }
        if (ok) for (size_t r = 0; r < rows; r++) {
            float *o = out + (size_t)row[r0 + r] * D; const float *y = g->hY + r * D; const float w = wt[r0 + r];
            for (int d = 0; d < D; d++) o[d] += w * y[d];
        }
        p0 = p1;
    }
    __atomic_store_n(&job.stop, 1, __ATOMIC_RELEASE);
    for (int i = 0; i < nth; i++) pthread_join(th[i], NULL);
    free(cnt); free(row); free(fill); free(list); free(wt);
    if (!ok) {
        g->fallbacks++;
        fprintf(stderr, "[pfg] layer %d: the device path failed; this layer on the CPU's batched path\n", layer);
        return 0;
    }
    g->t_read_wait += t_wait; g->t_gpu += t_gpu; g->t_total += tm_now() - t0;
    g->rows += S; g->experts += nu; g->layers++; g->nl = m->c.n_layers;
    if (layer == m->c.n_layers - 1) g->chunks++;
    return 1;
}

/* serve mode, before each DONE (and at exit): this turn's prompt share, then the books restart */
static void mine_pfg_report(FILE *f) {
    MinePfg *g = &g_pfg;
    if (!g->layers) return;
    const long long tok = g->nl > 0 ? g->rows / g->nl : g->rows;
    fprintf(f, "[pfg] prompt on the GPU: %lld tokens in %lld chunk(s), %lld layer steps (%.0f experts each): "
               "%.2f s, of it %.2f s device and %.2f s waiting for reads%s\n",
            tok, g->chunks, g->layers, (double)g->experts / g->layers, g->t_total / 1e3, g->t_gpu / 1e3, g->t_read_wait / 1e3,
            g->fallbacks ? " (some layers fell back to the CPU)" : "");
    g->t_read_wait = g->t_gpu = g->t_total = 0; g->rows = g->experts = g->layers = g->chunks = g->fallbacks = 0;
}
#else
static int mine_pfg_able(Model *m, Layer *l, int layer, int S) { (void)m; (void)l; (void)layer; (void)S; return 0; }
static int mine_pfg_run(Model *m, int layer, const float *x, int S, float *out, const int *idx, const float *val) {
    (void)m; (void)layer; (void)x; (void)S; (void)out; (void)idx; (void)val; return 0;
}
static void mine_pfg_report(FILE *f) { (void)f; }
#endif

#endif /* MINE_PFG_H */
