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
 * Overlap (MINE_PFG_OVERLAP, on by default with a DLL that has the coli_cuda_pfgx_* exports): the
 * ring and the row buffers are page-locked, and an expert's weights go up on a copy stream of their
 * own into one of MINE_PFG_WSLOTS (3) device staging slots while the default stream computes the
 * experts before it; events make an expert's kernels wait for its upload and an upload wait for
 * the kernels that last read its slot. Without it (an older DLL, pinning refused, or
 * MINE_PFG_OVERLAP=0) everything goes through the default stream with blocking copies, so an
 * upload into the staging area waits for the kernels that read it before.
 *
 * Grouped (MINE_PFG_GROUP experts a launch, default 8; 0 = the per-expert path above): with a DLL that has
 * coli_cuda_pfgm_* (sc_mmq_moe.cuh's tiled DP4A multiply for Q2_K..Q6_K, IQ2_XS, IQ3_XXS, IQ4_XS), x goes up once
 * a layer, each group of experts is one gate|up launch and one down launch, and the outputs are folded into the
 * layer's sums on the device (mine_pfg_grouped). A layer of another type takes the per-expert path.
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

#define MINE_PFG_RING 256  /* host buffers at most; nring of them in use (12; grouped: 3 groups, or MINE_PFG_AHEAD_MB's worth) */

typedef struct {
    int dev, broken;
    float *dX, *dY, *dG, *dU; size_t capR, capGU;   /* rows: routed rows a batch holds; GU: rows one expert holds */
    uint8_t *dW; size_t capW, offU, offD, capWg, capWu, capWd;   /* capW: one slot's bytes; dW holds nslots */
    int nslots, overlap;                                           /* overlap: 1 the copy stream's path, 0 the blocking one */
    float *hX, *hY; int pinned_x;                                 /* hX, hY page-locked */
    uint8_t *ring[MINE_PFG_RING]; size_t ring_cap; int pinned_ring, nring;
    /* the grouped path (coli_cuda_pfgm_*): grp experts a launch (0 off), x and the layer's sums on the device */
    int grp, ahead; size_t capS, capGR;
    float *dGU, *dOut; int8_t *dHq, *dXq; float *dHd, *dXd; int *dRow, *dPos; float *dWt;
    /* stats, reset by mine_pfg_report */
    double t_read_wait, t_gpu, t_total;   /* ms (tm_now) */ long long rows, experts, layers, chunks, fallbacks, ahead_hits; int nl;
} MinePfg;
static MinePfg g_pfg = { .dev = -1 };

/* one layer's reading job: experts in order (the used ones, or for a read ahead every expert of the layer), read
 * into the ring. It outlives mine_pfg_run on the grouped path: the readers go on to the next layer's experts while
 * the trunk computes its attention (mine_pfg_ahead), and the next call takes them where they are. */
typedef struct {
    Model *m; int layer; int *list; int n, full;   /* full: every expert, list[p] = p */
    int *pos;                         /* pos[e]: e's list position, -1 not in it */
    int next;                         /* the next list position a reader takes (atomic) */
    int consumed;                     /* positions the consumer is done with (atomic) */
    int ready[MINE_PFG_RING];         /* the list position a ring slot holds, -1 none (atomic) */
    int err, stop;                    /* atomic */
    pthread_t th[32]; int nth, active;
} MinePfgJob;
static MinePfgJob g_pj;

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
        for (int spin = 0; p - __atomic_load_n(&j->consumed, __ATOMIC_ACQUIRE) >= g_pfg.nring; spin++) {
            if (__atomic_load_n(&j->stop, __ATOMIC_ACQUIRE)) return NULL;
            if (spin < 64) sched_yield();
            else { struct timespec ts = {0, 200000}; nanosleep(&ts, NULL); }   /* a read ahead may wait long: not on a core */
        }
        const int s = p % g_pfg.nring;
        if (!mine_pfg_read_one(j->m, j->layer, j->list[p], g_pfg.ring[s], g_pfg.ring_cap)) {
            fprintf(stderr, "[pfg] reading layer %d expert %d failed\n", j->layer, j->list[p]);
            __atomic_store_n(&j->err, 1, __ATOMIC_RELEASE);
            break;
        }
        __atomic_store_n(&j->ready[s], p, __ATOMIC_RELEASE);
    }
    return NULL;
}

/* the job's readers stopped and joined */
static void mine_pfg_job_stop(void) {
    MinePfgJob *j = &g_pj;
    if (!j->active) return;
    __atomic_store_n(&j->stop, 1, __ATOMIC_RELEASE);
    for (int i = 0; i < j->nth; i++) pthread_join(j->th[i], NULL);
    j->nth = 0; j->active = 0;
}
/* a job for layer's experts: list[0..n) (NULL: every expert, a read ahead); 0 if no reader started */
static int mine_pfg_job_start(Model *m, int layer, const int *list, int n) {
    MinePfgJob *j = &g_pj;
    const int E = m->c.n_experts;
    mine_pfg_job_stop();
    if (!j->list) { j->list = malloc(sizeof(int) * (size_t)E); j->pos = malloc(sizeof(int) * (size_t)E); }
    if (!j->list || !j->pos || n < 1 || n > E) return 0;
    j->m = m; j->layer = layer; j->n = n; j->full = list == NULL;
    j->next = j->consumed = j->err = j->stop = 0;
    for (int e = 0; e < E; e++) j->pos[e] = -1;
    for (int p = 0; p < n; p++) { j->list[p] = list ? list[p] : p; j->pos[j->list[p]] = p; }
    for (int s = 0; s < MINE_PFG_RING; s++) j->ready[s] = -1;
    const int nthr = mine_pfg_env_int("MINE_PFG_THREADS", 6, 1, 32);
    for (int i = 0; i < nthr && i < n; i++) if (pthread_create(&j->th[j->nth], NULL, mine_pfg_reader, j) == 0) j->nth++;
    j->active = j->nth > 0;
    return j->active;
}

static void mine_pfg_unpin(void) {
    MinePfg *g = &g_pfg;
    if (g->pinned_x) { coli_cuda_host_unregister(g->hX); coli_cuda_host_unregister(g->hY); g->pinned_x = 0; }
    if (g->pinned_ring) { for (int i = 0; i < MINE_PFG_RING; i++) if (g->ring[i]) coli_cuda_host_unregister(g->ring[i]); g->pinned_ring = 0; }
}
static void mine_pfg_free_all(void) {
    MinePfg *g = &g_pfg;
    mine_pfg_job_stop();
    mine_pfg_unpin();
    if (g->dev >= 0) {
        coli_cuda_pipe_free(g->dev, g->dX); coli_cuda_pipe_free(g->dev, g->dY);
        coli_cuda_pipe_free(g->dev, g->dG); coli_cuda_pipe_free(g->dev, g->dU);
        coli_cuda_pipe_free(g->dev, g->dW);
        coli_cuda_pipe_free(g->dev, g->dGU); coli_cuda_pipe_free(g->dev, g->dOut); coli_cuda_pipe_free(g->dev, g->dHq);
        coli_cuda_pipe_free(g->dev, g->dXq); coli_cuda_pipe_free(g->dev, g->dRow);
    }
    g->dX = g->dY = g->dG = g->dU = NULL; g->dW = NULL;
    g->dGU = g->dOut = g->dHd = g->dXd = g->dWt = NULL; g->dHq = g->dXq = NULL; g->dRow = g->dPos = NULL; g->capS = g->capGR = 0;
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
    /* the overlap: asked for, and the DLL has it (an older one answers 0) */
    if (g->overlap == 0 && g->nslots == 0) {
        const char *ov = getenv("MINE_PFG_OVERLAP");
        g->overlap = !(ov && *ov == '0') && coli_cuda_pfgx_mark(g->dev, 0) ? 1 : -1;
        g->nslots = g->overlap > 0 ? mine_pfg_env_int("MINE_PFG_WSLOTS", 3, 2, 6) : 1;
        if (g->overlap < 0 && !(ov && *ov == '0'))
            fprintf(stderr, "[pfg] this CUDA build has no copy stream for experts (coli_cuda_pfgx_*): uploads wait for the kernels\n");
    }
    /* the grouped path: MINE_PFG_GROUP experts a launch (default 8, 0 off), with the copy stream and a DLL that has
     * coli_cuda_pfgm_* and coli_cuda_pfgx_done; the ring holds three groups (one sending, one filling, one read ahead) */
    /* the ring's buffers hold the largest expert of any layer (a read ahead fills them with the next layer's) */
    size_t maxe = 0;
    for (int l = 0; l < c->n_layers; l++) {
        const GqExp *q = &m->gqx[l];
        if (q->packed && (size_t)(q->eb_g + q->eb_u + q->eb_d) > maxe) maxe = (size_t)(q->eb_g + q->eb_u + q->eb_d);
    }
    const size_t want_ring = (maxe + 2 * MINE_AIO_ALIGN + MINE_AIO_ALIGN - 1) & ~(size_t)(MINE_AIO_ALIGN - 1);
    /* the ring: three groups on the grouped path, or MINE_PFG_AHEAD_MB of host memory (default 160; 0 = no read
     * ahead of the next layer) if that is more */
    if (g->nring == 0) {
        const int G = mine_pfg_env_int("MINE_PFG_GROUP", 8, 0, 13);
        g->grp = g->overlap > 0 && G > 0 && coli_cuda_pfgm_has(100 + 12) && coli_cuda_pfgx_done(g->dev, 0) && coli_cuda_pfgx_reuse(g->dev, 0) ? G : 0;
        const size_t ah = (size_t)mine_pfg_env_int("MINE_PFG_AHEAD_MB", 160, 0, 4096) * 1048576 / want_ring;
        g->ahead = g->grp && ah >= (size_t)(6 * g->grp);   /* fewer: a layer's used experts may lie further apart than the ring */
        g->nring = !g->grp ? 12 : ah > (size_t)(3 * g->grp) ? (ah < MINE_PFG_RING ? (int)ah : MINE_PFG_RING) : 3 * g->grp;
    }
    int ok = 1;
    if (g->capR < want_R) {
        if (g->pinned_x) { coli_cuda_host_unregister(g->hX); coli_cuda_host_unregister(g->hY); g->pinned_x = 0; }
        coli_cuda_pipe_free(g->dev, g->dX); coli_cuda_pipe_free(g->dev, g->dY); free(g->hX); free(g->hY);
        g->dX = (float *)coli_cuda_pipe_alloc(g->dev, want_R * D * sizeof(float));
        g->dY = (float *)coli_cuda_pipe_alloc(g->dev, want_R * D * sizeof(float));
        g->hX = (float *)malloc(want_R * D * sizeof(float));
        g->hY = (float *)malloc(want_R * D * sizeof(float));
        ok = g->dX && g->dY && g->hX && g->hY;
        g->capR = ok ? want_R : 0;
        /* page-locked: the rows go up and down at the bus's speed (a refusal leaves them pageable) */
        if (ok && g->overlap > 0) g->pinned_x = coli_cuda_host_register(g->hX, want_R * D * sizeof(float)) &&
                                                (coli_cuda_host_register(g->hY, want_R * D * sizeof(float)) || (coli_cuda_host_unregister(g->hX), 0));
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
        const int ns = g->grp && 3 * g->grp > g->nslots ? 3 * g->grp : g->nslots;   /* the grouped path: 3 groups of slots */
        g->dW = (uint8_t *)coli_cuda_pipe_alloc(g->dev, want_W * (size_t)ns);
        ok = g->dW != NULL;
        g->capW = ok ? want_W : 0;
    }
    if (ok) { g->capWg = wg; g->capWu = wu; g->capWd = wd; g->offU = wg; g->offD = wg + wu; }
    if (ok && g->ring_cap < want_ring) {
        mine_pfg_job_stop();   /* no reader may write into a ring being replaced */
        if (g->pinned_ring) { for (int i = 0; i < MINE_PFG_RING; i++) if (g->ring[i]) coli_cuda_host_unregister(g->ring[i]); g->pinned_ring = 0; }
        for (int i = 0; i < MINE_PFG_RING; i++) { mine_aio_free(g->ring[i]); g->ring[i] = NULL; }
        for (int i = 0; ok && i < g->nring; i++) ok = (g->ring[i] = (uint8_t *)mine_aio_alloc(want_ring)) != NULL;
        g->ring_cap = ok ? want_ring : 0;
        if (ok && g->overlap > 0) {   /* the copy stream reads the ring itself: it must be page-locked to be asynchronous */
            int k = 0;
            while (k < g->nring && coli_cuda_host_register(g->ring[k], want_ring)) k++;
            g->pinned_ring = k == g->nring;
            if (!g->pinned_ring) for (int i = 0; i < k; i++) coli_cuda_host_unregister(g->ring[i]);
        }
    }
    /* the grouped path's device buffers: gate|up outputs and down's int8 input for a batch's rows; x's int8, the
     * layer's sums and the routing for S rows. Refused: the per-expert path instead */
    if (ok && g->grp && g->capGR < g->capR) {
        coli_cuda_pipe_free(g->dev, g->dGU); coli_cuda_pipe_free(g->dev, g->dHq);
        g->dGU = (float *)coli_cuda_pipe_alloc(g->dev, g->capR * 2 * I * sizeof(float));
        g->dHq = (int8_t *)coli_cuda_pipe_alloc(g->dev, g->capR * I + g->capR * (I / 32) * sizeof(float) + 16);
        g->dHd = g->dHq ? (float *)(g->dHq + ((g->capR * I + 15) & ~(size_t)15)) : NULL;
        g->capGR = g->dGU && g->dHq ? g->capR : 0;
    }
    if (ok && g->grp && g->capGR && g->capS < (size_t)S) {
        coli_cuda_pipe_free(g->dev, g->dXq); coli_cuda_pipe_free(g->dev, g->dOut); coli_cuda_pipe_free(g->dev, g->dRow);
        g->dXq = (int8_t *)coli_cuda_pipe_alloc(g->dev, (size_t)S * D + (size_t)S * (D / 32) * sizeof(float) + 16);
        g->dXd = g->dXq ? (float *)(g->dXq + (((size_t)S * D + 15) & ~(size_t)15)) : NULL;
        g->dOut = (float *)coli_cuda_pipe_alloc(g->dev, (size_t)S * D * sizeof(float));
        g->dRow = (int *)coli_cuda_pipe_alloc(g->dev, (size_t)S * K * 3 * sizeof(int));
        g->dPos = g->dRow ? g->dRow + (size_t)S * K : NULL;
        g->dWt = g->dRow ? (float *)(g->dRow + (size_t)2 * S * K) : NULL;
        g->capS = g->dXq && g->dOut && g->dRow ? (size_t)S : 0;
    }
    if (ok && g->grp && (!g->capGR || !g->capS)) {
        fprintf(stderr, "[pfg] device memory for the grouped experts refused: one expert a launch\n");
        coli_cuda_pipe_free(g->dev, g->dGU); coli_cuda_pipe_free(g->dev, g->dHq); coli_cuda_pipe_free(g->dev, g->dXq);
        coli_cuda_pipe_free(g->dev, g->dOut); coli_cuda_pipe_free(g->dev, g->dRow);
        g->dGU = g->dOut = g->dHd = g->dXd = g->dWt = NULL; g->dHq = g->dXq = NULL; g->dRow = g->dPos = NULL;
        g->capGR = g->capS = 0; g->grp = 0;
    }
    if (!ok) {
        fprintf(stderr, "[pfg] device or host memory for %d-row prompt chunks refused: MINE_PFG off, the prompt's experts "
                        "on the CPU's batched path\n", S);
        mine_pfg_free_all();
        g->broken = 1;
    }
    return ok;
}

/* the read ahead's ring (MINE_PFG_AHEAD_MB of page-locked host memory) is held only while a prompt is read: decoding
 * gets the memory back (the next prompt's first chunk allocates it again) */
static void mine_pfg_ring_drop(void) {
    MinePfg *g = &g_pfg;
    if (g_pj.active) mine_pfg_job_stop();
    if (!g->ahead || !g->ring_cap) return;
    if (g->pinned_ring) { for (int i = 0; i < MINE_PFG_RING; i++) if (g->ring[i]) coli_cuda_host_unregister(g->ring[i]); g->pinned_ring = 0; }
    for (int i = 0; i < MINE_PFG_RING; i++) { mine_aio_free(g->ring[i]); g->ring[i] = NULL; }
    g->ring_cap = 0;
}
/* moe_ex asks before it collects the routing: this chunk's experts here? */
static int mine_pfg_able(Model *m, Layer *l, int layer, int S) {
    const int mn = mine_pfg_min_rows();
    if (S < mn || g_pfg.broken) mine_pfg_ring_drop();   /* decoding: the read ahead stops and its ring goes back to the host */
    if (!mn || S < mn || g_pfg.broken || !g_gguf) return 0;
    if (l->post_en || m->c.muse || mine_crude_mode() || qq_active()) return 0;   /* paths of their own */
    const GqExp *x = &m->gqx[layer];
    return x->packed != NULL && x->sg == NULL && x->su == NULL && x->sd == NULL;   /* per-expert scales: not here */
}

/* mine_pfg_run's grouped path (g->grp experts a launch, sc_mmq_moe.cuh): x goes up once and is quantized once;
 * per batch of experts whose rows fit capR, the experts in groups of g->grp: each group's weights go up on the
 * copy stream into one of 3 groups of staging slots (after the kernels that last read those slots: pfgx_reuse),
 * then one gate|up launch, silu*up, one down launch; a batch's outputs are folded into the layer's sums on the
 * device (each row's uses in k order), and the sums come down once and are added into out. The host never
 * waits for the kernels inside a layer, only for the uploads that free the ring's buffers. */
static int mine_pfg_grouped(Model *m, int layer, const float *x, int S, float *out, const int *idx, const float *val,
                            const int *cnt, const int *row, const int *list, int nu, MinePfgJob *job, double *t_wait, double *t_gpu) {
    MinePfg *g = &g_pfg;
    Cfg *c = &m->c; const int D = q36_eh(c), I = c->inter, K = c->topk, E = c->n_experts, G = g->grp;
    const GqExp *gx = &m->gqx[layer];
    /* where each use sits in the sorted order (-1: none), for the fold */
    int *pos = malloc(sizeof(int) * (size_t)S * K), *fill = malloc(sizeof(int) * (size_t)E);
    if (!pos || !fill) { free(pos); free(fill); return 0; }
    memcpy(fill, cnt, sizeof(int) * (size_t)E);
    for (int r = 0; r < S * K; r++) pos[r] = idx[r] >= 0 && idx[r] < E && val[r] != 0.f ? fill[idx[r]]++ : -1;
    free(fill);
    double tg = tm_now();
    int ok = coli_cuda_pipe_upload(g->dev, g->dX, x, (size_t)S * D * sizeof(float)) &&
             coli_cuda_pipe_upload(g->dev, g->dRow, row, sizeof(int) * (size_t)cnt[E]) &&
             coli_cuda_pipe_upload(g->dev, g->dPos, pos, sizeof(int) * (size_t)S * K) &&
             coli_cuda_pipe_upload(g->dev, g->dWt, val, sizeof(float) * (size_t)S * K) &&
             coli_cuda_pfgm_xq(g->dev, g->dX, S, D, g->dXq, g->dXd);
    *t_gpu += tm_now() - tg;
    free(pos);
    int gi = 0, first = 1;   /* gi: the layer's groups queued so far */
    for (int p0 = 0; ok && p0 < nu; ) {
        int p1 = p0; size_t rows = 0;
        while (p1 < nu) {
            const size_t n = (size_t)(cnt[list[p1] + 1] - cnt[list[p1]]);
            if (rows + n > g->capR && p1 > p0) break;
            rows += n; p1++;
        }
        const int r0 = cnt[list[p0]];
        for (int q0 = p0; ok && q0 < p1; q0 += G, gi++) {
            const int q1 = q0 + G < p1 ? q0 + G : p1, k = gi % 3;
            const void *w[16]; int rr[17];
            ok = coli_cuda_pfgx_reuse(g->dev, k);
            for (int p = q0; ok && p < q1; p++) {
                const int e = list[p], q = job->pos[e], s = q % g->nring;
                const double tw = tm_now();
                while (__atomic_load_n(&job->ready[s], __ATOMIC_ACQUIRE) != q) {
                    if (__atomic_load_n(&job->err, __ATOMIC_ACQUIRE)) { ok = 0; break; }
                    sched_yield();
                }
                *t_wait += tm_now() - tw;
                if (!ok) break;
                uint8_t *dst = g->dW + ((size_t)k * G + (size_t)(p - q0)) * g->capW;
                const uint8_t *b = g->ring[s];
                ColiCudaTensor *t1 = NULL, *t2 = NULL, *t3 = NULL;
                ok = coli_cuda_pfgx_upload(&t1, dst, g->capWg, b, 100 + gx->tg, D, I, g->dev) &&
                     coli_cuda_pfgx_upload(&t2, dst + g->offU, g->capWu, b + gx->eb_g, 100 + gx->tu, D, I, g->dev) &&
                     coli_cuda_pfgx_upload(&t3, dst + g->offD, g->capWd, b + gx->eb_g + gx->eb_u, 100 + gx->td, I, D, g->dev);
                if (t1) coli_cuda_tensor_free(t1);
                if (t2) coli_cuda_tensor_free(t2);
                if (t3) coli_cuda_tensor_free(t3);
                w[p - q0] = dst; rr[p - q0] = cnt[e] - r0;
            }
            if (!ok) break;
            rr[q1 - q0] = cnt[list[q1 - 1] + 1] - r0;
            tg = tm_now();
            ok = coli_cuda_pfgx_mark(g->dev, k) && coli_cuda_pfgx_gate(g->dev, k) &&
                 coli_cuda_pfgm_group(g->dev, q1 - q0, w, g->offD, 100 + gx->tg, 100 + gx->td, D, I, rr, g->dRow + r0,
                                      g->dXq, g->dXd, g->dGU, g->dHq, g->dHd, g->dY) &&
                 coli_cuda_pfgx_done(g->dev, k);
            /* the group before has left its ring buffers once its uploads were sent */
            if (ok && gi > 0) { ok = coli_cuda_pfgx_sent(g->dev, (gi - 1) % 3); if (ok) __atomic_store_n(&job->consumed, job->pos[list[q0]], __ATOMIC_RELEASE); }
            *t_gpu += tm_now() - tg;
        }
        ok = ok && coli_cuda_pfgm_combine(g->dev, g->dY, g->dPos, g->dWt, K, D, S, r0, r0 + (int)rows, g->dOut, first);
        first = 0;
        p0 = p1;
    }
    tg = tm_now();
    if (ok && gi > 0) { ok = coli_cuda_pfgx_sent(g->dev, (gi - 1) % 3); if (ok) __atomic_store_n(&job->consumed, job->n, __ATOMIC_RELEASE); }
    ok = ok && coli_cuda_pipe_download(g->dev, g->dOut, g->hY, (size_t)S * D * sizeof(float));
    *t_gpu += tm_now() - tg;
    if (ok) for (size_t i = 0; i < (size_t)S * D; i++) out[i] += g->hY[i];
    return ok;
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

    /* the readers: already on this layer (the read ahead the layer before started), or from here */
    MinePfgJob *job = &g_pj;
    int ok = job->active && job->full && job->layer == layer && !__atomic_load_n(&job->err, __ATOMIC_ACQUIRE);
    if (ok) g->ahead_hits++;
    else ok = mine_pfg_job_start(m, layer, list, nu);

    double t_wait = 0, t_gpu = 0;
    const int lap = g->overlap > 0 && g->pinned_ring && g->nslots >= 2;   /* the copy stream's path */
    const int grouped = g->grp && g->pinned_ring && gx->tg == gx->tu && coli_cuda_pfgm_has(100 + gx->tg) &&
                        coli_cuda_pfgm_has(100 + gx->td) && D % 256 == 0 && I % 256 == 0;
    if (grouped) ok = ok && mine_pfg_grouped(m, layer, x, S, out, idx, val, cnt, row, list, nu, job, &t_wait, &t_gpu);
    else for (int p0 = 0; ok && p0 < nu; ) {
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
            const int e = list[p], q = job->pos[e], s = q % g->nring, n = cnt[e + 1] - cnt[e];
            const double tw = tm_now();
            while (__atomic_load_n(&job->ready[s], __ATOMIC_ACQUIRE) != q) {
                if (__atomic_load_n(&job->err, __ATOMIC_ACQUIRE)) { ok = 0; break; }
                sched_yield();
            }
            t_wait += tm_now() - tw;
            if (!ok) break;
            tg = tm_now();
            const uint8_t *b = g->ring[s];
            ColiCudaTensor *tgt = NULL, *tut = NULL, *tdt = NULL;
            const float *xe = g->dX + (size_t)(cnt[e] - r0) * D;
            if (lap) {
                /* the copy stream: into slot k once the kernels that last read it are done (their
                 * release), the default stream's kernels after it (the gate) */
                const int k = p % g->nslots;
                uint8_t *w = g->dW + (size_t)k * g->capW;
                ok = coli_cuda_pfgx_upload(&tgt, w, g->capWg, b, 100 + gx->tg, D, I, g->dev) &&
                     coli_cuda_pfgx_upload(&tut, w + g->offU, g->capWu, b + gx->eb_g, 100 + gx->tu, D, I, g->dev) &&
                     coli_cuda_pfgx_upload(&tdt, w + g->offD, g->capWd, b + gx->eb_g + gx->eb_u, 100 + gx->td, I, D, g->dev) &&
                     coli_cuda_pfgx_mark(g->dev, k) && coli_cuda_pfgx_gate(g->dev, k);
                ok = ok && coli_cuda_pipe_gemm(tgt, g->dG, xe, n) && coli_cuda_pipe_gemm(tut, g->dU, xe, n) &&
                     coli_cuda_pipe_silu_mul(g->dev, g->dG, g->dU, (size_t)n * I) &&
                     coli_cuda_pipe_gemm(tdt, g->dY + (size_t)(cnt[e] - r0) * D, g->dG, n) &&
                     coli_cuda_pfgx_release(g->dev, k);
                /* the expert before has left its ring slot (its upload was queued first): the readers may reuse it */
                if (ok && p > p0) { ok = coli_cuda_pfgx_sent(g->dev, (p - 1) % g->nslots); if (ok) __atomic_store_n(&job->consumed, job->pos[list[p - 1]] + 1, __ATOMIC_RELEASE); }
            } else {
                ok = coli_cuda_tensor_upload_at(&tgt, g->dW, g->capWg, b, 100 + gx->tg, D, I, g->dev) &&
                     coli_cuda_tensor_upload_at(&tut, g->dW + g->offU, g->capWu, b + gx->eb_g, 100 + gx->tu, D, I, g->dev) &&
                     coli_cuda_tensor_upload_at(&tdt, g->dW + g->offD, g->capWd, b + gx->eb_g + gx->eb_u, 100 + gx->td, I, D, g->dev);
                /* the host buffer is on the device now (blocking copies): the readers may reuse its slot */
                __atomic_store_n(&job->consumed, q + 1, __ATOMIC_RELEASE);
                ok = ok && coli_cuda_pipe_gemm(tgt, g->dG, xe, n) && coli_cuda_pipe_gemm(tut, g->dU, xe, n) &&
                     coli_cuda_pipe_silu_mul(g->dev, g->dG, g->dU, (size_t)n * I) &&
                     coli_cuda_pipe_gemm(tdt, g->dY + (size_t)(cnt[e] - r0) * D, g->dG, n);
            }
            if (tgt) coli_cuda_tensor_free(tgt);
            if (tut) coli_cuda_tensor_free(tut);
            if (tdt) coli_cuda_tensor_free(tdt);
            t_gpu += tm_now() - tg;
        }
        if (ok) {
            tg = tm_now();
            /* the download waits for the batch's kernels (the legacy stream); the last expert's
             * ring slot is free once its upload has been sent */
            ok = coli_cuda_pipe_download(g->dev, g->dY, g->hY, rows * D * sizeof(float));
            if (ok && lap) { ok = coli_cuda_pfgx_sent(g->dev, (p1 - 1) % g->nslots); if (ok) __atomic_store_n(&job->consumed, job->pos[list[p1 - 1]] + 1, __ATOMIC_RELEASE); }
            t_gpu += tm_now() - tg;
        }
        if (ok) for (size_t r = 0; r < rows; r++) {
            float *o = out + (size_t)row[r0 + r] * D; const float *y = g->hY + r * D; const float w = wt[r0 + r];
            for (int d = 0; d < D; d++) o[d] += w * y[d];
        }
        p0 = p1;
    }
    /* the readers go on to the next layer's experts (every one, in order) while the trunk computes it; or stop */
    const int nx = (layer + 1) % m->c.n_layers;
    if (ok && grouped && g->ahead && m->gqx[nx].packed) mine_pfg_job_start(m, nx, NULL, E);
    else mine_pfg_job_stop();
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
    mine_pfg_job_stop();   /* the prompt is read: a read ahead of the next layer 0 stops (decoding reads its own) */
    if (!g->layers) return;
    const long long tok = g->nl > 0 ? g->rows / g->nl : g->rows;
    fprintf(f, "[pfg] prompt on the GPU: %lld tokens in %lld chunk(s), %lld layer steps (%.0f experts each): "
               "%.2f s, of it %.2f s device and %.2f s waiting for reads%s%s%s\n",
            tok, g->chunks, g->layers, (double)g->experts / g->layers, g->t_total / 1e3, g->t_gpu / 1e3, g->t_read_wait / 1e3,
            g->fallbacks ? " (some layers fell back to the CPU)" : "",
            g->overlap > 0 && g->pinned_ring ? " [uploads overlapped]" : " [blocking uploads]", g->grp ? " [grouped]" : "");
    if (g->ahead) fprintf(f, "[pfg] %lld of %lld layer steps found their experts read ahead (%d host buffers)\n", g->ahead_hits, g->layers, g->nring);
    g->t_read_wait = g->t_gpu = g->t_total = 0; g->rows = g->experts = g->layers = g->chunks = g->fallbacks = g->ahead_hits = 0;
}
#else
static int mine_pfg_able(Model *m, Layer *l, int layer, int S) { (void)m; (void)l; (void)layer; (void)S; return 0; }
static int mine_pfg_run(Model *m, int layer, const float *x, int S, float *out, const int *idx, const float *val) {
    (void)m; (void)layer; (void)x; (void)S; (void)out; (void)idx; (void)val; return 0;
}
static void mine_pfg_report(FILE *f) { (void)f; }
#endif

#endif /* MINE_PFG_H */
