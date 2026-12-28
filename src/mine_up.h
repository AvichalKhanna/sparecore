/* mine_up.h: MINE_CRUDE=5, the low-bit base with Q3 upgrades (2026-12-12).
 *
 * The model the engine runs (SNAP) is a low-bit GGUF made from the original weights (bartowski's
 * IQ2_XXS/IQ2_XS): the normal path (VRAM tier, RAM cache, CPU kernels) computes every expert from it.
 * For each token and layer the heaviest MINE_UP_C experts, and any whose router weight is at least
 * MINE_UP_W, are taken out of that path and computed instead from a better GGUF (MINE_UP_GGUF, our
 * Q3_K_M) on the CPU, through an LRU RAM cache of MINE_UP_MB, while the GPU computes its residents.
 * MINE_UP_CONF: no upgrade for a layer step whose top router weight is at least this (the router is
 * confident; the low-bit copy is trusted there).
 *
 * Included from mine_crude.h; uses gq_matmul (ggml_quants.h) and mine_gguf_experts.h. */
#ifndef MINE_UP_H
#define MINE_UP_H

#define MINE_GGUF_EXPERTS_IMPLEMENTATION
#include "mine_gguf_experts.h"

#define MINE_UP_NT 8

static struct {
    int on, L, E, D, I, c;
    float w, conf;
    MineExpertMap map;
    FILE *fh[MINE_UP_NT];
    size_t slot_bytes;
    int nslot, nused;
    uint8_t *ram;
    int *slot_of, *owner;
    unsigned long long *stamp, clock;
    int pend, np, pe[64]; float pw[64]; const float *px; int pl;   /* this layer step's upgrades, run by mine_up_run */
    float *acc, *g, *u, *y;
    long long steps, n_up, n_hit, n_miss, n_fail, n_conf_skip;
    double t_read, t_cpu;
    /* MINE_UP_DELAY=d (quality simulation of a background upgrade): the step keeps the base copy's output
     * w*E_base(x); the correction w*(E_q3(x) - E_base(x)) is added to the MoE output of layer
     * min(l+d, L-1) instead, as if the Q3 copy arrived d layers late. One-row steps only (decode); a
     * multi-row step upgrades in place as before. The base expert is recomputed on the CPU from SNAP. */
    int delay; MineExpertMap bmap; FILE *fhb; uint8_t *bbuf; float *yb, *dring; unsigned char *dhas;
    long long n_delayed, n_bfail;
} g_up;
static int g_up_rows = 1;   /* rows of the current MoE step, set by qwen36.c */

#ifdef COLI_CUDA
#include "backend_cuda.h"   /* guarded; the engine includes it later too */
/* The GPU Q3 tier (MINE_UP_VGB): Q3 copies of the most-upgraded experts in VRAM slots, handed to the
 * tier's own group for the step (qt_zgpu_add) in place of their low-bit copy. An expert's score rises
 * by 1 each time it is an upgrade pick and decays by MINE_UP_DECAY a token; it is promoted (read by the
 * loader thread, uploaded at the next layer step) at MINE_UP_PROM, and a resident is evicted only when
 * its score is under MINE_UP_EVICT or under half the newcomer's: easy to come in, hard to go out. MINE_UP_SCORE: the scores, kept
 * across runs, so the VRAM starts warm. MINE_UP_FALLBACK: 0 keep the low-bit copy, 1 Q3 on the CPU
 * (disk on a miss), 2 Q3 on the CPU only if the RAM cache holds it (default). */
#define MINE_UPV_NB 8
static int mine_up_read(FILE *f, int layer, int e, uint8_t *dst);
static struct {
    int on, tried, dev, nslot, nused, put_max, fallback;
    size_t cap[3], slot;
    uint8_t *base;
    int *slot_of, *owner;
    ColiCudaTensor *(*t)[3];
    float *score, prom, evict, decay;
    char *queued;
    FILE *f;
    pthread_t th; pthread_mutex_t mx; pthread_cond_t cv; int stop;
    int rq[1024], rq_h, rq_t;
    uint8_t *buf[MINE_UPV_NB]; int buf_ti[MINE_UPV_NB], bfree[MINE_UPV_NB], nbfree, rdy[MINE_UPV_NB], nrdy;
    long long gpu_up, cpu_up, keep2, promoted, evicted, refused, loads, read_fail, tokens;
    double t_upload;
    const char *score_path;
} g_upv;

static void *mine_upv_loader(void *arg) {
    (void)arg;
    pthread_mutex_lock(&g_upv.mx);
    for (;;) {
        while (!g_upv.stop && (g_upv.rq_h == g_upv.rq_t || !g_upv.nbfree)) pthread_cond_wait(&g_upv.cv, &g_upv.mx);
        if (g_upv.stop) break;
        const int ti = g_upv.rq[g_upv.rq_h++ % 1024], b = g_upv.bfree[--g_upv.nbfree];
        pthread_mutex_unlock(&g_upv.mx);
        const int ok = mine_up_read(g_upv.f, ti / g_up.E, ti % g_up.E, g_upv.buf[b]);
        pthread_mutex_lock(&g_upv.mx);
        if (ok) { g_upv.buf_ti[b] = ti; g_upv.rdy[g_upv.nrdy++] = b; g_upv.loads++; }
        else { g_upv.bfree[g_upv.nbfree++] = b; g_upv.queued[ti] = 0; g_upv.read_fail++; }
    }
    pthread_mutex_unlock(&g_upv.mx);
    return NULL;
}

static void mine_upv_ask(int ti) {
    if (g_upv.queued[ti]) return;
    pthread_mutex_lock(&g_upv.mx);
    if (g_upv.rq_t - g_upv.rq_h < 1024) { g_upv.rq[g_upv.rq_t++ % 1024] = ti; g_upv.queued[ti] = 1; pthread_cond_signal(&g_upv.cv); }
    pthread_mutex_unlock(&g_upv.mx);
}

/* a slot for ti: a free one, or the lowest-scored resident if it is under MINE_UP_EVICT and under ti */
static int mine_upv_slot_for(int ti) {
    if (g_upv.nused < g_upv.nslot) return g_upv.nused++;
    int v = -1; float vs = 1e30f;
    for (int s = 0; s < g_upv.nslot; s++) { const float sc = g_upv.score[g_upv.owner[s]]; if (sc < vs) { vs = sc; v = s; } }
    if (v < 0 || !(vs < g_upv.evict || 2.f * vs < g_upv.score[ti])) return -1;   /* under the floor, or half the newcomer's score */
    const int old = g_upv.owner[v];
    for (int w = 0; w < 3; w++) { coli_cuda_tensor_free(g_upv.t[v][w]); g_upv.t[v][w] = NULL; }
    g_upv.slot_of[old] = -1; g_upv.owner[v] = -1; g_upv.evicted++;
    return v;
}

static int mine_upv_upload(int ti, const uint8_t *src) {
    const int s = mine_upv_slot_for(ti);
    if (s < 0) { g_upv.refused++; return 0; }
    const MineExpertMap *mp = &g_up.map;
    const int l = ti / g_up.E;
    uint8_t *d = g_upv.base + (size_t)s * g_upv.slot;
    const int io[3][2] = { { g_up.D, g_up.I }, { g_up.D, g_up.I }, { g_up.I, g_up.D } };
    size_t so = 0, dofs = 0;
    for (int w = 0; w < 3; w++) {
        if (!coli_cuda_tensor_upload_at(&g_upv.t[s][w], d + dofs, g_upv.cap[w], src + so, 100 + (int)mp->t[l][w].ggml_type, io[w][0], io[w][1], g_upv.dev)) {
            for (int q = 0; q < 3; q++) if (g_upv.t[s][q]) { coli_cuda_tensor_free(g_upv.t[s][q]); g_upv.t[s][q] = NULL; }
            if (s == g_upv.nused - 1) g_upv.nused--; else g_upv.owner[s] = -1;
            g_upv.refused++;
            return 0;
        }
        so += (size_t)mp->t[l][w].bytes; dofs += g_upv.cap[w];
    }
    g_upv.slot_of[ti] = s; g_upv.owner[s] = ti; g_upv.promoted++;
    return 1;
}

/* the RAM cache keeps a copy of what is promoted: the fast fallback once VRAM lets it go */
static void mine_up_ram_put(int ti, const uint8_t *src);

static void mine_upv_drain(void) {
    int b[MINE_UPV_NB], n = 0;
    pthread_mutex_lock(&g_upv.mx);
    while (g_upv.nrdy && n < g_upv.put_max) b[n++] = g_upv.rdy[--g_upv.nrdy];
    pthread_mutex_unlock(&g_upv.mx);
    if (!n) return;
    const double t0 = now_s();
    for (int i = 0; i < n; i++) {
        const int ti = g_upv.buf_ti[b[i]];
        if (g_upv.slot_of[ti] < 0) { mine_upv_upload(ti, g_upv.buf[b[i]]); if (g_upv.fallback == 2) mine_up_ram_put(ti, g_upv.buf[b[i]]); }
        g_upv.queued[ti] = 0;
    }
    g_upv.t_upload += now_s() - t0;
    pthread_mutex_lock(&g_upv.mx);
    for (int i = 0; i < n; i++) g_upv.bfree[g_upv.nbfree++] = b[i];
    pthread_cond_signal(&g_upv.cv);
    pthread_mutex_unlock(&g_upv.mx);
}

/* warm start: the saved scores' best, read in parallel and uploaded before the first step */
static void mine_upv_warm(void) {
    const size_t n = (size_t)g_up.L * g_up.E;
    FILE *f = g_upv.score_path ? fopen(g_upv.score_path, "rb") : NULL;
    if (!f) return;
    const int ok = fread(g_upv.score, sizeof(float), n, f) == n;
    fclose(f);
    if (!ok) { memset(g_upv.score, 0, n * sizeof(float)); return; }
    int *ord = malloc(n * sizeof(int)); if (!ord) return;
    for (size_t i = 0; i < n; i++) ord[i] = (int)i;
    for (size_t i = 1; i < n; i++) { const int t = ord[i]; size_t j = i; while (j > 0 && g_upv.score[ord[j - 1]] < g_upv.score[t]) { ord[j] = ord[j - 1]; j--; } ord[j] = t; }
    int want = g_upv.nslot; while (want > 0 && g_upv.score[ord[want - 1]] <= 0.f) want--;
    const double t0 = now_s();
    uint8_t *tmp = malloc((size_t)MINE_UP_NT * g_up.slot_bytes);
    int done = 0;
    for (int i0 = 0; tmp && i0 < want; i0 += MINE_UP_NT) {
        const int m = want - i0 < MINE_UP_NT ? want - i0 : MINE_UP_NT; int okr[MINE_UP_NT];
        #pragma omp parallel for num_threads(m) schedule(static, 1)
        for (int q = 0; q < m; q++) okr[q] = mine_up_read(g_up.fh[q], ord[i0 + q] / g_up.E, ord[i0 + q] % g_up.E, tmp + (size_t)q * g_up.slot_bytes);
        for (int q = 0; q < m; q++) if (okr[q]) done += mine_upv_upload(ord[i0 + q], tmp + (size_t)q * g_up.slot_bytes);
    }
    free(tmp); free(ord);
    fprintf(stderr, "[mine] upgrade GPU tier: warm start %d Q3 experts from %s in %.1f s\n", done, g_upv.score_path, now_s() - t0);
}

static void mine_upv_open(void) {
    const double gb = getenv("MINE_UP_VGB") && *getenv("MINE_UP_VGB") ? atof(getenv("MINE_UP_VGB")) : 0.0;
    if (gb <= 0.0) return;
    const MineExpertMap *mp = &g_up.map;
    for (int l = 0; l < g_up.L; l++) for (int w = 0; w < 3; w++) {
        const size_t rows = (size_t)mp->t[l][w].ne[1], rb = (size_t)mp->t[l][w].bytes / rows;
        const size_t c = ((rb + 3) / 4 * 4 * rows + 255) / 256 * 256;
        if (c > g_upv.cap[w]) g_upv.cap[w] = c;
    }
    g_upv.slot = g_upv.cap[0] + g_upv.cap[1] + g_upv.cap[2];
    g_upv.nslot = (int)(gb * 1073741824.0 / (double)g_upv.slot);
    g_upv.dev = qt_zgpu_device();
    if (g_upv.dev < 0) { fprintf(stderr, "[mine] upgrade GPU tier: the expert tier is not on one device; Q3 upgrades stay on the CPU\n"); return; }
    g_upv.base = g_upv.nslot > 0 ? coli_cuda_pipe_alloc(g_upv.dev, (size_t)g_upv.nslot * g_upv.slot) : NULL;
    const size_t n = (size_t)g_up.L * g_up.E;
    g_upv.slot_of = malloc(n * sizeof(int)); g_upv.owner = malloc((size_t)g_upv.nslot * sizeof(int));
    g_upv.t = calloc((size_t)g_upv.nslot, sizeof(*g_upv.t)); g_upv.score = calloc(n, sizeof(float)); g_upv.queued = calloc(n, 1);
    g_upv.f = fopen(getenv("MINE_UP_GGUF"), "rb");
    int okb = 1;
    for (int b = 0; b < MINE_UPV_NB; b++) { g_upv.buf[b] = malloc(g_up.slot_bytes); okb &= g_upv.buf[b] != NULL; g_upv.bfree[b] = b; }
    g_upv.nbfree = MINE_UPV_NB;
    if (!g_upv.base || !g_upv.slot_of || !g_upv.owner || !g_upv.t || !g_upv.score || !g_upv.queued || !g_upv.f || !okb) {
        fprintf(stderr, "[mine] upgrade GPU tier: could not reserve %.2f GB of VRAM (%d slots, VRAM %s) or its host side; Q3 upgrades stay on the CPU\n", gb, g_upv.nslot, g_upv.base ? "ok" : "refused");
        return;
    }
    setvbuf(g_upv.f, NULL, _IONBF, 0);
    for (size_t i = 0; i < n; i++) g_upv.slot_of[i] = -1;
    for (int s = 0; s < g_upv.nslot; s++) g_upv.owner[s] = -1;
    g_upv.put_max = mine_cr_envi("MINE_UP_PUT", 2); if (g_upv.put_max > MINE_UPV_NB) g_upv.put_max = MINE_UPV_NB;
    g_upv.fallback = mine_cr_envi("MINE_UP_FALLBACK", 2);
    { const char *e = getenv("MINE_UP_PROM"); g_upv.prom = e && *e ? (float)atof(e) : 2.f; }
    { const char *e = getenv("MINE_UP_EVICT"); g_upv.evict = e && *e ? (float)atof(e) : 1.f; }
    { const char *e = getenv("MINE_UP_DECAY"); g_upv.decay = e && *e ? (float)atof(e) : 0.98f; }
    g_upv.score_path = getenv("MINE_UP_SCORE");
    pthread_mutex_init(&g_upv.mx, NULL); pthread_cond_init(&g_upv.cv, NULL);
    if (pthread_create(&g_upv.th, NULL, mine_upv_loader, NULL)) { fprintf(stderr, "[mine] upgrade GPU tier: no loader thread; off\n"); return; }
    g_upv.on = 1;
    fprintf(stderr, "[mine] upgrade GPU tier: %d Q3 slots in %.2f GB of VRAM (%.2f MB each); promote at score %.1f, evict under %.1f, decay %.3f a token; fallback %d\n",
            g_upv.nslot, gb, g_upv.slot / 1048576.0, g_upv.prom, g_upv.evict, g_upv.decay, g_upv.fallback);
    mine_upv_warm();
}
static int g_up_qt;   /* set by qwen36.c around the tier path's mine_crude_begin: only there does the next qt_issue_mode take what qt_zgpu_add offers */
#endif

static void mine_up_open(const Model *m) {
    const char *p = getenv("MINE_UP_GGUF");
    MineExpertMap *mp = &g_up.map;
    if (!p || !*p || mine_expert_map_load(mp, p)) {
        fprintf(stderr, "[mine] upgrade: MINE_UP_GGUF=%s unreadable (%s); MINE_CRUDE off\n", p ? p : "(unset)", p && *p ? mp->err : "unset");
        mine_crude_set_mode(0);
        return;
    }
    g_up.L = m->c.n_layers; g_up.E = m->c.n_experts; g_up.D = q36_eh(&m->c); g_up.I = m->c.inter;
    if (mp->n_layers != g_up.L || mp->n_experts != g_up.E) {
        fprintf(stderr, "[mine] upgrade: %s has %d layers x %d experts, the model %d x %d; MINE_CRUDE off\n", p, mp->n_layers, mp->n_experts, g_up.L, g_up.E);
        mine_crude_set_mode(0);
        return;
    }
    for (int l = 0; l < g_up.L; l++) {
        const size_t b = (size_t)mine_expert_bytes(mp, l);
        if (b > g_up.slot_bytes) g_up.slot_bytes = b;
    }
    for (int t = 0; t < MINE_UP_NT; t++) {
        g_up.fh[t] = fopen(p, "rb");
        if (!g_up.fh[t]) { fprintf(stderr, "[mine] upgrade: cannot open %s; MINE_CRUDE off\n", p); mine_crude_set_mode(0); return; }
        setvbuf(g_up.fh[t], NULL, _IONBF, 0);
    }
    g_up.c = mine_cr_envi("MINE_UP_C", 1);
    { const char *e = getenv("MINE_UP_W"); g_up.w = e && *e ? (float)atof(e) : 0.f; }
    { const char *e = getenv("MINE_UP_CONF"); g_up.conf = e && *e ? (float)atof(e) : 0.f; }
    const double mb = (double)mine_cr_envi("MINE_UP_MB", 600);
    g_up.nslot = (int)(mb * 1048576.0 / (double)g_up.slot_bytes);
    if (g_up.nslot < 8) g_up.nslot = 8;
    const size_t n = (size_t)g_up.L * g_up.E;
    g_up.ram = malloc((size_t)g_up.nslot * g_up.slot_bytes);
    g_up.slot_of = malloc(n * sizeof(int));
    g_up.owner = malloc((size_t)g_up.nslot * sizeof(int));
    g_up.stamp = calloc((size_t)g_up.nslot, sizeof(unsigned long long));
    g_up.acc = malloc((size_t)g_up.D * sizeof(float));
    g_up.y = malloc((size_t)g_up.D * sizeof(float));
    g_up.g = malloc((size_t)g_up.I * sizeof(float));
    g_up.u = malloc((size_t)g_up.I * sizeof(float));
    if (!g_up.ram || !g_up.slot_of || !g_up.owner || !g_up.stamp || !g_up.acc || !g_up.y || !g_up.g || !g_up.u) {
        fprintf(stderr, "[mine] upgrade: out of RAM for a %.0f MB cache; MINE_CRUDE off\n", mb);
        mine_crude_set_mode(0);
        return;
    }
    for (size_t i = 0; i < n; i++) g_up.slot_of[i] = -1;
    for (int s = 0; s < g_up.nslot; s++) g_up.owner[s] = -1;
    g_up.delay = mine_cr_envi("MINE_UP_DELAY", 0);
    if (g_up.delay > 0) {
        const char *sp = getenv("SNAP");
        size_t bb = 0;
        if (!sp || mine_expert_map_load(&g_up.bmap, sp) || g_up.bmap.n_layers != g_up.L || g_up.bmap.n_experts != g_up.E) {
            fprintf(stderr, "[mine] upgrade: MINE_UP_DELAY needs SNAP to be the base GGUF (%s); delay off\n", sp ? sp : "unset");
            g_up.delay = 0;
        } else {
            for (int l = 0; l < g_up.L; l++) { const size_t b = (size_t)mine_expert_bytes(&g_up.bmap, l); if (b > bb) bb = b; }
            g_up.fhb = fopen(sp, "rb");
            g_up.bbuf = malloc(bb); g_up.yb = malloc((size_t)g_up.D * sizeof(float));
            g_up.dring = calloc((size_t)g_up.L * g_up.D, sizeof(float)); g_up.dhas = calloc((size_t)g_up.L, 1);
            if (!g_up.fhb || !g_up.bbuf || !g_up.yb || !g_up.dring || !g_up.dhas) { fprintf(stderr, "[mine] upgrade: MINE_UP_DELAY setup failed; delay off\n"); g_up.delay = 0; }
            else { setvbuf(g_up.fhb, NULL, _IONBF, 0);
                   fprintf(stderr, "[mine] upgrade: corrections arrive %d layer(s) late (MINE_UP_DELAY, quality simulation)\n", g_up.delay); }
        }
    }
    g_up.on = 1;
    fprintf(stderr, "[mine] upgrade (MINE_CRUDE=5): the model's experts are the base; the heaviest %d a layer step%s%s run from %s on the CPU, "
                    "RAM cache %d experts (%.0f MB, %.2f MB each)\n", g_up.c, g_up.w > 0 ? " (and any at or above MINE_UP_W)" : "",
            g_up.conf > 0 ? ", skipped where the router is confident (MINE_UP_CONF)" : "", p, g_up.nslot, mb, g_up.slot_bytes / 1048576.0);
}

/* take the heaviest out of the normal path; 2 when mine_up_run has work (mine_crude_end adds g_up.acc) */
static int mine_up_begin(int layer, int *idx, float *val, const int *ord, int n, const float *xs) {
    if (!g_up.on) return 0;
    g_up.steps++;
    if (g_up.conf > 0.f && n && val[ord[0]] >= g_up.conf) { g_up.n_conf_skip++; return 0; }
    g_up.np = 0;
#ifdef COLI_CUDA
    if (!g_upv.tried && g_up_qt) { g_upv.tried = 1; mine_upv_open(); }   /* the device is up once the tier runs */
    const int gpu = g_upv.on && g_up_qt;
    if (g_upv.on && layer == 0) {   /* a token: the scores decay */
        const size_t nn = (size_t)g_up.L * g_up.E;
        for (size_t i = 0; i < nn; i++) g_upv.score[i] *= g_upv.decay;
        g_upv.tokens++;
    }
    if (gpu) mine_upv_drain();
#endif
    for (int i = 0; i < n && g_up.np < 64; i++) {
        const int k = ord[i];
        if (i < g_up.c || (g_up.w > 0.f && val[k] >= g_up.w)) {
#ifdef COLI_CUDA
            if (g_upv.on) {
                const int ti = layer * g_up.E + idx[k];
                g_upv.score[ti] += 1.f;
                const int vs = g_upv.slot_of[ti];
                if (gpu && vs >= 0 && qt_zgpu_add(k, g_upv.t[vs][0], g_upv.t[vs][1], g_upv.t[vs][2])) { idx[k] = -1; g_upv.gpu_up++; continue; }
                if (gpu && g_upv.score[ti] >= g_upv.prom) mine_upv_ask(ti);
                if (g_upv.fallback == 0 || (g_upv.fallback == 2 && g_up.slot_of[ti] < 0)) { g_upv.keep2++; continue; }
                g_upv.cpu_up++;
            }
#endif
            g_up.pe[g_up.np] = idx[k]; g_up.pw[g_up.np++] = val[k];
            idx[k] = -1;
        }
    }
    if (!g_up.np) return 0;
    g_up.pend = 1; g_up.px = xs; g_up.pl = layer;
    return 2;
}

static int mine_up_victim(void) {
    if (g_up.nused < g_up.nslot) return g_up.nused++;
    int v = 0;
    for (int s = 1; s < g_up.nslot; s++) if (g_up.stamp[s] < g_up.stamp[v]) v = s;
    return v;
}

static int mine_up_read(FILE *f, int layer, int e, uint8_t *dst) {
    const MineExpertMap *mp = &g_up.map;
    for (int w = 0; w < 3; w++) {
        const size_t b = (size_t)mp->t[layer][w].bytes;
        if (mine_cr_fseek(f, (long long)mine_expert_off(mp, layer, e, w), SEEK_SET) || fread(dst, 1, b, f) != b) return 0;
        dst += b;
    }
    return 1;
}

static void mine_up_ram_put(int ti, const uint8_t *src) {
    if (g_up.slot_of[ti] >= 0) return;
    const int s = mine_up_victim();
    if (g_up.owner[s] >= 0) g_up.slot_of[g_up.owner[s]] = -1;
    g_up.owner[s] = ti; g_up.slot_of[ti] = s; g_up.stamp[s] = ++g_up.clock;
    memcpy(g_up.ram + (size_t)s * g_up.slot_bytes, src, g_up.slot_bytes);
}

/* the pending upgrades: read the misses (in parallel), then each expert's gate, up, SiLU, down into acc */
static void mine_up_run(void) {
    if (!g_up.pend) return;
    g_up.pend = 0;
    const int layer = g_up.pl, E = g_up.E, D = g_up.D, I = g_up.I;
    const MineExpertMap *mp = &g_up.map;
    int sl[64], miss[64], nm = 0, ok[64];
    const double t0 = now_s();
    for (int j = 0; j < g_up.np; j++) {
        const int ti = layer * E + g_up.pe[j];
        int s = g_up.slot_of[ti];
        if (s >= 0) { g_up.n_hit++; }
        else {
            s = mine_up_victim();
            if (g_up.owner[s] >= 0) g_up.slot_of[g_up.owner[s]] = -1;
            g_up.owner[s] = ti; g_up.slot_of[ti] = s;
            miss[nm++] = j; g_up.n_miss++;
        }
        g_up.stamp[s] = ++g_up.clock;
        sl[j] = s; ok[j] = 1;
    }
    if (nm) {
        #pragma omp parallel for num_threads(nm < MINE_UP_NT ? nm : MINE_UP_NT) schedule(static, 1)
        for (int q = 0; q < nm; q++) {
            const int j = miss[q];
            ok[j] = mine_up_read(g_up.fh[omp_get_thread_num() % MINE_UP_NT], layer, g_up.pe[j], g_up.ram + (size_t)sl[j] * g_up.slot_bytes);
        }
    }
    const double t1 = now_s();
    memset(g_up.acc, 0, (size_t)D * sizeof(float));
    const int tg = (int)mp->t[layer][MINE_GATE].ggml_type, tu = (int)mp->t[layer][MINE_UP].ggml_type, td = (int)mp->t[layer][MINE_DOWN].ggml_type;
    const size_t bg = (size_t)mp->t[layer][MINE_GATE].bytes, bu = (size_t)mp->t[layer][MINE_UP].bytes;
    for (int j = 0; j < g_up.np; j++) {
        if (!ok[j]) {   /* a failed read leaves the slot empty; the step loses this expert, counted */
            const int ti = layer * E + g_up.pe[j];
            g_up.slot_of[ti] = -1; g_up.owner[sl[j]] = -1; g_up.stamp[sl[j]] = 0;
            g_up.n_fail++;
            continue;
        }
        const uint8_t *b = g_up.ram + (size_t)sl[j] * g_up.slot_bytes;
        if (gq_matmul(g_up.g, g_up.px, b, tg, 1, D, I) || gq_matmul(g_up.u, g_up.px, b + bg, tu, 1, D, I)) { g_up.n_fail++; continue; }
        for (int i = 0; i < I; i++) { const float v = g_up.g[i]; g_up.g[i] = v / (1.f + expf(-v)) * g_up.u[i]; }
        if (gq_matmul(g_up.y, g_up.g, b + bg + bu, td, 1, I, D)) { g_up.n_fail++; continue; }
        const float w = g_up.pw[j];
        if (g_up.delay > 0 && g_up_rows == 1) {   /* the base copy now, the difference d layers later */
            const MineExpertMap *bm = &g_up.bmap;
            const size_t xg = (size_t)bm->t[layer][MINE_GATE].bytes, xu = (size_t)bm->t[layer][MINE_UP].bytes;
            const uint8_t *q = g_up.bbuf; int okb = 1;
            for (int w3 = 0; w3 < 3 && okb; w3++) {
                const size_t nb = (size_t)bm->t[layer][w3].bytes;
                okb = !mine_cr_fseek(g_up.fhb, (long long)mine_expert_off(bm, layer, g_up.pe[j], w3), SEEK_SET)
                      && fread(g_up.bbuf + (w3 == 0 ? 0 : w3 == 1 ? xg : xg + xu), 1, nb, g_up.fhb) == nb;
            }
            okb = okb && !gq_matmul(g_up.g, g_up.px, q, (int)bm->t[layer][MINE_GATE].ggml_type, 1, D, I)
                      && !gq_matmul(g_up.u, g_up.px, q + xg, (int)bm->t[layer][MINE_UP].ggml_type, 1, D, I);
            if (okb) {
                for (int i = 0; i < I; i++) { const float v = g_up.g[i]; g_up.g[i] = v / (1.f + expf(-v)) * g_up.u[i]; }
                okb = !gq_matmul(g_up.yb, g_up.g, q + xg + xu, (int)bm->t[layer][MINE_DOWN].ggml_type, 1, I, D);
            }
            if (okb) {
                int tl = layer + g_up.delay; if (tl > g_up.L - 1) tl = g_up.L - 1;
                float *dr = g_up.dring + (size_t)tl * D;
                for (int d = 0; d < D; d++) g_up.acc[d] += w * g_up.yb[d];
                if (tl == layer) for (int d = 0; d < D; d++) g_up.acc[d] += w * (g_up.y[d] - g_up.yb[d]);
                else { for (int d = 0; d < D; d++) dr[d] += w * (g_up.y[d] - g_up.yb[d]); g_up.dhas[tl] = 1; g_up.n_delayed++; }
                g_up.n_up++;
                continue;
            }
            g_up.n_bfail++;   /* the base copy failed: upgrade in place */
        }
        for (int d = 0; d < D; d++) g_up.acc[d] += w * g_up.y[d];
        g_up.n_up++;
    }
    g_up.t_read += t1 - t0; g_up.t_cpu += now_s() - t1;
}

static void mine_up_report(FILE *f) {
    if (!g_up.on || !g_up.steps) return;
    const double s = (double)g_up.steps;
    fprintf(f, "[mine] upgrade: %.2f Q3 experts a layer step (%lld in all), RAM cache hits %lld / misses %lld (%.0f%% hit), %lld failed, "
               "%lld steps skipped as confident; %.3f ms reading + %.3f ms computing a layer step (%.1f + %.1f s)\n",
            g_up.n_up / s, g_up.n_up, g_up.n_hit, g_up.n_miss, g_up.n_hit + g_up.n_miss ? 100.0 * g_up.n_hit / (g_up.n_hit + g_up.n_miss) : 0.0,
            g_up.n_fail, g_up.n_conf_skip, 1e3 * g_up.t_read / s, 1e3 * g_up.t_cpu / s, g_up.t_read, g_up.t_cpu);
    if (g_up.delay > 0)
        fprintf(f, "[mine] upgrade delay: %lld corrections added %d layer(s) late, %lld base-copy failures (upgraded in place)\n",
                g_up.n_delayed, g_up.delay, g_up.n_bfail);
#ifdef COLI_CUDA
    if (g_upv.on) {
        const long long tot = g_upv.gpu_up + g_upv.cpu_up + g_upv.keep2;
        fprintf(f, "[mine] upgrade GPU tier: of %lld upgrade picks %.0f%% Q3 on the GPU, %.0f%% Q3 on the CPU, %.0f%% kept low-bit; %d/%d slots used, "
                   "%lld promoted, %lld evicted, %lld refused, %lld loads (%lld failed), %.1f s uploading\n",
                tot, tot ? 100.0 * g_upv.gpu_up / tot : 0.0, tot ? 100.0 * g_upv.cpu_up / tot : 0.0, tot ? 100.0 * g_upv.keep2 / tot : 0.0,
                g_upv.nused, g_upv.nslot, g_upv.promoted, g_upv.evicted, g_upv.refused, g_upv.loads, g_upv.read_fail, g_upv.t_upload);
        FILE *sf = g_upv.score_path ? fopen(g_upv.score_path, "wb") : NULL;
        if (sf) { fwrite(g_upv.score, sizeof(float), (size_t)g_up.L * g_up.E, sf); fclose(sf); }
    }
#endif
}

#endif /* MINE_UP_H */
