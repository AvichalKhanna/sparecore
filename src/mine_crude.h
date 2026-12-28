/* mine_crude.h: crude copies of experts in VRAM, full quality only for the important ones
 * (MINE_CRUDE, idea #4 of 2026-12-11, and the user's tiered layout on top of it).
 *
 *   MINE_CRUDE=1        each token's MINE_CRUDE_FULL (default 3) heaviest experts by router weight
 *                       run at full quality as always (VRAM tier if resident, else the RAM cache,
 *                       else the disk, on the CPU); the others run from their crude copy on the
 *                       GPU (tools/make_crude_gpu.py: ~0.65 bits/weight, 2.37 GB for Qwen3-30B-A3B),
 *                       on the crude stream while the CPU works. MINE_CRUDE_FILE names the file.
 *   MINE_CRUDE=2        the same split, but the others are dropped and the kept weights
 *                       renormalised: what skipping them gives, to compare against the copies.
 *   MINE_CRUDE=3        tiered (the user's layout, 2026-12-11). Usage ranks per layer come from
 *                       MINE_TIER_RANK (tools/make_tier_rank.py, from results/heat.json):
 *                         disk : every expert at full Q3 (as always)
 *                         VRAM : the most-used at Q3 (the expert tier, whatever it holds), the
 *                                next MINE_TIER_VCRUDE ranks (default 64) as crude copies, from
 *                                rank MINE_TIER_VSKIP (default: about what the tier holds a layer)
 *                         RAM  : the cache's Q3 experts, and the next MINE_TIER_RCRUDE ranks
 *                                (default 0) as crude copies the CPU computes
 *                       A token's expert runs at full quality when it is among the MINE_CRUDE_FULL
 *                       heaviest or has router weight >= MINE_TIER_WFULL, or when its Q3 copy is
 *                       in VRAM, or in RAM (MINE_TIER_RAM=1, default), or it is one of the hot
 *                       ranks below the crude band. Else it runs from a crude copy if it has one,
 *                       else it is dropped and the computed experts' weights are renormalised.
 *                       The signal is free: router weights and residency, never a recompute.
 *                       Correction stages (MINE_CRUDE_FILE2, _FILE3; tools/make_crude_stages.py):
 *                       the first MINE_TIER_VSTAGED ranks of the VRAM band (default 24) keep every
 *                       stage (1.95 bits with 3), the next MINE_TIER_VCRUDE (default 52) stage 1.
 *                       MINE_TIER_PRUNE=1: a static prune instead; ranks past the bands are
 *                       always dropped (with MINE_TIER_VCRUDE=0: keep the MINE_TIER_VSKIP most used).
 *
 * The crude copies' VRAM comes out of the expert tier's allowance (qt_reserve_crude), so the
 * total stays what CUDA_EXPERT_GB allows. All modes take the per-layer path (the device-routed
 * chain is off, as with cache routing). Lossy by design. Include inside qwen36.c after the tier
 * and before main. */
#ifndef MINE_CRUDE_H
#define MINE_CRUDE_H

#ifdef _WIN32
#define mine_cr_fseek _fseeki64
#else
#define mine_cr_fseek fseeko
#endif

typedef struct {
    char *path;
    int L, E, D, I, BD, NC, GGU, GDN;
    size_t rec, books, bytes;          /* books: one stage's pair; bytes: the device arena (NS pairs of books + the VRAM records) */
    int NS;                            /* stages the arena holds books for: the crude file, then MINE_CRUDE_FILE2.. (correction stages) */
    char *spath[8];                    /* the stage files, spath[0] = path */
    int ready, failed;
    /* MINE_CRUDE=3 */
    long long *tab;                    /* [L*E]: arena offset of the expert's first record, -1 when none */
    uint8_t *nst;                      /* [L*E]: records it has there (its stages, back to back) */
    long long *rtab;                   /* [L*E]: offset into ram, -1 when none */
    uint8_t *ram;                      /* the RAM crude records */
    uint16_t *rank;                    /* [L*E]: usage rank in its layer, 0 = most used */
    float *bk;                         /* the two books as floats, for the CPU path */
    int vskip, v3, vn, rn, ramfull, prune;
    int pool_slots, dyn_put;           /* MINE_CRUDE=4: correction slots, uploads a layer step */
    int s0;                            /* first stage a slot holds (1: stage 1 of every expert is in VRAM; 0: none is, slots hold every stage) */
    int dyn_miss, heavy_pool;
    int dyn_now, now_max, now_thr;
    int noq3, dyn_ns, hot_rank;        /* quality emulation of the no-Q3 layout: MINE_DYN_NOQ3, MINE_DYN_NS stages for the rest, MINE_DYN_HOT ranks keep every stage */     /* MINE_DYN_NOW: a non-top expert outside VRAM is fetched into the pool now (RAM / OS file cache / disk) and runs on the GPU */          /* MINE_DYN_MISS; MINE_DYN_HEAVYPOOL: a heavy expert only on disk runs from the pool when it is there */
    size_t pool;                       /* the pool's arena offset */   /* bands: [vskip, +v3) every stage in VRAM, [.., +vn) stage 1 in VRAM, [.., +rn) stage 1 in RAM */
    float wfull;
} MineCrude;
static MineCrude g_crude;
static Model *g_crude_m;
static double g_cr_t_iss, g_cr_t_take;   /* seconds in the GPU issue (staging + launches) and in the take (the wait) */
static long long g_cr_heavy_pool;   /* MINE_CRUDE=4: heavy experts run from the pool instead of the disk */
static long long g_cr_steps, g_cr_crude, g_cr_full, g_cr_dropped, g_cr_res, g_cr_ramfull, g_cr_rcrude, g_cr_staged;

static int mine_crude_full(void) {
    static int n = -1;
    if (n < 0) {
        const char *e = getenv("MINE_CRUDE_FULL");
        n = e && *e ? atoi(e) : 3;
        if (n < 0) n = 0;
        if (n > 32) n = 32;
    }
    return n;
}
static int mine_cr_envi(const char *k, int d) { const char *e = getenv(k); return e && *e ? atoi(e) : d; }

static float mine_cr_h2f(uint16_t h) {
    const uint32_t s = (uint32_t)(h & 0x8000) << 16, ex = (h >> 10) & 31, mt = h & 1023;
    uint32_t u;
    if (ex == 0) {
        if (!mt) u = s;
        else { int e2 = -1; uint32_t m2 = mt; do { e2++; m2 <<= 1; } while (!(m2 & 1024)); u = s | ((uint32_t)(127 - 15 - e2) << 23) | ((m2 & 1023) << 13); }
    } else if (ex == 31) u = s | 0x7F800000u | (mt << 13);
    else u = s | ((ex + 112) << 23) | (mt << 13);
    float f; memcpy(&f, &u, 4); return f;
}

#define MINE_CRUDE_HDR 44   /* "CRD1" + 10 int32 */

/* MINE_TIER_RANK: "TRK1", int32 L, E, then uint16 rank[L][E] (0 = most used in the layer) */
static uint16_t *mine_cr_load_rank(const char *p, int L, int E) {
    FILE *f = p && *p ? fopen(p, "rb") : NULL;
    char mg[4]; int32_t h[2];
    uint16_t *r = NULL;
    if (f && fread(mg, 1, 4, f) == 4 && !memcmp(mg, "TRK1", 4) && fread(h, 4, 2, f) == 2 && h[0] == L && h[1] == E) {
        r = malloc((size_t)L * E * 2);
        if (r && fread(r, 2, (size_t)L * E, f) != (size_t)L * E) { free(r); r = NULL; }
    }
    if (f) fclose(f);
    return r;
}

/* main(), before the tier sizes itself: the file's header, and its bytes kept out of the tier */
#include "mine_up.h"   /* MINE_CRUDE=5: low-bit base, Q3 upgrades */

static void mine_crude_open(const Model *m) {
    const int mode = mine_crude_mode();
    if (mode == 5) { mine_up_open(m); return; }
    if (mode != 1 && mode != 3 && mode != 4) return;
    g_crude_m = (Model *)m;
    const char *p = getenv("MINE_CRUDE_FILE");
    FILE *f = p && *p ? fopen(p, "rb") : NULL;
    int32_t h[10]; char mg[4];
    if (!f || fread(mg, 1, 4, f) != 4 || memcmp(mg, "CRD1", 4) || fread(h, 4, 10, f) != 10 || h[0] != 1) {
        fprintf(stderr, "[mine] crude: MINE_CRUDE_FILE=%s is not a crude expert file (tools/make_crude_gpu.py); MINE_CRUDE off\n", p ? p : "(unset)");
        if (f) fclose(f);
        mine_crude_set_mode(0);
        return;
    }
    MineCrude c = {0};
    c.L = h[1]; c.E = h[2]; c.D = h[3]; c.I = h[4]; c.BD = h[5]; c.NC = h[6]; c.GGU = h[7]; c.GDN = h[8]; c.rec = (size_t)(uint32_t)h[9];
    if (c.L != m->c.n_layers || c.E != m->c.n_experts || c.D != q36_eh(&m->c) || c.I != m->c.inter) {
        fprintf(stderr, "[mine] crude: %s is for another model (%d layers, %d experts, %dx%d); MINE_CRUDE off\n", p, c.L, c.E, c.D, c.I);
        fclose(f);
        mine_crude_set_mode(0);
        return;
    }
    c.books = (size_t)2 * c.NC * c.BD * 2;
    c.NS = 1;
    if (mode >= 3)   /* correction stages: MINE_CRUDE_FILE2, MINE_CRUDE_FILE3, .. (tools/make_crude_stages.py), each a CRD1 file of this shape */
        for (int st = 2; st <= 8; st++) {
            char k[32]; snprintf(k, sizeof k, "MINE_CRUDE_FILE%d", st);
            const char *sp = getenv(k);
            if (!sp || !*sp) break;
            FILE *g = fopen(sp, "rb");
            int32_t h2[10]; char m2[4];
            const int good = g && fread(m2, 1, 4, g) == 4 && !memcmp(m2, "CRD1", 4) && fread(h2, 4, 10, g) == 10 && !memcmp(h, h2, sizeof h);
            if (g) fclose(g);
            if (!good) { fprintf(stderr, "[mine] tiered: %s=%s is not a stage file for %s; stages from it on left out\n", k, sp, p); break; }
            c.spath[c.NS++] = strdup(sp);
        }
    if (mode == 1) {
        fclose(f);
        c.vn = c.E;
        c.bytes = c.books + (size_t)c.L * c.E * c.rec;
    } else if (mode == 4) {   /* stage 1 of every expert, then a pool of slots for the corrections */
        fclose(f);
        if (c.NS < 2) { fprintf(stderr, "[mine] dynamic: no stage files (MINE_CRUDE_FILE2..); MINE_CRUDE off\n"); mine_crude_set_mode(0); return; }
        c.vn = c.E;
        c.s0 = mine_cr_envi("MINE_DYN_S1", 1) ? 1 : 0;   /* 0: the user's layout, VRAM split between the Q3 tier and the pool */
        const int ps = c.NS - c.s0;
        const char *pg = getenv("MINE_DYN_GB");
        const double gb = pg && *pg ? atof(pg) : (c.s0 ? 0.55 : 1.0);
        c.pool_slots = (int)(gb * 1e9 / ((double)ps * c.rec));
        if (c.pool_slots < 8) c.pool_slots = 8;
        c.pool = (size_t)c.NS * c.books + (c.s0 ? (size_t)c.L * c.E * c.rec : 0);
        c.bytes = c.pool + (size_t)c.pool_slots * ps * c.rec;
        c.dyn_put = mine_cr_envi("MINE_DYN_PUT", 2);
        c.ramfull = mine_cr_envi("MINE_TIER_RAM", c.s0 ? 0 : 1);
        c.dyn_miss = mine_cr_envi("MINE_DYN_MISS", 0);   /* s0 = 0, an expert nowhere fast: 0 dropped, 1 full from disk */
        c.heavy_pool = mine_cr_envi("MINE_DYN_HEAVYPOOL", 0);   /* measured: +5% ppl for +8% speed */
        c.dyn_now = mine_cr_envi("MINE_DYN_NOW", 1);
        c.noq3 = mine_cr_envi("MINE_DYN_NOQ3", 0);
        c.dyn_ns = mine_cr_envi("MINE_DYN_NS", c.NS);
        if (c.dyn_ns < 1) c.dyn_ns = 1;
        if (c.dyn_ns > c.NS) c.dyn_ns = c.NS;
        c.hot_rank = mine_cr_envi("MINE_DYN_HOT", 0);
        if (c.hot_rank > 0 && !(c.rank = mine_cr_load_rank(getenv("MINE_TIER_RANK"), c.L, c.E))) c.hot_rank = 0;
        if (c.noq3) { c.ramfull = 0; c.now_max = 16; }
        c.now_max = mine_cr_envi("MINE_DYN_NOWMAX", 8);
        c.now_thr = mine_cr_envi("MINE_DYN_NOWT", 6);
        if (c.now_max < 0) c.now_max = 0;
        if (c.now_max > 16) c.now_max = 16;
        if (c.now_thr < 1) c.now_thr = 1;
        if (c.now_thr > 16) c.now_thr = 16;
        { const char *w = getenv("MINE_TIER_WFULL"); c.wfull = w && *w ? (float)atof(w) : 2.f; }
        if (c.s0)
            fprintf(stderr, "[mine] dynamic: stage 1 of every expert in VRAM (%.2f GB) + %d slots for all %d stages (%.2f GB, ~%d a layer), "
                            "filled from disk as experts are used, LRU; up to %d uploads a layer step; full quality for the %d heaviest%s\n",
                    (double)c.L * c.E * c.rec / 1e9, c.pool_slots, c.NS, (double)c.pool_slots * ps * c.rec / 1e9, c.pool_slots / c.L,
                    c.dyn_put, mine_crude_full(), c.ramfull ? " and RAM-cached experts" : "");
        else
            fprintf(stderr, "[mine] dynamic (VRAM Q3 tier + 1.95-bit pool): %d slots of %.2f bits (%.2f GB, ~%d a layer), the rest of the allowance for Q3; "
                            "order: the %d heaviest full, VRAM Q3, 1.95-bit pool, RAM-cached Q3, else %s\n",
                    c.pool_slots, 0.65 * c.NS, (double)c.pool_slots * ps * c.rec / 1e9, c.pool_slots / c.L, mine_crude_full(),
                    c.dyn_miss ? "full from disk" : "dropped (its corrections fetched for next time)");
    } else {
        c.rank = mine_cr_load_rank(getenv("MINE_TIER_RANK"), c.L, c.E);
        if (!c.rank) {
            fprintf(stderr, "[mine] tiered: MINE_TIER_RANK=%s is not a rank file for this model (tools/make_tier_rank.py); MINE_CRUDE off\n",
                    getenv("MINE_TIER_RANK") ? getenv("MINE_TIER_RANK") : "(unset)");
            fclose(f);
            mine_crude_set_mode(0);
            return;
        }
        c.v3 = c.NS > 1 ? mine_cr_envi("MINE_TIER_VSTAGED", 24) : 0;
        if (c.v3 < 0) c.v3 = 0;
        if (c.v3 > c.E) c.v3 = c.E;
        c.vn = mine_cr_envi("MINE_TIER_VCRUDE", c.NS > 1 ? 52 : 64);
        if (c.vn < 0) c.vn = 0;
        if (c.v3 + c.vn > c.E) c.vn = c.E - c.v3;
        c.bytes = (size_t)c.NS * c.books + (size_t)c.L * ((size_t)c.v3 * c.NS + c.vn) * c.rec;
        /* the hot ranks the Q3 tier will hold: what is left of the allowance over a Q3 expert's bytes */
        const char *ge = getenv("CUDA_EXPERT_GB");
        const double allow = ge ? atof(ge) * 1e9 : 0.0;
        double q3 = 0.0;
        if (m->gqx) q3 = (double)(m->gqx[0].eb_g + m->gqx[0].eb_u + m->gqx[0].eb_d);
        int skip = 0;
        if (allow > 0 && q3 > 0) {
            const double left = allow - (double)(c.vn + c.v3 ? c.bytes : 0) - (double)(64 << 20);
            skip = left > 0 ? (int)(left / (q3 * c.L)) : 0;
        }
        c.vskip = mine_cr_envi("MINE_TIER_VSKIP", -1);   /* -1: auto */
        if (c.vskip < 0) c.vskip = skip;
        if (c.vskip + c.v3 + c.vn > c.E) c.vskip = c.E - c.v3 - c.vn;
        c.rn = mine_cr_envi("MINE_TIER_RCRUDE", 0);
        if (c.rn < 0) c.rn = 0;
        if (c.vskip + c.v3 + c.vn + c.rn > c.E) c.rn = c.E - c.vskip - c.v3 - c.vn;
        c.ramfull = mine_cr_envi("MINE_TIER_RAM", 1);
        c.prune = mine_cr_envi("MINE_TIER_PRUNE", 0);   /* 1: static prune, ranks past the bands always dropped */
        { const char *w = getenv("MINE_TIER_WFULL"); c.wfull = w && *w ? (float)atof(w) : 2.f; }   /* 2: off */
        c.tab = malloc((size_t)c.L * c.E * sizeof(long long));
        c.rtab = malloc((size_t)c.L * c.E * sizeof(long long));
        c.nst = calloc((size_t)c.L * c.E, 1);
        c.bk = malloc((size_t)2 * c.NC * c.BD * sizeof(float));
        c.ram = c.rn ? malloc((size_t)c.L * c.rn * c.rec) : NULL;
        if (!c.tab || !c.rtab || !c.nst || !c.bk || (c.rn && !c.ram)) {
            fprintf(stderr, "[mine] tiered: out of RAM for the tables (%d RAM crude experts a layer); MINE_CRUDE off\n", c.rn);
            fclose(f); mine_crude_set_mode(0); return;
        }
        uint16_t *bh = malloc(c.books);
        int ok = bh && fread(bh, 1, c.books, f) == c.books;
        for (size_t i = 0; ok && i < (size_t)2 * c.NC * c.BD; i++) c.bk[i] = mine_cr_h2f(bh[i]);
        free(bh);
        const size_t per_layer = ((size_t)c.v3 * c.NS + c.vn) * c.rec;
        const int b1 = c.vskip + c.v3, b2 = b1 + c.vn, b3 = b2 + c.rn;
        for (int l = 0; l < c.L; l++) {
            int nr = 0;
            size_t cur = (size_t)c.NS * c.books + (size_t)l * per_layer;
            for (int e = 0; e < c.E; e++) {
                const int r = c.rank[(size_t)l * c.E + e];
                long long *t = &c.tab[(size_t)l * c.E + e], *rt = &c.rtab[(size_t)l * c.E + e];
                *t = -1; *rt = -1;
                if (r >= c.vskip && r < b2) {   /* ranks are a permutation: the cursor ends at the layer's end */
                    const int k = r < b1 ? c.NS : 1;
                    *t = (long long)cur; c.nst[(size_t)l * c.E + e] = (uint8_t)k;
                    cur += (size_t)k * c.rec;
                } else if (r >= b2 && r < b3 && nr < c.rn) {
                    *rt = (long long)(((size_t)l * c.rn + nr++) * c.rec);
                    ok = ok && mine_cr_fseek(f, (long long)MINE_CRUDE_HDR + (long long)c.books + ((long long)l * c.E + e) * (long long)c.rec, SEEK_SET) == 0 &&
                         fread(c.ram + *rt, 1, c.rec, f) == c.rec;
                }
            }
        }
        fclose(f);
        if (!ok) { fprintf(stderr, "[mine] tiered: reading %s failed; MINE_CRUDE off\n", p); mine_crude_set_mode(0); return; }
        fprintf(stderr, "[mine] tiered: Q3 in VRAM for about the %d most-used experts a layer; in VRAM ranks %d-%d with all %d stages (%.2f bits a weight, %.2f GB) "
                        "and ranks %d-%d as stage 1 (0.65 bits, %.2f GB); in RAM ranks %d-%d as stage 1 (%.2f GB); the rest only on disk; "
                        "full quality for the %d heaviest%s%s\n",
                c.vskip, c.vskip, b1 - 1, c.NS, 0.65 * c.NS, (double)c.L * c.v3 * c.NS * c.rec / 1e9, b1, b2 - 1, (double)c.L * c.vn * c.rec / 1e9,
                b2, b3 - 1, (double)c.L * c.rn * c.rec / 1e9, mine_crude_full(), c.wfull <= 1.f ? " and weight >= MINE_TIER_WFULL" : "",
                c.ramfull ? ", and for any expert the RAM cache holds" : "");
    }
    c.path = strdup(p);
    c.spath[0] = c.path;
    g_crude = c;
    if (c.vn + c.v3 > 0) qt_reserve_crude(c.bytes + ((size_t)64 << 20));   /* and its scratch */
    if (mode == 1)
        fprintf(stderr, "[mine] crude: %s, %.2f GB of expert copies for VRAM; the %d heaviest experts a token at full quality\n",
                p, c.bytes / 1e9, mine_crude_full());
}

#ifdef COLI_CUDA
/* MINE_CRUDE=4: the correction pool. The engine asks for an expert's corrections the first time it
 * runs on stage 1 alone; a loader thread reads them (stages 2..NS, from the stage files) into one of
 * NB pinned buffers; the engine copies up to dyn_put of the ready ones into pool slots at a layer
 * step with a GPU issue (on the crude stream: after the kernels queued, before its own), evicting the
 * least recently used. A buffer is handed back after the take that follows its copy. */
#define MINE_DYN_NB 48
#define MINE_DYN_RQ 1024
static struct {
    int *slot_of, *owner;              /* [L*E] -> slot or -1; [slots] -> expert or -1 */
    unsigned *stamp; unsigned clock;
    uint8_t *state;                    /* [L*E]: 0 nothing, 1 asked/loading/ready */
    uint8_t *hb;                       /* MINE_DYN_NB buffers of NS-1 records */
    int rq[MINE_DYN_RQ], rh, rt;       /* asked experts */
    int freeb[MINE_DYN_NB], nfree;
    int rdy_e[MINE_DYN_NB], rdy_b[MINE_DYN_NB], nrdy;
    int hold[MINE_DYN_NB], nhold;      /* copied this step, back after the take */
    FILE *sf[8];
    FILE *tf[16][8];                   /* fetch-now: a handle per thread and stage */
    pthread_mutex_t mx; pthread_cond_t cv;
    long long puts, asked, evicted, read_fail, now_fetched, now_failed, dup_skipped;
    double t_read, t_now;
} g_dyn;

static void *mine_dyn_loader(void *arg) {
    (void)arg;
    const MineCrude *c = &g_crude;
    for (;;) {
        pthread_mutex_lock(&g_dyn.mx);
        while (g_dyn.rh == g_dyn.rt || !g_dyn.nfree) pthread_cond_wait(&g_dyn.cv, &g_dyn.mx);
        const int ti = g_dyn.rq[g_dyn.rh++ % MINE_DYN_RQ], b = g_dyn.freeb[--g_dyn.nfree];
        pthread_mutex_unlock(&g_dyn.mx);
        const double t0 = now_s();
        uint8_t *dst = g_dyn.hb + (size_t)b * (c->NS - c->s0) * c->rec;
        int ok = 1;
        for (int st = c->s0; ok && st < c->NS; st++)
            ok = mine_cr_fseek(g_dyn.sf[st], (long long)MINE_CRUDE_HDR + (long long)c->books + (long long)ti * (long long)c->rec, SEEK_SET) == 0 &&
                 fread(dst + (size_t)(st - c->s0) * c->rec, 1, c->rec, g_dyn.sf[st]) == c->rec;
        pthread_mutex_lock(&g_dyn.mx);
        g_dyn.t_read += now_s() - t0;
        if (ok) { g_dyn.rdy_e[g_dyn.nrdy] = ti; g_dyn.rdy_b[g_dyn.nrdy++] = b; }
        else { g_dyn.freeb[g_dyn.nfree++] = b; g_dyn.state[ti] = 0; g_dyn.read_fail++; }
        pthread_mutex_unlock(&g_dyn.mx);
    }
    return NULL;
}

static int mine_dyn_start(void) {
    const MineCrude *c = &g_crude;
    const size_t ne = (size_t)c->L * c->E, bb = (size_t)MINE_DYN_NB * (c->NS - c->s0) * c->rec;
    g_dyn.slot_of = malloc(ne * sizeof(int)); g_dyn.owner = malloc((size_t)c->pool_slots * sizeof(int));
    g_dyn.stamp = calloc((size_t)c->pool_slots, sizeof(unsigned)); g_dyn.state = calloc(ne, 1); g_dyn.hb = malloc(bb);
    if (!g_dyn.slot_of || !g_dyn.owner || !g_dyn.stamp || !g_dyn.state || !g_dyn.hb) return 0;
    for (size_t i = 0; i < ne; i++) g_dyn.slot_of[i] = -1;
    for (int i = 0; i < c->pool_slots; i++) g_dyn.owner[i] = -1;
    for (int st = c->s0; st < c->NS; st++) if (!(g_dyn.sf[st] = fopen(c->spath[st], "rb"))) return 0;
    if (c->dyn_now && !c->s0)
        for (int t = 0; t < c->now_thr; t++)
            for (int st = 0; st < c->NS; st++) if (!(g_dyn.tf[t][st] = fopen(c->spath[st], "rb"))) return 0;
    coli_cuda_host_register(g_dyn.hb, bb);   /* page-locked when it can be: the copies run async */
    for (int b = 0; b < MINE_DYN_NB; b++) g_dyn.freeb[g_dyn.nfree++] = b;
    pthread_mutex_init(&g_dyn.mx, NULL); pthread_cond_init(&g_dyn.cv, NULL);
    pthread_t th;
    if (pthread_create(&th, NULL, mine_dyn_loader, NULL)) return 0;
    pthread_detach(th);
    return 1;
}

/* a free slot, else the least recently used (this step's hits carry the newest stamps) */
static int mine_dyn_victim(void) {
    int v = 0;
    for (int i = 0; i < g_crude.pool_slots; i++) {
        if (g_dyn.owner[i] < 0) return i;
        if (g_dyn.stamp[i] < g_dyn.stamp[v]) v = i;
    }
    return v;
}
/* fetch-now: n experts' stages read in parallel (each thread its own file handles) and copied into
 * slots before this step's issue; ok[j] says which made it */
static void mine_dyn_fetch_now(const int *tis, int n, int *ok) {
    const MineCrude *c = &g_crude;
    const int S1 = c->NS - c->s0;
    int bufs[16];
    pthread_mutex_lock(&g_dyn.mx);
    for (int j = 0; j < n; j++) bufs[j] = g_dyn.nfree ? g_dyn.freeb[--g_dyn.nfree] : -1;
    pthread_mutex_unlock(&g_dyn.mx);
    const double t0 = now_s();
#pragma omp parallel for num_threads(c->now_thr) schedule(dynamic, 1)
    for (int j = 0; j < n; j++) {
        ok[j] = 0;
        if (bufs[j] < 0) continue;
        const int t = omp_get_thread_num();
        uint8_t *dst = g_dyn.hb + (size_t)bufs[j] * S1 * c->rec;
        int good = 1;
        for (int st = c->s0; good && st < c->NS; st++)
            good = mine_cr_fseek(g_dyn.tf[t][st], (long long)MINE_CRUDE_HDR + (long long)c->books + (long long)tis[j] * (long long)c->rec, SEEK_SET) == 0 &&
                   fread(dst + (size_t)(st - c->s0) * c->rec, 1, c->rec, g_dyn.tf[t][st]) == c->rec;
        ok[j] = good;
    }
    g_dyn.t_now += now_s() - t0;
    for (int j = 0; j < n; j++) {
        if (bufs[j] < 0) { g_dyn.now_failed++; continue; }
        int put = 0;
        if (ok[j]) {
            const int v = mine_dyn_victim();
            long long dst[8];
            for (int st = 0; st < S1; st++) dst[st] = (long long)(c->pool + ((size_t)v * S1 + st) * c->rec);
            if (coli_cuda_crude_put(dst, g_dyn.hb + (size_t)bufs[j] * S1 * c->rec, S1)) {
                if (g_dyn.owner[v] >= 0) { g_dyn.slot_of[g_dyn.owner[v]] = -1; g_dyn.state[g_dyn.owner[v]] = 0; g_dyn.evicted++; }
                g_dyn.owner[v] = tis[j]; g_dyn.slot_of[tis[j]] = v; g_dyn.stamp[v] = ++g_dyn.clock; g_dyn.state[tis[j]] = 1;
                g_dyn.hold[g_dyn.nhold++] = bufs[j]; g_dyn.puts++; g_dyn.now_fetched++;
                put = 1;
            }
        }
        if (!put) {
            ok[j] = 0; g_dyn.now_failed++;
            pthread_mutex_lock(&g_dyn.mx); g_dyn.freeb[g_dyn.nfree++] = bufs[j]; pthread_mutex_unlock(&g_dyn.mx);
        }
    }
}
/* before a GPU issue: copy up to dyn_put ready corrections into slots */
static void mine_dyn_put(void) {
    const MineCrude *c = &g_crude;
    const int S1 = c->NS - c->s0;
    for (int k = 0; k < c->dyn_put; k++) {
        pthread_mutex_lock(&g_dyn.mx);
        if (!g_dyn.nrdy) { pthread_mutex_unlock(&g_dyn.mx); break; }
        const int ti = g_dyn.rdy_e[0], b = g_dyn.rdy_b[0];
        g_dyn.nrdy--;
        memmove(g_dyn.rdy_e, g_dyn.rdy_e + 1, g_dyn.nrdy * sizeof(int)); memmove(g_dyn.rdy_b, g_dyn.rdy_b + 1, g_dyn.nrdy * sizeof(int));
        pthread_mutex_unlock(&g_dyn.mx);
        if (g_dyn.slot_of[ti] >= 0) {   /* fetched now meanwhile */
            pthread_mutex_lock(&g_dyn.mx); g_dyn.freeb[g_dyn.nfree++] = b; g_dyn.dup_skipped++; pthread_mutex_unlock(&g_dyn.mx);
            continue;
        }
        const int v = mine_dyn_victim();
        long long dst[8];
        for (int st = 0; st < S1; st++) dst[st] = (long long)(c->pool + ((size_t)v * S1 + st) * c->rec);
        if (coli_cuda_crude_put(dst, g_dyn.hb + (size_t)b * S1 * c->rec, S1)) {
            if (g_dyn.owner[v] >= 0) { g_dyn.slot_of[g_dyn.owner[v]] = -1; g_dyn.state[g_dyn.owner[v]] = 0; g_dyn.evicted++; }
            g_dyn.owner[v] = ti; g_dyn.slot_of[ti] = v; g_dyn.stamp[v] = ++g_dyn.clock;
            g_dyn.hold[g_dyn.nhold++] = b; g_dyn.puts++;
        } else {
            g_dyn.state[ti] = 0;
            pthread_mutex_lock(&g_dyn.mx); g_dyn.freeb[g_dyn.nfree++] = b; pthread_mutex_unlock(&g_dyn.mx);
        }
    }
}
static void mine_dyn_ask(int ti) {
    if (g_dyn.state[ti]) return;
    pthread_mutex_lock(&g_dyn.mx);
    if (g_dyn.rt - g_dyn.rh < MINE_DYN_RQ) { g_dyn.rq[g_dyn.rt++ % MINE_DYN_RQ] = ti; g_dyn.state[ti] = 1; g_dyn.asked++; pthread_cond_signal(&g_dyn.cv); }
    pthread_mutex_unlock(&g_dyn.mx);
}
static void mine_dyn_release(void) {   /* after a take: the copies are done */
    if (!g_dyn.nhold) return;
    pthread_mutex_lock(&g_dyn.mx);
    for (int i = 0; i < g_dyn.nhold; i++) g_dyn.freeb[g_dyn.nfree++] = g_dyn.hold[i];
    g_dyn.nhold = 0;
    pthread_cond_signal(&g_dyn.cv);
    pthread_mutex_unlock(&g_dyn.mx);
}

/* the first layer that needs them: the arena on the tier's device, the file into it */
static int mine_crude_ready(void) {
    if (g_crude.ready) return 1;
    if (g_crude.failed || !g_crude.path || !(g_crude.vn + g_crude.v3)) return 0;
    g_crude.failed = 1;
    const double t0 = now_s();
    int dev = qt_zgpu_device();
    if (dev < 0 || !coli_cuda_crude_init(dev, g_crude.bytes, g_crude.D, g_crude.I, g_crude.BD, g_crude.NC, g_crude.GGU, g_crude.GDN, g_crude.NS)) {
        fprintf(stderr, "[mine] crude: no room for %.2f GB on the device (or an older coli_cuda.dll); the experts run as without MINE_CRUDE\n",
                g_crude.bytes / 1e9);
        return 0;
    }
    FILE *f = fopen(g_crude.path, "rb");
    const size_t chunk = (size_t)64 << 20;
    uint8_t *buf = malloc(chunk > g_crude.rec ? chunk : g_crude.rec);
    int ok = f && buf && mine_cr_fseek(f, MINE_CRUDE_HDR, SEEK_SET) == 0;
    if (mine_crude_mode() == 4) {   /* every stage's books, then stage 1 of every expert in file order; the pool starts empty */
        for (int st = 0; ok && st < g_crude.NS; st++) {
            FILE *g = st ? fopen(g_crude.spath[st], "rb") : f;
            ok = g && mine_cr_fseek(g, MINE_CRUDE_HDR, SEEK_SET) == 0 && fread(buf, 1, g_crude.books, g) == g_crude.books &&
                 coli_cuda_crude_upload((size_t)st * g_crude.books, buf, g_crude.books);
            if (st && g) fclose(g);
        }
        const size_t all = g_crude.s0 ? (size_t)g_crude.L * g_crude.E * g_crude.rec : 0, at = (size_t)g_crude.NS * g_crude.books;
        ok = ok && mine_cr_fseek(f, (long long)MINE_CRUDE_HDR + (long long)g_crude.books, SEEK_SET) == 0;
        for (size_t off = 0; ok && off < all; off += chunk) {
            const size_t n = all - off < chunk ? all - off : chunk;
            ok = fread(buf, 1, n, f) == n && coli_cuda_crude_upload(at + off, buf, n);
        }
        ok = ok && mine_dyn_start();
    } else if (!g_crude.tab) {   /* every record, in file order */
        for (size_t off = 0; ok && off < g_crude.bytes; off += chunk) {
            const size_t n = g_crude.bytes - off < chunk ? g_crude.bytes - off : chunk;
            ok = fread(buf, 1, n, f) == n && coli_cuda_crude_upload(off, buf, n);
        }
    } else {              /* every stage's books, then the bands' records where tab puts them, an expert's stages back to back */
        FILE *sf[8] = {f};
        for (int st = 1; st < g_crude.NS; st++) { sf[st] = fopen(g_crude.spath[st], "rb"); ok = ok && sf[st]; }
        for (int st = 0; ok && st < g_crude.NS; st++)
            ok = mine_cr_fseek(sf[st], MINE_CRUDE_HDR, SEEK_SET) == 0 && fread(buf, 1, g_crude.books, sf[st]) == g_crude.books &&
                 coli_cuda_crude_upload((size_t)st * g_crude.books, buf, g_crude.books);
        for (size_t i = 0; ok && i < (size_t)g_crude.L * g_crude.E; i++) {
            if (g_crude.tab[i] < 0) continue;
            for (int st = 0; ok && st < g_crude.nst[i]; st++)
                ok = mine_cr_fseek(sf[st], (long long)MINE_CRUDE_HDR + (long long)g_crude.books + (long long)i * (long long)g_crude.rec, SEEK_SET) == 0 &&
                     fread(buf, 1, g_crude.rec, sf[st]) == g_crude.rec &&
                     coli_cuda_crude_upload((size_t)g_crude.tab[i] + (size_t)st * g_crude.rec, buf, g_crude.rec);
        }
        for (int st = 1; st < g_crude.NS; st++) if (sf[st]) fclose(sf[st]);
    }
    free(buf);
    if (f) fclose(f);
    if (!ok) { fprintf(stderr, "[mine] crude: reading %s into the device failed; the experts run as without MINE_CRUDE\n", g_crude.path); return 0; }
    g_crude.failed = 0; g_crude.ready = 1;
    fprintf(stderr, "[mine] crude: %.2f GB of expert copies in VRAM in %.1f s\n", g_crude.bytes / 1e9, now_s() - t0);
    return 1;
}
#else
static int mine_crude_ready(void) { return 0; }
#endif

/* MINE_CRUDE=3's RAM band: one crude expert on the CPU, w * expert(x) added to acc. The gate/up
 * products go through a table of every pattern's dot with every 16-wide slice of x, built once a
 * row (tbl_ok), so a row of a matrix is D/16 lookups instead of D multiplies. */
static float *g_cr_tgu, *g_cr_td, *g_cr_act;
static void mine_cr_cpu_expert(const uint8_t *rec, const float *xs, float w, float *acc, int *tbl_ok) {
    const MineCrude *c = &g_crude;
    const int D = c->D, I = c->I, BD = c->BD, NC = c->NC, nbu = D / BD, nbd = I / BD;
    if (!g_cr_tgu) {
        g_cr_tgu = malloc((size_t)nbu * NC * sizeof(float));
        g_cr_td = malloc((size_t)nbd * NC * sizeof(float));
        g_cr_act = malloc((size_t)I * sizeof(float));
        if (!g_cr_tgu || !g_cr_td || !g_cr_act) { fprintf(stderr, "qwen36: out of RAM for the crude tables\n"); exit(1); }
    }
    if (!*tbl_ok) {
        for (int j = 0; j < nbu; j++) {
            const float *xv = xs + (size_t)j * BD; float *t = g_cr_tgu + (size_t)j * NC;
            for (int k = 0; k < NC; k++) { const float *b = c->bk + (size_t)k * BD; float s = 0.f; for (int q = 0; q < BD; q++) s += b[q] * xv[q]; t[k] = s; }
        }
        *tbl_ok = 1;
    }
    const size_t rowu = (size_t)nbu / 4 * 5, codes = rowu * I, scb = (size_t)I * (D / c->GGU) * 2;
    const uint8_t *gq = rec, *uq = rec + codes + scb;
    const uint16_t *gs = (const uint16_t *)(rec + codes), *us = (const uint16_t *)(rec + 2 * codes + scb);
    const int gpr = D / c->GGU, bpg = c->GGU / BD;
    for (int o = 0; o < I; o++) {
        float ag = 0.f, au = 0.f;
        const uint8_t *pg = gq + rowu * o, *pu = uq + rowu * o;
        for (int gi = 0; gi < gpr; gi++) {
            float sg = 0.f, su = 0.f;
            for (int q = gi * bpg / 4; q < (gi + 1) * bpg / 4; q++) {
                const uint8_t *a = pg + (size_t)q * 5, *b = pu + (size_t)q * 5;
                const uint64_t va = (uint64_t)a[0] | ((uint64_t)a[1] << 8) | ((uint64_t)a[2] << 16) | ((uint64_t)a[3] << 24) | ((uint64_t)a[4] << 32);
                const uint64_t vb = (uint64_t)b[0] | ((uint64_t)b[1] << 8) | ((uint64_t)b[2] << 16) | ((uint64_t)b[3] << 24) | ((uint64_t)b[4] << 32);
                for (int r = 0; r < 4; r++) {
                    const float *t = g_cr_tgu + (size_t)(q * 4 + r) * NC;
                    sg += t[(va >> (10 * r)) & 1023]; su += t[(vb >> (10 * r)) & 1023];
                }
            }
            ag += sg * mine_cr_h2f(gs[(size_t)o * gpr + gi]); au += su * mine_cr_h2f(us[(size_t)o * gpr + gi]);
        }
        g_cr_act[o] = ag / (1.f + expf(-ag)) * au;
    }
    const float *bd = c->bk + (size_t)NC * BD;
    for (int j = 0; j < nbd; j++) {
        const float *av = g_cr_act + (size_t)j * BD; float *t = g_cr_td + (size_t)j * NC;
        for (int k = 0; k < NC; k++) { const float *b = bd + (size_t)k * BD; float s = 0.f; for (int q = 0; q < BD; q++) s += b[q] * av[q]; t[k] = s; }
    }
    const uint8_t *base = rec + 2 * (codes + scb);
    const size_t rowd = (size_t)nbd / 4 * 5, dcodes = rowd * D;
    const uint16_t *ds = (const uint16_t *)(base + dcodes);
    const int dpr = I / c->GDN, dbpg = c->GDN / BD;
    for (int o = 0; o < D; o++) {
        const uint8_t *pd = base + rowd * o;
        float y = 0.f;
        for (int gi = 0; gi < dpr; gi++) {
            float s = 0.f;
            for (int q = gi * dbpg / 4; q < (gi + 1) * dbpg / 4; q++) {
                const uint8_t *a = pd + (size_t)q * 5;
                const uint64_t va = (uint64_t)a[0] | ((uint64_t)a[1] << 8) | ((uint64_t)a[2] << 16) | ((uint64_t)a[3] << 24) | ((uint64_t)a[4] << 32);
                for (int r = 0; r < 4; r++) s += g_cr_td[(size_t)(q * 4 + r) * NC + ((va >> (10 * r)) & 1023)];
            }
            y += s * mine_cr_h2f(ds[(size_t)o * dpr + gi]);
        }
        acc[o] += w * y;
    }
}

static int mine_cr_ram_cached(int layer, int eid) {
    if (!g_crude_m || !g_crude_m->cache) return 0;
    pthread_mutex_lock(&g_pilot_mx);
    const int hit = slot_indexed(g_crude_m, layer, eid) != NULL;
    pthread_mutex_unlock(&g_pilot_mx);
    return hit;
}

static float *g_cr_racc;   /* MINE_CRUDE=3: the RAM band's sum for the row, added in mine_crude_end */

/* One row of layer `layer`, after the routing: keep the token's important experts, send the
 * others to the crude copies (their idx become -1 once taken) or drop them and renormalise.
 * Returns a bit set mine_crude_end needs: 1 a GPU issue is pending, 2 the RAM band's sum. */
static int mine_crude_begin(int layer, int *idx, float *val, int K, const float *xs) {
    const int mode = mine_crude_mode();
    if (!mode || K > 64) return 0;
    int ord[64], n = 0;
    for (int k = 0; k < K; k++) if (idx[k] >= 0) ord[n++] = k;
    for (int i = 1; i < n; i++) {   /* heaviest first */
        const int t = ord[i]; int j = i;
        while (j > 0 && val[ord[j - 1]] < val[t]) { ord[j] = ord[j - 1]; j--; }
        ord[j] = t;
    }
    int c = mine_crude_full();
    g_cr_steps++;
    if (mode == 5) return mine_up_begin(layer, idx, val, ord, n, xs);
    if (mode == 3) {
        const MineCrude *cr = &g_crude;
        const int E = cr->E;
        int gpu_k[64], ng = 0, ram_k[64], nr = 0, drop_k[64], nd = 0;
        for (int i = 0; i < n; i++) {
            const int k = ord[i], e = idx[k];
            const size_t ti = (size_t)layer * E + e;
            if (cr->prune && cr->rank[ti] >= cr->vskip + cr->v3 + cr->vn + cr->rn) { drop_k[nd++] = k; continue; }
            if (i < c || val[k] >= cr->wfull) { g_cr_full++; continue; }
            if (qt_resident(layer, e)) { g_cr_res++; g_cr_full++; continue; }
            if (cr->ramfull && mine_cr_ram_cached(layer, e)) { g_cr_ramfull++; g_cr_full++; continue; }
            if (cr->tab[ti] >= 0) { gpu_k[ng++] = k; continue; }
            if (cr->rtab[ti] >= 0) { ram_k[nr++] = k; continue; }
            if (cr->rank[ti] < cr->vskip) { g_cr_full++; continue; }   /* a hot expert the tier does not hold right now */
            drop_k[nd++] = k;
        }
        if (nd) {   /* renormalise over what is computed */
            float kept = 0.f;
            for (int i = 0; i < n; i++) kept += val[ord[i]];
            for (int i = 0; i < nd; i++) { kept -= val[drop_k[i]]; idx[drop_k[i]] = -1; }
            if (kept > 0.f) for (int i = 0; i < n; i++) if (idx[ord[i]] >= 0) val[ord[i]] /= kept;
            g_cr_dropped += nd;
        }
        int ret = 0;
#ifdef COLI_CUDA
        if (ng && mine_crude_ready()) {
            long long ofs[64 * 8]; float w[64]; int ns[64]; int staged = 0;
            for (int i = 0; i < ng; i++) {
                const size_t ti = (size_t)layer * E + idx[gpu_k[i]];
                ns[i] = cr->nst[ti]; w[i] = val[gpu_k[i]]; staged += ns[i] > 1;
                for (int st = 0; st < cr->NS; st++) ofs[i * cr->NS + st] = cr->tab[ti] + (long long)st * (long long)cr->rec;
            }
            const double t_i = now_s();
            const int ok_i = coli_cuda_crude_issue(ofs, ns, w, ng, xs);
            g_cr_t_iss += now_s() - t_i;
            if (ok_i) {
                for (int i = 0; i < ng; i++) idx[gpu_k[i]] = -1;
                g_cr_crude += ng; g_cr_staged += staged;
                ret |= 1;
            } else g_cr_full += ng;
        } else g_cr_full += ng;
#else
        g_cr_full += ng; (void)gpu_k;
#endif
        if (nr) {
            if (!g_cr_racc) { g_cr_racc = malloc((size_t)cr->D * sizeof(float)); if (!g_cr_racc) { fprintf(stderr, "qwen36: out of RAM\n"); exit(1); } }
            memset(g_cr_racc, 0, (size_t)cr->D * sizeof(float));
            int tbl = 0;
            for (int i = 0; i < nr; i++) {
                const int k = ram_k[i];
                mine_cr_cpu_expert(cr->ram + cr->rtab[(size_t)layer * E + idx[k]], xs, val[k], g_cr_racc, &tbl);
                idx[k] = -1;
            }
            g_cr_rcrude += nr;
            ret |= 2;
        }
        return ret;
    }
#ifdef COLI_CUDA
    if (mode == 4) {   /* stage 1 of every expert on the GPU, every stage for those the pool holds */
        const MineCrude *cr = &g_crude;
        const int E = cr->E, S = cr->NS, S1 = S - cr->s0;
        int gpu_k[64], ng = 0, drop_k[64], nd = 0, now_k[16], now_t[16], nn = 0;
        const int rdy = mine_crude_ready();
        if (rdy) mine_dyn_put();   /* before the choice: what lands now counts this step (the buffers come back at the next take) */
        for (int i = 0; i < n; i++) {
            const int k = ord[i], e = idx[k];
            if (!cr->noq3 && (i < c || val[k] >= cr->wfull)) {
                if (!cr->s0 && rdy && cr->heavy_pool && g_dyn.slot_of[layer * E + e] >= 0 && !qt_resident(layer, e) && !mine_cr_ram_cached(layer, e)) {
                    gpu_k[ng++] = k; g_cr_heavy_pool++; continue;   /* rather than wait for the disk */
                }
                g_cr_full++; continue;
            }
            if (!cr->noq3 && qt_resident(layer, e)) { g_cr_res++; g_cr_full++; continue; }
            if (!cr->s0 && rdy && g_dyn.slot_of[layer * E + e] >= 0) { g_dyn.stamp[g_dyn.slot_of[layer * E + e]] = ++g_dyn.clock; gpu_k[ng++] = k; continue; }
            if (!cr->s0 && rdy && cr->dyn_now && nn < cr->now_max) { now_k[nn] = k; now_t[nn++] = layer * E + e; continue; }
            if (cr->ramfull && mine_cr_ram_cached(layer, e)) { g_cr_ramfull++; g_cr_full++; continue; }
            if (!cr->s0) {   /* nowhere fast */
                if (rdy) mine_dyn_ask(layer * E + e);
                if (cr->dyn_miss || !rdy) g_cr_full++; else drop_k[nd++] = k;
                continue;
            }
            gpu_k[ng++] = k;
        }
        if (nn) {   /* fetched now: on the GPU this step, or full on the CPU when the fetch failed */
            int okn[16];
            mine_dyn_fetch_now(now_t, nn, okn);
            for (int j = 0; j < nn; j++) { if (okn[j]) gpu_k[ng++] = now_k[j]; else g_cr_full++; }
        }
        if (nd) {   /* renormalise over what is computed */
            float kept = 0.f;
            for (int i = 0; i < n; i++) kept += val[ord[i]];
            for (int i = 0; i < nd; i++) { kept -= val[drop_k[i]]; idx[drop_k[i]] = -1; }
            if (kept > 0.f) for (int i = 0; i < n; i++) if (idx[ord[i]] >= 0) val[ord[i]] /= kept;
            g_cr_dropped += nd;
        }
        if (!ng || !rdy) { g_cr_full += ng; return 0; }
        long long ofs[64 * 8]; float w[64]; int ns[64], staged = 0;
        for (int i = 0; i < ng; i++) {
            const int ti = layer * E + idx[gpu_k[i]], sl = g_dyn.slot_of[ti];
            w[i] = val[gpu_k[i]];
            ofs[i * S] = cr->s0 ? (long long)((size_t)S * cr->books + (size_t)ti * cr->rec) : 0;
            if (sl >= 0) {
                ns[i] = cr->hot_rank > 0 && cr->rank[ti] < cr->hot_rank ? S : cr->dyn_ns;
                staged += ns[i] == S; g_dyn.stamp[sl] = ++g_dyn.clock;
                for (int st = cr->s0; st < S; st++) ofs[i * S + st] = (long long)(cr->pool + ((size_t)sl * S1 + st - cr->s0) * cr->rec);
            } else {
                ns[i] = 1; mine_dyn_ask(ti);
                for (int st = 1; st < S; st++) ofs[i * S + st] = 0;
            }
        }
        const double t_i = now_s();
        const int ok_i = coli_cuda_crude_issue(ofs, ns, w, ng, xs);
        g_cr_t_iss += now_s() - t_i;
        if (!ok_i) { g_cr_full += ng; return 0; }
        for (int i = 0; i < ng; i++) idx[gpu_k[i]] = -1;
        g_cr_crude += ng; g_cr_staged += staged;
        return 1;
    }
#endif
    if (mode == 2 && c < 1) c = 1;   /* dropping every expert leaves nothing */
    if (n <= c) { g_cr_full += n; return 0; }
    g_cr_full += c;
    if (mode == 2) {
        float s = 0.f;
        for (int i = 0; i < c; i++) s += val[ord[i]];
        for (int i = c; i < n; i++) idx[ord[i]] = -1;
        if (s > 0.f) for (int i = 0; i < c; i++) val[ord[i]] /= s;
        g_cr_dropped += n - c;
        return 0;
    }
#ifdef COLI_CUDA
    if (!mine_crude_ready()) return 0;
    long long ofs[64]; float w[64]; int ns[64];
    for (int i = c; i < n; i++) {
        ofs[i - c] = (long long)(g_crude.books + ((size_t)layer * g_crude.E + (size_t)idx[ord[i]]) * g_crude.rec);
        w[i - c] = val[ord[i]]; ns[i - c] = 1;
    }
    const double t_i = now_s();
    const int ok_i = coli_cuda_crude_issue(ofs, ns, w, n - c, xs);
    g_cr_t_iss += now_s() - t_i;
    if (!ok_i) {
        static int warned;
        if (!warned) { warned = 1; fprintf(stderr, "[mine] crude: an issue failed at layer %d; those experts run at full quality\n", layer); }
        g_cr_full += n - c;
        return 0;
    }
    for (int i = c; i < n; i++) idx[ord[i]] = -1;   /* the GPU's now */
    g_cr_crude += n - c;
    return 1;
#else
    (void)xs; (void)layer;
    return 0;
#endif
}

/* after the row's other experts are summed into os: the crude ones */
static void mine_crude_end(int issued, float *os, int D, int layer) {
    if (mine_crude_mode() == 5 && g_up.dhas && g_up.dhas[layer]) {   /* MINE_UP_DELAY: corrections due at this layer */
        float *dr = g_up.dring + (size_t)layer * D;
        for (int d = 0; d < D; d++) { os[d] += dr[d]; dr[d] = 0.f; }
        g_up.dhas[layer] = 0;
    }
    if (mine_crude_mode() == 5 && g_up.dhas && g_up.dhas[layer]) {   /* MINE_UP_DELAY: corrections due at this layer */
        float *dr = g_up.dring + (size_t)layer * D;
        for (int d = 0; d < D; d++) { os[d] += dr[d]; dr[d] = 0.f; }
        g_up.dhas[layer] = 0;
    }
    if ((issued & 2) && mine_crude_mode() == 5) { mine_up_run(); for (int d = 0; d < D; d++) os[d] += g_up.acc[d]; return; }
    if (issued & 2) for (int d = 0; d < D; d++) os[d] += g_cr_racc[d];
#ifdef COLI_CUDA
    if (!(issued & 1)) return;
    const double t_t = now_s();
    const float *y = coli_cuda_crude_take();
    g_cr_t_take += now_s() - t_t;
    if (!y) { fprintf(stderr, "qwen36: the crude experts' result was lost at layer %d; stopping inference\n", layer); exit(1); }
    if (mine_crude_mode() == 4) mine_dyn_release();
    for (int d = 0; d < D; d++) os[d] += y[d];
#else
    (void)layer;
#endif
}

static void mine_crude_report(FILE *f) {
    if (!mine_crude_mode() || !g_cr_steps) return;
    if (mine_crude_mode() == 5) { mine_up_report(f); return; }
    const double s = (double)g_cr_steps;
    fprintf(f, "[mine] crude (MINE_CRUDE=%d): %lld layer steps, %.2f experts each at full quality, %.2f from crude copies, %.2f dropped\n",
            mine_crude_mode(), g_cr_steps, g_cr_full / s, (g_cr_crude + g_cr_rcrude) / s, g_cr_dropped / s);
    fprintf(f, "[mine] crude GPU time: issue %.3f ms, wait for the result %.3f ms a layer step (%.1f + %.1f ms in all)\n",
            1e3 * g_cr_t_iss / s, 1e3 * g_cr_t_take / s, 1e3 * g_cr_t_iss, 1e3 * g_cr_t_take);
#ifdef COLI_CUDA
    if (mine_crude_mode() == 4)
        fprintf(f, "[mine] dynamic: crude %.2f a layer step, %.2f of them with every stage (%.0f%%); %lld corrections asked, %lld uploaded, %lld evicted, "
                   "%lld read failures, loader %.1f s reading; heavy ones from the pool instead of disk %.2f a layer step\n", g_cr_crude / s, g_cr_staged / s, g_cr_crude ? 100.0 * g_cr_staged / g_cr_crude : 0.0,
                g_dyn.asked, g_dyn.puts, g_dyn.evicted, g_dyn.read_fail, g_dyn.t_read, g_cr_heavy_pool / s);
    if (mine_crude_mode() == 4 && g_dyn.now_fetched + g_dyn.now_failed)
        fprintf(f, "[mine] dynamic fetch-now: %.2f experts a layer step read and copied in on the spot (%lld failed), %.3f ms a layer step reading (%.1f s in all)\n",
                g_dyn.now_fetched / s, g_dyn.now_failed, 1e3 * g_dyn.t_now / s, g_dyn.t_now);
#endif
    if (mine_crude_mode() == 3)
        fprintf(f, "[mine] tiered: of the full ones %.2f were VRAM Q3, %.2f RAM-cache Q3; crude %.2f on the GPU (%.2f with every stage), %.2f on the CPU (RAM band)\n",
                g_cr_res / s, g_cr_ramfull / s, g_cr_crude / s, g_cr_staged / s, g_cr_rcrude / s);
}
static void mine_crude_turn_report(FILE *f) {
    static long long s0, c0, f0, d0;
    if (!mine_crude_mode()) return;
    const long long ds = g_cr_steps - s0;
    if (ds > 0)
        fprintf(f, "[mine] crude turn: %.2f full, %.2f crude, %.2f dropped experts a layer step\n",
                (double)(g_cr_full - f0) / ds, (double)(g_cr_crude + g_cr_rcrude - c0) / ds, (double)(g_cr_dropped - d0) / ds);
    s0 = g_cr_steps; c0 = g_cr_crude + g_cr_rcrude; f0 = g_cr_full; d0 = g_cr_dropped;
}

#endif /* MINE_CRUDE_H */
