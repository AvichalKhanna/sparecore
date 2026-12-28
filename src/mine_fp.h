/* mine_fp.h: QUALITY SIMULATION of a resident-only decode pass (MINE_FP_CAP=n, default 0 = off).
 *
 * Models n experts a layer being resident, whatever the real tiers hold. A one-row step runs only the
 * MINE_FP_K (default 8) most probable RESIDENT experts, weights renormalised by moe(). Prompts route
 * normally and seed the set. The set follows what the router WANTED (its true top-K): score = decayed
 * sum of wanted weights; a layer may swap one expert every MINE_FP_PERIOD tokens (default 6: 8 swaps a
 * token over 48 layers), after the token, so no token benefits from its own miss.
 * It says nothing about speed: experts are still computed wherever the real tiers hold them. Lossy.
 *
 * Block mode (TF_BLOCK=n in tf_nll: n rows a pass, as a drafted block is checked): the rows of a pass share
 * one resident set. At each layer the pass may first load up to MINE_FP_JIT (default 0) missing experts, the
 * ones its rows want most (summed normalised weight >= MINE_FP_TH, default 0), each replacing the resident
 * with the lowest score that no row of the pass wants.
 *
 * MINE_FP_DROP=n: in layers 0 .. n-1 a wanted expert that is not resident is skipped and the others keep the
 * weights the full top-K gave them (they then sum to less than 1), instead of the next-best resident taking
 * its place. On real activations that leaves 20-30% less layer-output error in layers 4, 12 and 24, with fewer
 * experts to run, and twice as much in layer 47 (scratch fallback.py, 2026-12-22): hence a limit.
 */
#ifndef MINE_FP_H
#define MINE_FP_H
#define MINE_FP_L 128
#define MINE_FP_E 256
static struct {
    int resolved, cap, k, period;
    float score[MINE_FP_L][MINE_FP_E];
    uint8_t res[MINE_FP_L][MINE_FP_E], seeded[MINE_FP_L];
    int64_t tick[MINE_FP_L], steps, want, hit, swaps, blocks;
    double mass;
    int jit, drop;
    float th;
} g_fp;
static int g_fp_blk;   /* set by tf_nll around a block's pass */

static int mine_fp_on(int layer, int E) {
    if (!g_fp.resolved) {
        const char *e = getenv("MINE_FP_CAP");    g_fp.cap = e ? atoi(e) : 0;
        e = getenv("MINE_FP_K");                  g_fp.k = e ? atoi(e) : 8;
        e = getenv("MINE_FP_PERIOD");             g_fp.period = e && atoi(e) > 0 ? atoi(e) : 6;
        e = getenv("MINE_FP_JIT");                g_fp.jit = e ? atoi(e) : 0;
        e = getenv("MINE_FP_DROP");               g_fp.drop = e ? atoi(e) : 0;
        e = getenv("MINE_FP_TH");                 g_fp.th = e ? (float)atof(e) : 0.f;
        if (g_fp.k < 1) g_fp.k = 1;
        if (g_fp.cap > 0 && g_fp.cap < g_fp.k) g_fp.cap = g_fp.k;
        g_fp.resolved = 1;
    }
    return g_fp.cap > 0 && layer < MINE_FP_L && E <= MINE_FP_E && g_fp.cap <= E;
}

static void mine_fp_want(int layer, const int *idx, const float *val, int K, int E) {
    float *sc = g_fp.score[layer], sum = 0.f;
    for (int e = 0; e < E; e++) sc[e] *= 0.95f;
    for (int k = 0; k < K; k++) if (idx[k] >= 0) sum += val[k];
    if (sum > 0.f) for (int k = 0; k < K; k++) if (idx[k] >= 0) sc[idx[k]] += val[k] / sum;
}

/* a prompt's rows (S x K, as routed) */
static void mine_fp_prompt(int layer, const int *idx, const float *val, int S, int K, int E) {
    if (!mine_fp_on(layer, E)) return;
    for (int s = 0; s < S; s++) mine_fp_want(layer, idx + (int64_t)s*K, val + (int64_t)s*K, K, E);
}

/* the set starts as the prompt's best-scored experts */
static void mine_fp_seed(int layer, int E) {
    uint8_t *res = g_fp.res[layer]; const float *sc = g_fp.score[layer];
    if (g_fp.seeded[layer]) return;
    for (int n = 0; n < g_fp.cap; n++) {
        int b = -1;
        for (int e = 0; e < E; e++) if (!res[e] && (b < 0 || sc[e] > sc[b])) b = e;
        res[b] = 1;
    }
    g_fp.seeded[layer] = 1;
}

/* idx/val: the MINE_FP_K most probable residents of one row (-1: unused) */
static void mine_fp_pick(int layer, const float *pr, int *idx, float *val, int K, int E) {
    const uint8_t *res = g_fp.res[layer];
    if (layer < g_fp.drop) {   /* idx/val: the true top-K; normalised here, the caller leaves the sum alone */
        float sum = 0.f;
        for (int k = 0; k < K; k++) if (idx[k] >= 0) sum += val[k];
        for (int k = 0; k < K; k++) {
            if (idx[k] >= 0 && res[idx[k]] && sum > 0.f) val[k] /= sum;
            else { idx[k] = -1; val[k] = 0.f; }
        }
        return;
    }
    for (int k = 0; k < K; k++) {
        int b = -1;
        if (k < g_fp.k) for (int e = 0; e < E; e++) {
            if (!res[e]) continue;
            int taken = 0; for (int j = 0; j < k; j++) if (idx[j] == e) { taken = 1; break; }
            if (!taken && (b < 0 || pr[e] > pr[b])) b = e;
        }
        idx[k] = b; val[k] = b >= 0 ? pr[b] : 0.f;
    }
}

/* a pass of S rows, before any of them is routed: the wanted experts of every row (softmax of the raw
 * router logits, top K), then the loads. want/hit/mass count what is resident after the loads. */
static void mine_fp_block(int layer, const float *logits, int S, int K, int E) {
    if (!mine_fp_on(layer, E) || S > 64 || K > 32) return;
    mine_fp_seed(layer, E);
    uint8_t *res = g_fp.res[layer]; float *sc = g_fp.score[layer];
    static int wi[64][32]; static float wv[64][32];
    float dem[MINE_FP_E] = {0};
    for (int s = 0; s < S; s++) {
        const float *lg = logits + (int64_t)s * E;
        float mx = lg[0], sum = 0.f;
        for (int e = 1; e < E; e++) if (lg[e] > mx) mx = lg[e];
        for (int k = 0; k < K; k++) {
            int b = -1;
            for (int e = 0; e < E; e++) {
                int taken = 0; for (int j = 0; j < k; j++) if (wi[s][j] == e) { taken = 1; break; }
                if (!taken && (b < 0 || lg[e] > lg[b])) b = e;
            }
            wi[s][k] = b; wv[s][k] = expf(lg[b] - mx); sum += wv[s][k];
        }
        for (int k = 0; k < K; k++) { wv[s][k] /= sum; dem[wi[s][k]] += wv[s][k]; }
    }
    for (int n = 0; n < g_fp.jit; n++) {
        int in = -1, out = -1;
        for (int e = 0; e < E; e++) {
            if (!res[e]) { if (dem[e] > 0.f && (in < 0 || dem[e] > dem[in])) in = e; }
            else if (dem[e] == 0.f && (out < 0 || sc[e] < sc[out])) out = e;
        }
        if (in < 0 || out < 0 || dem[in] < g_fp.th) break;
        res[out] = 0; res[in] = 1; g_fp.swaps++;
    }
    for (int s = 0; s < S; s++) {
        float got = 0.f;
        for (int k = 0; k < K; k++) { g_fp.want++; if (res[wi[s][k]]) { g_fp.hit++; got += wv[s][k]; } }
        g_fp.mass += got; g_fp.steps++;
        mine_fp_want(layer, wi[s], wv[s], K, E);
    }
    g_fp.blocks++;
}

/* one decode row: idx/val hold the true top-K on entry, the resident pick on return (-1: unused) */
static void mine_fp_step(int layer, const float *pr, int *idx, float *val, int K, int E) {
    if (!mine_fp_on(layer, E)) return;
    uint8_t *res = g_fp.res[layer]; float *sc = g_fp.score[layer];
    mine_fp_seed(layer, E);
    int ti[256]; float tv[256]; float all = 0.f, got = 0.f;
    for (int k = 0; k < K; k++) {
        ti[k] = idx[k]; tv[k] = val[k];
        if (ti[k] < 0) continue;
        all += tv[k]; g_fp.want++;
        if (res[ti[k]]) { got += tv[k]; g_fp.hit++; }
    }
    if (all > 0.f) g_fp.mass += got / all;
    g_fp.steps++;
    mine_fp_pick(layer, pr, idx, val, K, E);
    mine_fp_want(layer, ti, tv, K, E);
    if ((g_fp.tick[layer]++ + layer) % g_fp.period == 0) {
        int in = -1, out = -1;
        for (int e = 0; e < E; e++) {
            if (res[e]) { if (out < 0 || sc[e] < sc[out]) out = e; }
            else if (in < 0 || sc[e] > sc[in]) in = e;
        }
        if (in >= 0 && out >= 0 && sc[in] > sc[out]) { res[out] = 0; res[in] = 1; g_fp.swaps++; }
    }
}

/* the caller must not renormalise a routed row's weights */
static int mine_fp_keeps(int layer, int S) { return g_fp.cap > 0 && layer < g_fp.drop && (S == 1 || g_fp_blk); }

static void mine_fp_report(FILE *f) {
    if (!g_fp.steps) return;
    if (g_fp.drop) fprintf(f, "[mine] fp: missing experts skipped in layers below %d\n", g_fp.drop);
    fprintf(f, "[mine] fp: %d resident a layer, top %d of them: %.1f%% of wanted experts resident (%.1f%% of the weight), %lld swaps\n",
            g_fp.cap, g_fp.k, 100.0 * g_fp.hit / g_fp.want, 100.0 * g_fp.mass / g_fp.steps, (long long)g_fp.swaps);
    if (g_fp.blocks) fprintf(f, "[mine] fp block: %.2f loads a layer a pass, %.1f rows a pass\n",
                             (double)g_fp.swaps / g_fp.blocks, (double)g_fp.steps / g_fp.blocks);
}
#endif
