/* mine_heat.h: the Phase 4 expert-heat profiler for qwen36 (MINE_HEAT=<file.jsonl>).
 *
 * One JSON line per (token, MoE layer):
 *   {"pos":P,"L":layer,"e":[K chosen experts],"w":[their renormalised gate weights],
 *    "p1":[16 experts predicted from the previous layer],"p2":[16 predicted two layers back]}
 * p1/p2 rank the experts by the router of THIS layer applied to the residual stream as it was
 * one (two) layers earlier, right before that layer's MoE, normalised with THIS layer's
 * post-attention norm: the signal a prefetcher has in hand one (two) layers ahead. They are -1
 * where no earlier layer exists. tools/heat_report.py turns the lines into heat skew, predictor
 * precision and recall, and the hit rate a tier of a given size would get.
 *
 * Unset, every hook is one branch on a static int. Set, it costs two extra router matvecs per
 * layer (2048 x 128 each) and the file writes: a profiling run, not a benchmark.
 * Lines are written only from serial code (the parallel routing branch reports from its serial
 * epilogue), so rows never interleave. Positions count every forward pass row, the prompt's
 * included; a run with MTP or speculative drafts would count their rows too: profile without.
 *
 * Include inside qwen36.c after Model, Layer, matmul_d, rmsnorm_row and router_probs.
 */
#ifndef MINE_HEAT_H
#define MINE_HEAT_H

#define MINE_HEAT_PRED 16

typedef struct {
    int on;                  /* -1 unresolved, 0 off, 1 on */
    FILE *f;
    int n_layers, E;
    int64_t pos, next_pos;   /* position of the current pass's row 0, and of the next pass's */
    int last_layer;          /* a layer index at or below the last one starts a new pass */
    int s_cap;
    int16_t *pred;           /* [2][n_layers][s_cap][MINE_HEAT_PRED], -1 = no prediction */
} MineHeat;

static MineHeat g_heat = { .on = -1 };

static void mine_heat_close(void);

static int mine_heat_on(const Model *m) {
    if (g_heat.on >= 0) return g_heat.on;
    const char *path = getenv("MINE_HEAT");
    g_heat.on = 0;
    if (!path || !*path) return 0;
    g_heat.f = fopen(path, "ab");
    if (!g_heat.f) { fprintf(stderr, "[mine] MINE_HEAT=%s: cannot open, profiler off\n", path); return 0; }
    g_heat.n_layers = m->c.n_layers;
    g_heat.E = m->c.n_experts;
    g_heat.on = 1;
    g_heat.last_layer = 1 << 30;
    atexit(mine_heat_close);
    fprintf(stderr, "[mine] heat profiler: %s (+2 router matvecs a layer)\n", path);
    return 1;
}

static int16_t *mine_heat__pred(int dist, int layer, int s) {
    return g_heat.pred + (((int64_t)dist * g_heat.n_layers + layer) * g_heat.s_cap + s) * MINE_HEAT_PRED;
}

/* Called before layer `layer`'s MoE with the residual stream x (S rows of D): predicts the
 * experts of layers layer+1 and layer+2 for each row, and starts a new pass at layer 0. */
static void mine_heat_predict(Model *m, int layer, const float *x, int S) {
    if (!mine_heat_on(m)) return;
    const Cfg *c = &m->c;
    const int D = c->hidden, E = c->n_experts;
    const int new_pass = layer <= g_heat.last_layer;
    g_heat.last_layer = layer;
    if (new_pass) { g_heat.pos = g_heat.next_pos; g_heat.next_pos += S; }
    if (S > g_heat.s_cap) {
        free(g_heat.pred);
        g_heat.s_cap = S;
        g_heat.pred = (int16_t *)malloc(sizeof(int16_t) * 2 * (size_t)g_heat.n_layers * (size_t)S * MINE_HEAT_PRED);
        if (!g_heat.pred) { fprintf(stderr, "[mine] heat profiler: out of memory, off\n"); g_heat.on = 0; return; }
        memset(g_heat.pred, 0xff, sizeof(int16_t) * 2 * (size_t)g_heat.n_layers * (size_t)S * MINE_HEAT_PRED);
    }
    if (new_pass)   /* nothing from the previous pass predicts this one */
        memset(g_heat.pred, 0xff, sizeof(int16_t) * 2 * (size_t)g_heat.n_layers * (size_t)g_heat.s_cap * MINE_HEAT_PRED);
    float *nrm = falloc((int64_t)S * D), *lg = falloc((int64_t)S * E);
    for (int dist = 1; dist <= 2; dist++) {
        const int t = layer + dist;
        if (t >= m->layer_hi || (c->dense_layer && c->dense_layer[t])) continue;
        const Layer *lt = &m->L[t];
        for (int s = 0; s < S; s++) rmsnorm_row(nrm + (int64_t)s * D, x + (int64_t)s * D, lt->post_ln, D, c->eps);
        matmul_d(lg, nrm, &lt->gate, S, D, E);
        for (int s = 0; s < S; s++) {
            float *pr = lg + (int64_t)s * E;
            router_probs(c, pr, E);
            int16_t *out = mine_heat__pred(dist - 1, t, s);
            for (int k = 0; k < MINE_HEAT_PRED && k < E; k++) {   /* top-16, highest first */
                int best = 0;
                for (int e = 1; e < E; e++) if (pr[e] > pr[best]) best = e;
                out[k] = (int16_t)best;
                pr[best] = -1.f;
            }
        }
    }
    free(nrm); free(lg);
}

/* Row s of the current pass routed to idx[0..K) with renormalised weights val[0..K). */
static void mine_heat_route(int layer, int s, const int *idx, const float *val, int K) {
    if (g_heat.on != 1 || s >= g_heat.s_cap) return;
    FILE *f = g_heat.f;
    fprintf(f, "{\"pos\":%lld,\"L\":%d,\"e\":[", (long long)(g_heat.pos + s), layer);
    for (int k = 0; k < K; k++) fprintf(f, k ? ",%d" : "%d", idx[k]);
    fputs("],\"w\":[", f);
    for (int k = 0; k < K; k++) fprintf(f, k ? ",%.5f" : "%.5f", val[k]);
    for (int dist = 0; dist < 2; dist++) {
        const int16_t *p = mine_heat__pred(dist, layer, s);
        fputs(dist ? "],\"p2\":[" : "],\"p1\":[", f);
        for (int k = 0; k < MINE_HEAT_PRED; k++) fprintf(f, k ? ",%d" : "%d", p[k]);
    }
    fputs("]}\n", f);
}

static void mine_heat_close(void) {
    if (g_heat.f) { fclose(g_heat.f); g_heat.f = NULL; }
    free(g_heat.pred); g_heat.pred = NULL;
    g_heat.on = 0;
}

#endif /* MINE_HEAT_H */
