/* mine_topk.h: dynamic top-k (lever 6), and the fork's end-of-run report.
 *
 * MINE_TOPK_TAU=t (default 0 = off). After a token's top-K router weights are renormalised to
 * sum to one, the lowest-weight experts whose weight is below t are dropped, lowest first, while
 * more than MINE_TOPK_MIN (default 4) remain. A dropped expert is neither read nor computed: its
 * slot becomes -1, which moe_gq_run, qt_cpu_misses, rt_count and (patched) qt_issue all skip.
 * MINE_TOPK_RENORM=1 (default) renormalises the kept weights to sum to one again, as dynamic
 * top-k schemes usually do; 0 keeps the original weights, so the dropped share simply vanishes.
 * Lossy: every setting must pass the Phase 7 quality gate before it is kept.
 *
 * Applied after the heat profiler records the routing, so profiles always show the model's own
 * top-K whatever the threshold.
 *
 * MINE_TOPK_K1=k1 (default 0 = off): fixed reduced top-k with a decoupled reference set. Only the
 * k1 highest-weight of a token's K routed experts run; each kept weight becomes
 * p_i / (sum of the k2 largest router probabilities over ALL experts), MINE_TOPK_K2=k2 (default
 * k1), p the router's softmax. k2 = k1 is the usual renormalisation, k2 = K keeps the trained
 * top-K normalisation, k2 > K (e.g. 16 for K = 8) is the reference set of arXiv 2609.04575
 * (top-4 of 8 with k2 = 16: -0.35 MMLU on Qwen3.6-35B-A3B; no code benchmark there). Lossy.
 * mine_topk_ref runs before mine_topk_apply, with the same -1 slot convention. The CUDA chains
 * route on the device and do not reach this hook: measure on the CPU/per-layer paths.
 */
#ifndef MINE_TOPK_H
#define MINE_TOPK_H

typedef struct {
    int resolved;
    float tau;
    int k_min, renorm;
    int k1, k2;                        /* MINE_TOPK_K1 / MINE_TOPK_K2 (0 = off) */
    volatile int64_t slots, dropped;   /* routed (token, expert) slots seen / dropped */
    volatile int64_t ref_tokens;       /* token-layer routings mine_topk_ref changed */
    double ref_scale_sum;              /* sum of kept-weight totals, for the report */
} MineTopk;

static MineTopk g_topk;

static void mine_topk__resolve(void) {
    const char *e = getenv("MINE_TOPK_TAU");
    g_topk.tau = e ? (float)atof(e) : 0.f;
    e = getenv("MINE_TOPK_MIN");
    g_topk.k_min = e ? atoi(e) : 4;
    if (g_topk.k_min < 1) g_topk.k_min = 1;
    e = getenv("MINE_TOPK_RENORM");
    g_topk.renorm = e ? atoi(e) != 0 : 1;
    if (g_topk.tau > 0.f)
        fprintf(stderr, "[mine] dynamic top-k: drop experts with weight < %.4f, keep >= %d, renorm %d (lossy)\n",
                g_topk.tau, g_topk.k_min, g_topk.renorm);
    e = getenv("MINE_TOPK_K1");
    g_topk.k1 = e ? atoi(e) : 0;
    if (g_topk.k1 < 0) g_topk.k1 = 0;
    e = getenv("MINE_TOPK_K2");
    g_topk.k2 = e ? atoi(e) : g_topk.k1;
    if (g_topk.k2 < g_topk.k1) g_topk.k2 = g_topk.k1;
    if (g_topk.k2 > 256) g_topk.k2 = 256;
    if (g_topk.k1 > 0)
        fprintf(stderr, "[mine] reduced top-k: run the top %d experts, weights p / mass of the top %d (lossy)\n",
                g_topk.k1, g_topk.k2);
    g_topk.resolved = 1;
}

/* idx/val: one token's K routed experts (val renormalised over the K); pr: the router's
 * probabilities over all E experts. Keeps the k1 heaviest, reweights them by the top-k2 mass. */
static void mine_topk_ref(int *idx, float *val, int K, const float *pr, int E) {
    if (!g_topk.resolved) mine_topk__resolve();
    const int k1 = g_topk.k1;
    if (k1 <= 0 || !pr) return;
    int k2 = g_topk.k2 < E ? g_topk.k2 : E;
    /* mass of the k2 largest probabilities: a small descending insertion list */
    float top[256];
    int nt = 0;
    for (int e = 0; e < E; e++) {
        const float p = pr[e];
        if (!(p > 0.f)) continue;                 /* also skips NaN */
        if (nt == k2 && p <= top[nt - 1]) continue;
        int j = nt < k2 ? nt++ : nt - 1;
        while (j > 0 && top[j - 1] < p) { top[j] = top[j - 1]; j--; }
        top[j] = p;
    }
    double mass = 0.0;
    for (int j = 0; j < nt; j++) mass += top[j];
    if (!(mass > 0.0)) return;                    /* degenerate routing: leave it alone */
    /* keep the k1 heaviest live slots (a degraded slot has weight 0 and is never kept first) */
    unsigned char keep[256] = {0};
    for (int n = 0; n < k1 && n < K; n++) {
        int best = -1;
        for (int k = 0; k < K; k++)
            if (idx[k] >= 0 && !keep[k] && val[k] > 0.f && (best < 0 || val[k] > val[best])) best = k;
        if (best < 0) break;
        keep[best] = 1;
    }
    double kept = 0.0;
    int dropped = 0;
    for (int k = 0; k < K; k++) {
        if (idx[k] < 0) continue;
        if (keep[k]) { val[k] = (float)(pr[idx[k]] / mass); kept += val[k]; }
        else { idx[k] = -1; val[k] = 0.f; dropped++; }
    }
    __atomic_add_fetch(&g_topk.slots, K, __ATOMIC_RELAXED);
    __atomic_add_fetch(&g_topk.dropped, dropped, __ATOMIC_RELAXED);
    __atomic_add_fetch(&g_topk.ref_tokens, 1, __ATOMIC_RELAXED);
    #pragma omp atomic
    g_topk.ref_scale_sum += kept;
}

/* idx/val: one token's K routed experts with renormalised weights. Experts are dropped from the
 * lowest weight up; order within idx is not assumed. */
static void mine_topk_apply(int *idx, float *val, int K) {
    if (!g_topk.resolved) mine_topk__resolve();
    if (g_topk.tau <= 0.f) return;
    int live = 0;
    for (int k = 0; k < K; k++) live += idx[k] >= 0;
    int dropped = 0;
    while (live > g_topk.k_min) {
        int lo = -1;
        for (int k = 0; k < K; k++)
            if (idx[k] >= 0 && (lo < 0 || val[k] < val[lo])) lo = k;
        if (lo < 0 || val[lo] >= g_topk.tau) break;
        idx[lo] = -1; val[lo] = 0.f;
        live--; dropped++;
    }
    if (dropped && g_topk.renorm) {
        float sm = 0.f;
        for (int k = 0; k < K; k++) if (idx[k] >= 0) sm += val[k];
        if (sm > 0.f) for (int k = 0; k < K; k++) if (idx[k] >= 0) val[k] /= sm;
    }
    __atomic_add_fetch(&g_topk.slots, K, __ATOMIC_RELAXED);
    __atomic_add_fetch(&g_topk.dropped, dropped, __ATOMIC_RELAXED);
}

/* One line per lever, after the engine's own report: what the harness logs for "mine". */
/* mine: where moe_gq_decode's time goes (decode steps, ms over the run): the misses' acquire,
 * gate+up rows, silu and the hidden's quantization, down rows, the weighted sum; and
 * qt_cpu_misses' offer loop before it */
static struct { double acq, gu, act, dn, sum, offer; long long steps, ex; } g_mkp;
static long long g_mine_vg_calls, g_mine_vg_rows, g_mine_vg_uniq;   /* qwen36.c's mine_cpu_rows (MINE_VGROUP) */
static void mine_ovl_report(FILE *f);   /* mine_ovl.h, included after moe_gq_decode */
static void mine_report(FILE *f) {
    if (g_mine_io.on && g_mine_io.experts)
        fprintf(f, "[mine] io: %lld experts, %lld reads, %.1f MB unbuffered, %.1f ms waiting (%.2f ms/expert)\n",
                (long long)g_mine_io.experts, (long long)g_mine_io.reads, g_mine_io.bytes / 1e6,
                g_mine_io.wait_ns / 1e6, g_mine_io.wait_ns / 1e6 / (double)g_mine_io.experts);
    mine_mxp_report(f);
    mine_pf_report(f);
    mine_ovl_report(f);
    mine_nw_report(f);
    mine_cap_report(f);
    mine_zgpu_report(f);
    mine_crude_report(f);
    if (g_mine_zc_direct)
        fprintf(f, "[mine] zero-copy reads: %lld into their slot, %lld through staging (MINE_ZC=0: off)\n", g_mine_zc_direct, g_mine_zc_staged);
    if (g_mine_vg_calls)
        fprintf(f, "[mine] grouped rows: %lld layer calls, %.2f rows and %.1f distinct CPU experts each (MINE_VGROUP=0: one row at a time)\n",
                g_mine_vg_calls, (double)g_mine_vg_rows / g_mine_vg_calls, (double)g_mine_vg_uniq / g_mine_vg_calls);
    if (g_mkp.steps)
        fprintf(f, "[mine] cpu experts: %lld steps, %.2f experts/step; ms total: offer %.1f, acquire %.1f, gate+up %.1f, act %.1f, down %.1f, sum %.1f\n",
                g_mkp.steps, (double)g_mkp.ex / g_mkp.steps, g_mkp.offer, g_mkp.acq, g_mkp.gu, g_mkp.act, g_mkp.dn, g_mkp.sum);
    { uint64_t of[4]; qt_offer_stats(of);   /* mine (MINE_OFFER) */
      if (of[1]) fprintf(f, "[mine] swap offers: %.2f ms/token of decode; %llu refused early, %llu scans, %llu lent, %llu copied (MINE_OFFER=%d)\n",
                         g_tm_dec_tokens ? g_offer_ms / g_tm_dec_tokens : 0.0, (unsigned long long)of[0], (unsigned long long)of[1],
                         (unsigned long long)of[2], (unsigned long long)of[3], qt_offer_mode()); }
    if (g_mine_dup_ev)   /* qwen36.c's slot_victim (qt_ram_first) */
        fprintf(f, "[mine] dedup: %lld RAM slots freed from experts the CUDA tier holds (MINE_DEDUP=0: off)\n", g_mine_dup_ev);
    if (g_topk.tau > 0.f && g_topk.slots)
        fprintf(f, "[mine] topk: dropped %lld of %lld expert slots (%.1f%%) at tau %.4f\n",
                (long long)g_topk.dropped, (long long)g_topk.slots, 100.0 * g_topk.dropped / g_topk.slots, g_topk.tau);
    if (g_topk.k1 > 0 && g_topk.ref_tokens)
        fprintf(f, "[mine] reduced top-k: %lld routings, top %d of each kept, mean kept weight %.3f (reference top %d)\n",
                (long long)g_topk.ref_tokens, g_topk.k1, g_topk.ref_scale_sum / g_topk.ref_tokens, g_topk.k2);
}

#endif /* MINE_TOPK_H */
