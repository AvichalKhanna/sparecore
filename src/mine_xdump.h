/* mine_xdump.h: dump the input of every MoE block (MINE_XDUMP=<file.bin>), for offline analysis.
 *
 * The rows written are exactly what moe() receives: the residual stream after the layer's
 * post-attention RMSNorm, one float32 row of D per token. Offline tools recompute the router and
 * the experts from the GGUF on these rows (tools/neuron_fire_probe.py).
 *
 * File layout, little endian:
 *   header  : char[4] "XDMP", int32 version (1), int32 D, int32 n_layers
 *   records : int32 layer, int32 pos_base, int32 S, then S*D float32 (row s is position pos_base+s)
 * MINE_XDUMP_MAXPOS=<n> (default 4096) stops writing rows at positions >= n.
 *
 * Unset, the hook is one branch on a static int. Profile CPU-only (no COLI_CUDA): the CUDA chains
 * run their own layer loop and never reach this hook.
 * Include inside qwen36.c after Model.
 */
#ifndef MINE_XDUMP_H
#define MINE_XDUMP_H

typedef struct {
    int on;          /* -1 unresolved, 0 off, 1 on */
    FILE *f;
    int64_t maxpos;
} MineXdump;

static MineXdump g_xdump = { .on = -1 };

static void mine_xdump_close(void) {
    if (g_xdump.f) { fclose(g_xdump.f); g_xdump.f = NULL; }
}

static int mine_xdump_on(const Model *m) {
    if (g_xdump.on >= 0) return g_xdump.on;
    g_xdump.on = 0;
    const char *path = getenv("MINE_XDUMP");
    if (!path || !*path) return 0;
    g_xdump.f = fopen(path, "wb");
    if (!g_xdump.f) { fprintf(stderr, "[mine] MINE_XDUMP=%s: cannot open, dump off\n", path); return 0; }
    const char *mp = getenv("MINE_XDUMP_MAXPOS");
    g_xdump.maxpos = (mp && *mp) ? atoll(mp) : 4096;
    int32_t hdr[3] = { 1, m->c.hidden, m->c.n_layers };
    fwrite("XDMP", 1, 4, g_xdump.f);
    fwrite(hdr, sizeof hdr, 1, g_xdump.f);
    g_xdump.on = 1;
    atexit(mine_xdump_close);
    fprintf(stderr, "[mine] MoE input dump: %s (positions < %lld)\n", path, (long long)g_xdump.maxpos);
    return 1;
}

/* Called right before layer `layer`'s moe() with its input rows nrm (S rows of D). */
static void mine_xdump(const Model *m, int layer, int pos_base, const float *nrm, int S) {
    if (!mine_xdump_on(m)) return;
    int64_t room = g_xdump.maxpos - pos_base;
    if (room <= 0) return;
    int32_t n = (int32_t)(S < room ? S : room);
    int32_t rec[3] = { layer, pos_base, n };
    fwrite(rec, sizeof rec, 1, g_xdump.f);
    fwrite(nrm, sizeof(float), (size_t)n * (size_t)m->c.hidden, g_xdump.f);
}

#endif /* MINE_XDUMP_H */
