/* mine_heat_learn.h: the CUDA tier's HEAT_FILE as a learned routing history (lever 3, dynamic).
 *
 * Stock colibri saves the tier's live heat at exit. That heat grows only for experts the device
 * holds (a resident's hit) or the CPU hands it (qt_note); in chain mode, and for a slot mine keeps
 * low-bit (MINE_MXP, never offered), nothing else warms. A saved file then ranks what happened to
 * be resident, and the next warm start loads that set again: self-reinforcing, whatever the text.
 *
 * Here every routed (layer, expert) is counted where the tier sees a route (the chain's
 * qt_chain_count_rows_mode and the host's qt_issue_mode), resident or not, and the file keeps an
 * exponentially decayed sum of those counts across runs:
 *
 *     saved = old * (1 - f) + counts,   f = min(MINE_HEAT_DECAY_MAX, rows / MINE_HEAT_HALF)
 *
 * with rows the layer-0 routes of this run (prompt + decode tokens). Defaults: f grows by 1 per
 * 2048 rows up to 0.5, so the history follows the last few thousand tokens of use and one run
 * cannot erase it. The load side is stock (warm start in heat order; LFRU starts from heat0 / 2).
 * The file is written to <HEAT_FILE>.tmp and renamed over, so a crash never leaves half a table.
 *
 * MINE_HEAT_LEARN=0 restores stock colibri's save. qwen36.c points HEAT_FILE at
 * <model>.mine_heat when it is unset (MINE_HEAT_AUTO=0: no file), so every machine learns its own.
 * Include in qwen36_tier.c after G.
 */
#ifndef MINE_HEAT_LEARN_H
#define MINE_HEAT_LEARN_H

static uint32_t *G_mine_rc;     /* [nl*ne] routes this run */
static uint64_t G_mine_rows0;   /* layer-0 rows routed this run */

static int mine_heat_learn_on(void) {
    static int on = -1;
    if (on < 0) { const char *e = getenv("MINE_HEAT_LEARN"); on = !(e && *e == '0'); }
    return on;
}

/* Called with G.mx held, from both route paths. */
static inline void mine_heat_note(int layer, const int *eids, int K) {
    if (!mine_heat_learn_on() || layer < 0 || layer >= G.nl) return;
    if (!G_mine_rc) {
        G_mine_rc = (uint32_t *)calloc((size_t)G.nl * (size_t)G.ne, sizeof(uint32_t));
        if (!G_mine_rc) return;
    }
    uint32_t *row = G_mine_rc + (size_t)layer * G.ne;
    for (int k = 0; k < K; k++) {
        const int e = eids[k];
        if (e >= 0 && e < G.ne && row[e] < 0x3FFFFFFFu) row[e]++;
    }
    if (layer == 0) G_mine_rows0++;
}

/* 1 when it wrote the file (or had nothing to learn from and left it alone). */
static int mine_heat_save(const char *hf) {
    if (!G_mine_rc || !G_mine_rows0) return 1;   /* no route seen: keep the history as it is */
    const char *e = getenv("MINE_HEAT_HALF");
    double half = e && atof(e) > 0 ? atof(e) : 2048.0;
    e = getenv("MINE_HEAT_DECAY_MAX");
    double fmax = e && atof(e) > 0 && atof(e) <= 1 ? atof(e) : 0.5;
    double f = (double)G_mine_rows0 / half;
    if (f > fmax) f = fmax;
    const size_t n = (size_t)G.nl * (size_t)G.ne;
    char tmp[4096];
    if (snprintf(tmp, sizeof tmp, "%s.tmp", hf) >= (int)sizeof tmp) return 0;
    FILE *fp = fopen(tmp, "wb");
    if (!fp) { fprintf(stderr, "[mine] heat: cannot write %s; the history is not saved\n", tmp); return 0; }
    uint32_t hdr[3] = { 0x51544831u, (uint32_t)G.nl, (uint32_t)G.ne };
    int ok = fwrite(hdr, 4, 3, fp) == 3;
    uint32_t top = 0;
    for (size_t i = 0; i < n && ok; i++) {
        double v = (G.heat0 ? (double)G.heat0[i] * (1.0 - f) : 0.0) + (double)G_mine_rc[i];
        uint32_t u = v >= 0x3FFFFFFF ? 0x3FFFFFFFu : (uint32_t)(v + 0.5);
        if (u > top) top = u;
        ok = fwrite(&u, 4, 1, fp) == 1;
    }
    ok = (fclose(fp) == 0) && ok;
    if (!ok) { remove(tmp); fprintf(stderr, "[mine] heat: writing %s failed; the history is not saved\n", tmp); return 0; }
#ifdef _WIN32
    remove(hf);   /* rename does not replace on Windows */
#endif
    if (rename(tmp, hf)) { remove(tmp); fprintf(stderr, "[mine] heat: cannot replace %s\n", hf); return 0; }
    fprintf(stderr, "[mine] heat: learned history saved to %s (%llu tokens this run, history weight %.3f, %s)\n",
            hf, (unsigned long long)G_mine_rows0, 1.0 - f, G.heat0 ? "merged with the loaded one" : "first run");
    return 1;
}

#endif /* MINE_HEAT_LEARN_H */
