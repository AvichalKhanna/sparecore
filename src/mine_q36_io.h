/* mine_q36_io.h: the engine's expert reads through mine_aio (lever 2).
 *
 * colibri's GGUF expert load (qwen36.c load_expert_merged) reads an expert's gate, up and down
 * slices with three gguf_read calls, one after another, each through the file cache. With
 * MINE_DIRECT=1 (this fork's default) the three slices go to the drive at once, unbuffered, into
 * an aligned staging buffer of the calling thread, and the caller copies or interleaves them
 * into its slot from there. MINE_DIRECT=0 leaves colibri's path exactly as it was.
 *
 * Unbuffered reads must start and end on MINE_AIO_ALIGN bounds; a GGUF tensor starts only
 * 32-byte aligned, so each slice is read with at most one extra block on either side and the
 * returned pointer skips to the slice's first byte. Every slice of Qwen3-30B-A3B is a whole
 * number of 4 KiB blocks (675,840 / 884,736 / 1,081,344 bytes), so the overhead is one block.
 *
 * Thread safety: any number of threads may call mine_q36_read concurrently; each uses a staging
 * buffer of its own (thread-local, grown on demand, kept for the thread's life: the loader pool
 * and the OpenMP team are long-lived).
 *
 * Include after gguf.h, in one translation unit. Needs MINE_AIO_IMPLEMENTATION there too.
 */
#ifndef MINE_Q36_IO_H
#define MINE_Q36_IO_H

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "mine_aio.h"

#define MINE_Q36_MAX_PARTS 64
#define MINE_Q36_MAX_SLICES 3

typedef struct {
    int on;                                /* MINE_DIRECT resolved, and every part opened */
    int n_parts;
    MineAio part[MINE_Q36_MAX_PARTS];
    /* totals across threads: the per-turn footer and the harness read these */
    volatile int64_t reads, bytes, wait_ns, experts;
} MineQ36Io;

static MineQ36Io g_mine_io;

static int64_t mine_q36__now_ns(void) {
#ifdef _WIN32
    static LARGE_INTEGER f; LARGE_INTEGER t;
    if (!f.QuadPart) QueryPerformanceFrequency(&f);
    QueryPerformanceCounter(&t);
    return (int64_t)((double)t.QuadPart * 1e9 / (double)f.QuadPart);
#else
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return (int64_t)ts.tv_sec * 1000000000 + ts.tv_nsec;
#endif
}

/* Open every part of g for unbuffered reads, unless MINE_DIRECT=0. Returns 1 when on. A part
 * that refuses unbuffered I/O turns the whole path off (colibri's reads then serve every
 * expert), so the two paths never mix within one run. */
static int mine_q36_io_open(const gguf_ctx *g) {
    const char *e = getenv("MINE_DIRECT");
    g_mine_io.on = 0;
    if (e && !atoi(e)) { fprintf(stderr, "[mine] expert reads: colibri's gguf_read (MINE_DIRECT=0)\n"); return 0; }
    if (g->n_files > MINE_Q36_MAX_PARTS) {
        fprintf(stderr, "[mine] expert reads: %d parts, more than %d: colibri's gguf_read\n", g->n_files, MINE_Q36_MAX_PARTS);
        return 0;
    }
    for (int p = 0; p < g->n_files; p++) {
        const int failed = mine_aio_open(&g_mine_io.part[p], g->paths[p]) != 0;
        if (failed || !g_mine_io.part[p].unbuffered) {
            if (!failed) mine_aio_close(&g_mine_io.part[p]);   /* opened, but through the cache */
            for (int q = 0; q < p; q++) mine_aio_close(&g_mine_io.part[q]);
            fprintf(stderr, "[mine] expert reads: %s refused unbuffered I/O: colibri's gguf_read\n", g->paths[p]);
            return 0;
        }
    }
    g_mine_io.n_parts = g->n_files;
    g_mine_io.on = 1;
    fprintf(stderr, "[mine] expert reads: unbuffered, overlapped, %d part(s) (MINE_DIRECT=0 for colibri's)\n", g->n_files);
    return 1;
}

/* Decode-phase disk profile: mine_q36_io_mark() at the first generated token snapshots the
 * totals; mine_q36_io_profile() reports what the drive did since: the share of wall time with a
 * read in flight, the mean depth while busy, and the throughput while busy. The idle share is
 * what prefetch could still fill. */
static struct { int set; int64_t t0, bytes0, wait0, experts0; uint64_t busy0, depth0; } g_mine_mark;

static void mine_q36__busy(uint64_t *busy, uint64_t *depth) {
    *busy = *depth = 0;
    for (int p = 0; p < g_mine_io.n_parts; p++) { *busy += g_mine_io.part[p].busy_ns; *depth += g_mine_io.part[p].depth_ns; }
}

static void mine_q36_io_mark(void) {
    if (!g_mine_io.on || g_mine_mark.set) return;
    g_mine_mark.set = 1;
    g_mine_mark.t0 = mine_q36__now_ns();
    g_mine_mark.bytes0 = g_mine_io.bytes; g_mine_mark.wait0 = g_mine_io.wait_ns; g_mine_mark.experts0 = g_mine_io.experts;
    mine_q36__busy(&g_mine_mark.busy0, &g_mine_mark.depth0);
}

static void mine_q36_io_profile(FILE *f, int tokens) {
    if (!g_mine_mark.set || tokens <= 0) return;
    uint64_t busy, depth;
    mine_q36__busy(&busy, &depth);
    busy -= g_mine_mark.busy0; depth -= g_mine_mark.depth0;
    const double wall = (double)(mine_q36__now_ns() - g_mine_mark.t0);
    const double mb = (double)(g_mine_io.bytes - g_mine_mark.bytes0) / 1e6;
    if (wall <= 0 || !busy) return;
    fprintf(f, "[mine] decode disk: busy %.1f%% of %.1f s (idle %.1f ms/token), mean depth %.2f while busy, "
               "%.0f MB/s while busy, %.1f MB and %.1f ms engine wait per token, %.1f experts per token\n",
            100.0 * busy / wall, wall / 1e9, (wall - busy) / 1e6 / tokens, (double)depth / busy,
            mb / (busy / 1e9), mb / tokens, (g_mine_io.wait_ns - g_mine_mark.wait0) / 1e6 / tokens,
            (double)(g_mine_io.experts - g_mine_mark.experts0) / tokens);
}

static void mine_q36_io_close(void) {
    if (!g_mine_io.on) return;
    for (int p = 0; p < g_mine_io.n_parts; p++) mine_aio_close(&g_mine_io.part[p]);
    g_mine_io.on = 0;
}

/* Read n slices, slice k being n_bytes[k] bytes at byte rel[k] of tensor t[k], all in flight
 * at once. out[k] points at slice k's first byte in this thread's staging buffer, valid until
 * this thread's next call. 0 on success, -1 if any read failed. */
static int mine_q36_read(int n, const gguf_tensor *const t[], const int64_t rel[], const int64_t n_bytes[],
                         const uint8_t *out[]) {
    static _Thread_local uint8_t *stage;
    static _Thread_local size_t stage_cap;
    MineAioReq req[MINE_Q36_MAX_SLICES];
    uint32_t skip[MINE_Q36_MAX_SLICES];
    size_t at[MINE_Q36_MAX_SLICES], need = 0;
    if (n < 1 || n > MINE_Q36_MAX_SLICES) return -1;
    for (int k = 0; k < n; k++) out[k] = NULL;   /* defined on every failure path too */
    memset(req, 0, sizeof req);
    for (int k = 0; k < n; k++) {
        if (t[k]->file < 0 || t[k]->file >= g_mine_io.n_parts) return -1;
        mine_aio_span(t[k]->off + (uint64_t)rel[k], (uint64_t)n_bytes[k], &req[k].off, &req[k].len, &skip[k]);
        at[k] = need;
        need += req[k].len;
    }
    if (need > stage_cap) {
        mine_aio_free(stage);
        stage = (uint8_t *)mine_aio_alloc(need);
        stage_cap = stage ? need : 0;
        if (!stage) { fprintf(stderr, "[mine] out of memory for a %zu-byte staging buffer\n", need); return -1; }
    }
    const int64_t t0 = mine_q36__now_ns();
    int bad = 0;
    for (int k = 0; k < n; k++) {
        req[k].dst = stage + at[k];
        if (mine_aio_submit(&g_mine_io.part[t[k]->file], &req[k])) bad = 1;
    }
    int64_t got = 0;
    for (int k = 0; k < n; k++) {   /* wait for every issued read, even after a failure: they own stage */
        if (req[k].state == MINE_AIO_ERROR && !req[k].got) { bad = 1; continue; }
        if (mine_aio_wait(&g_mine_io.part[t[k]->file], &req[k])) bad = 1;
        got += req[k].got;
        out[k] = stage + at[k] + skip[k];
    }
    __atomic_add_fetch(&g_mine_io.wait_ns, mine_q36__now_ns() - t0, __ATOMIC_RELAXED);
    __atomic_add_fetch(&g_mine_io.reads, n, __ATOMIC_RELAXED);
    __atomic_add_fetch(&g_mine_io.bytes, got, __ATOMIC_RELAXED);
    __atomic_add_fetch(&g_mine_io.experts, 1, __ATOMIC_RELAXED);
    return bad ? -1 : 0;
}

/* MINE_ZC (on): one slice straight into dst, an aligned buffer of dcap bytes the caller owns,
 * when the slice starts on an aligned file offset and its aligned span fits (the packed layout's
 * experts start on 4 KiB): no staging buffer, no copy. *out is dst then; otherwise the slice goes
 * through mine_q36_read and *out points into this thread's staging. *direct says which. */
static long long g_mine_zc_direct, g_mine_zc_staged;
static int mine_zc_on(void) {
    static int on = -1;
    if (on < 0) { const char *e = getenv("MINE_ZC"); on = !(e && *e == '0'); }
    return on;
}
static int mine_q36_read_into(const gguf_tensor *t, int64_t rel, int64_t n_bytes, uint8_t *dst, size_t dcap,
                              const uint8_t **out, int *direct) {
    *direct = 0; *out = NULL;
    if (dst && t->file >= 0 && t->file < g_mine_io.n_parts && !((uintptr_t)dst & (MINE_AIO_ALIGN - 1))) {
        MineAioReq req; uint32_t skip;
        memset(&req, 0, sizeof req);
        mine_aio_span(t->off + (uint64_t)rel, (uint64_t)n_bytes, &req.off, &req.len, &skip);
        if (!skip && req.len <= dcap) {
            const int64_t t0 = mine_q36__now_ns();
            req.dst = dst;
            int bad = mine_aio_submit(&g_mine_io.part[t->file], &req) != 0;
            if (!(req.state == MINE_AIO_ERROR && !req.got) && mine_aio_wait(&g_mine_io.part[t->file], &req)) bad = 1;
            if (req.state == MINE_AIO_ERROR && !req.got) bad = 1;
            __atomic_add_fetch(&g_mine_io.wait_ns, mine_q36__now_ns() - t0, __ATOMIC_RELAXED);
            __atomic_add_fetch(&g_mine_io.reads, 1, __ATOMIC_RELAXED);
            __atomic_add_fetch(&g_mine_io.bytes, (int64_t)req.got, __ATOMIC_RELAXED);
            __atomic_add_fetch(&g_mine_io.experts, 1, __ATOMIC_RELAXED);
            __atomic_add_fetch(&g_mine_zc_direct, 1, __ATOMIC_RELAXED);
            *out = dst; *direct = 1;
            return bad ? -1 : 0;
        }
    }
    __atomic_add_fetch(&g_mine_zc_staged, 1, __ATOMIC_RELAXED);
    const gguf_tensor *tt[1] = { t }; const int64_t r1[1] = { rel }, n1[1] = { n_bytes };
    return mine_q36_read(1, tt, r1, n1, out);
}

#endif /* MINE_Q36_IO_H */
