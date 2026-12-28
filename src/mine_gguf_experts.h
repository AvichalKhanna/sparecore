/* mine_gguf_experts.h: where every routed expert's bytes are in a MoE GGUF.
 *
 * A qwen3moe GGUF stores each layer's experts as three 3-D tensors, blk.L.ffn_{gate,up,down}_exps,
 * with the expert index outermost (ne[2]). So expert e's slice of each tensor is one contiguous
 * run of bytes: [off + e*bytes, off + (e+1)*bytes). This header reads the GGUF header (no tensor
 * data) and returns those offsets and sizes, nothing else: the engine keeps colibri's gguf.h for
 * everything it already does.
 *
 * Header-only: define MINE_GGUF_EXPERTS_IMPLEMENTATION in exactly one translation unit.
 */
#ifndef MINE_GGUF_EXPERTS_H
#define MINE_GGUF_EXPERTS_H

#include <stdint.h>

#define MINE_MAX_LAYERS 128

enum { MINE_GATE = 0, MINE_UP = 1, MINE_DOWN = 2 };

typedef struct MineExpertTensor {
    uint64_t off;        /* absolute file offset of expert 0's slice */
    uint64_t bytes;      /* bytes of one expert's slice */
    uint32_t ggml_type;  /* ggml type id (11 = Q3_K, 12 = Q4_K, 13 = Q5_K, ...) */
    int64_t  ne[3];      /* tensor shape as ggml stores it: ne[2] = n_experts */
} MineExpertTensor;

typedef struct MineExpertMap {
    int n_layers, n_experts, n_used;           /* from <arch>.block_count / expert_count / expert_used_count */
    uint64_t file_size, data_off, alignment;
    MineExpertTensor t[MINE_MAX_LAYERS][3];    /* [layer][MINE_GATE/UP/DOWN] */
    char arch[32];
    char err[256];
} MineExpertMap;

/* 0 on success; on failure -1 and m->err says why. */
int mine_expert_map_load(MineExpertMap *m, const char *path);

static inline uint64_t mine_expert_off(const MineExpertMap *m, int layer, int expert, int which) {
    const MineExpertTensor *t = &m->t[layer][which];
    return t->off + (uint64_t)expert * t->bytes;
}
static inline uint64_t mine_expert_bytes(const MineExpertMap *m, int layer) {
    return m->t[layer][MINE_GATE].bytes + m->t[layer][MINE_UP].bytes + m->t[layer][MINE_DOWN].bytes;
}

/* ======================================================================== implementation */
#ifdef MINE_GGUF_EXPERTS_IMPLEMENTATION

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#define mine__fseek _fseeki64
#define mine__ftell _ftelli64
#else
#define mine__fseek fseeko
#define mine__ftell ftello
#endif

/* ggml block size (elements) and bytes per block, for the types a GGUF expert can have. */
static int mine__ggml_block(uint32_t type, uint64_t *blk, uint64_t *bytes) {
    static const struct { uint32_t t; uint32_t blk, bytes; } T[] = {
        {0, 1, 4}, {1, 1, 2}, {30, 1, 2},           /* F32, F16, BF16 */
        {2, 32, 18}, {3, 32, 20}, {6, 32, 22}, {7, 32, 24}, {8, 32, 34},   /* Q4_0 Q4_1 Q5_0 Q5_1 Q8_0 */
        {10, 256, 84}, {11, 256, 110}, {12, 256, 144}, {13, 256, 176}, {14, 256, 210},  /* Q2_K..Q6_K */
        {16, 256, 66}, {17, 256, 74}, {18, 256, 98}, {19, 256, 50}, {20, 32, 18},       /* IQ2_XXS IQ2_XS IQ3_XXS IQ1_S IQ4_NL */
        {21, 256, 110}, {22, 256, 82}, {23, 256, 136}, {29, 256, 56},                   /* IQ3_S IQ2_S IQ4_XS IQ1_M */
    };
    for (size_t i = 0; i < sizeof T / sizeof T[0]; i++)
        if (T[i].t == type) { *blk = T[i].blk; *bytes = T[i].bytes; return 0; }
    return -1;
}

typedef struct { FILE *f; int bad; } mine__rd;

static uint64_t mine__u(mine__rd *r, int n) {
    uint8_t b[8] = {0};
    if (fread(b, 1, (size_t)n, r->f) != (size_t)n) { r->bad = 1; return 0; }
    uint64_t v = 0;
    for (int i = n - 1; i >= 0; i--) v = (v << 8) | b[i];
    return v;
}

/* Read a GGUF string into out (truncated to cap-1), or skip it when out is NULL. */
static void mine__str(mine__rd *r, char *out, size_t cap) {
    uint64_t n = mine__u(r, 8);
    if (r->bad || n > (1u << 30)) { r->bad = 1; return; }
    if (out) {
        size_t k = n < cap - 1 ? (size_t)n : cap - 1;
        if (fread(out, 1, k, r->f) != k) { r->bad = 1; return; }
        out[k] = 0;
        if (n > k && mine__fseek(r->f, (int64_t)(n - k), SEEK_CUR)) r->bad = 1;
    } else if (mine__fseek(r->f, (int64_t)n, SEEK_CUR)) r->bad = 1;
}

static const int mine__scalar_size[13] = {1, 1, 2, 2, 4, 4, 4, 1, -1, -1, 8, 8, 8};

/* Read a scalar integer value of GGUF type t (as uint64), or skip any value. */
static uint64_t mine__value(mine__rd *r, uint32_t t) {
    if (t == 8) { mine__str(r, NULL, 0); return 0; }
    if (t == 9) {
        uint32_t et = (uint32_t)mine__u(r, 4);
        uint64_t n = mine__u(r, 8);
        if (et > 12 || r->bad) { r->bad = 1; return 0; }
        if (et != 8 && et != 9) {
            if (mine__fseek(r->f, (int64_t)(n * (uint64_t)mine__scalar_size[et]), SEEK_CUR)) r->bad = 1;
        } else {
            for (uint64_t i = 0; i < n && !r->bad; i++) mine__value(r, et);
        }
        return 0;
    }
    if (t > 12 || mine__scalar_size[t] < 0) { r->bad = 1; return 0; }
    return mine__u(r, mine__scalar_size[t]);
}

int mine_expert_map_load(MineExpertMap *m, const char *path) {
    memset(m, 0, sizeof *m);
    m->alignment = 32;
    mine__rd r = {fopen(path, "rb"), 0};
    if (!r.f) { snprintf(m->err, sizeof m->err, "%s: cannot open", path); return -1; }
    mine__fseek(r.f, 0, SEEK_END); m->file_size = (uint64_t)mine__ftell(r.f); mine__fseek(r.f, 0, SEEK_SET);

    if (mine__u(&r, 4) != 0x46554747u) { snprintf(m->err, sizeof m->err, "not a GGUF"); fclose(r.f); return -1; }
    uint32_t version = (uint32_t)mine__u(&r, 4);
    if (version < 2) { snprintf(m->err, sizeof m->err, "GGUF v%u unsupported", version); fclose(r.f); return -1; }
    uint64_t n_tensors = mine__u(&r, 8), n_kv = mine__u(&r, 8);

    char key[256];
    for (uint64_t i = 0; i < n_kv && !r.bad; i++) {
        mine__str(&r, key, sizeof key);
        uint32_t t = (uint32_t)mine__u(&r, 4);
        if (!strcmp(key, "general.architecture") && t == 8) { mine__str(&r, m->arch, sizeof m->arch); continue; }
        uint64_t v = mine__value(&r, t);
        const char *dot = strchr(key, '.');
        if (!strcmp(key, "general.alignment")) m->alignment = v;
        else if (dot && m->arch[0] && !strncmp(key, m->arch, (size_t)(dot - key))) {
            if (!strcmp(dot, ".block_count")) m->n_layers = (int)v;
            else if (!strcmp(dot, ".expert_count")) m->n_experts = (int)v;
            else if (!strcmp(dot, ".expert_used_count")) m->n_used = (int)v;
        }
    }
    if (r.bad || m->n_layers <= 0 || m->n_layers > MINE_MAX_LAYERS || m->n_experts <= 0) {
        snprintf(m->err, sizeof m->err, "bad metadata (layers %d, experts %d)", m->n_layers, m->n_experts);
        fclose(r.f); return -1;
    }

    static const char *kinds[3] = {"ffn_gate_exps", "ffn_up_exps", "ffn_down_exps"};
    int found = 0;
    for (uint64_t i = 0; i < n_tensors && !r.bad; i++) {
        char name[256];
        mine__str(&r, name, sizeof name);
        uint32_t nd = (uint32_t)mine__u(&r, 4);
        if (nd > 4) { r.bad = 1; break; }
        int64_t ne[4] = {1, 1, 1, 1};
        for (uint32_t d = 0; d < nd; d++) ne[d] = (int64_t)mine__u(&r, 8);
        uint32_t type = (uint32_t)mine__u(&r, 4);
        uint64_t off = mine__u(&r, 8);
        int layer = -1, kind = -1, used = 0;
        /* blk.<L>.ffn_<gate|up|down>_exps.weight */
        if (sscanf(name, "blk.%d.%n", &layer, &used) == 1 && used > 0)
            for (int k = 0; k < 3; k++) {
                const size_t n = strlen(kinds[k]);
                if (!strncmp(name + used, kinds[k], n) && !strcmp(name + used + n, ".weight")) kind = k;
            }
        if (kind < 0 || layer < 0 || layer >= m->n_layers) continue;
        uint64_t blk, bb;
        if (nd != 3 || ne[2] != m->n_experts || mine__ggml_block(type, &blk, &bb) || ne[0] % (int64_t)blk) {
            snprintf(m->err, sizeof m->err, "%s: unexpected shape or type %u", name, type);
            fclose(r.f); return -1;
        }
        MineExpertTensor *t = &m->t[layer][kind];
        t->off = off;   /* relative to the data section until fixed up below */
        t->bytes = (uint64_t)ne[0] / blk * bb * (uint64_t)ne[1];
        t->ggml_type = type;
        t->ne[0] = ne[0]; t->ne[1] = ne[1]; t->ne[2] = ne[2];
        found++;
    }
    if (r.bad) { snprintf(m->err, sizeof m->err, "truncated tensor table"); fclose(r.f); return -1; }
    const uint64_t pos = (uint64_t)mine__ftell(r.f);
    fclose(r.f);
    m->data_off = (pos + m->alignment - 1) / m->alignment * m->alignment;
    if (found != 3 * m->n_layers) {
        snprintf(m->err, sizeof m->err, "found %d expert tensors, expected %d", found, 3 * m->n_layers);
        return -1;
    }
    for (int L = 0; L < m->n_layers; L++)
        for (int k = 0; k < 3; k++) {
            MineExpertTensor *t = &m->t[L][k];
            t->off += m->data_off;
            if (t->off + t->bytes * (uint64_t)m->n_experts > m->file_size) {
                snprintf(m->err, sizeof m->err, "blk.%d.%s runs past the end of the file", L, kinds[k]);
                return -1;
            }
        }
    return 0;
}

#endif /* MINE_GGUF_EXPERTS_IMPLEMENTATION */
#endif /* MINE_GGUF_EXPERTS_H */
