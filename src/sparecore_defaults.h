/* sparecore_defaults.h -- the settings SpareCore engine runs with when nobody sets them.
 *
 * This is the only place they are written. qwen36.c's main() applies them before anything
 * reads one, and start.py reads this same table for the HTTP server, which looks at a few of
 * them itself (the context it plans). A variable that is already in the environment wins.
 * Keep one {"NAME", "value"} per line: start.py parses the lines. */
#ifndef SPARECORE_DEFAULTS_H
#define SPARECORE_DEFAULTS_H
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "compat.h"   /* setenv on Windows */

static const char *const sparecore_defaults[][2] = {
    {"COLI_CUDA", "1"},                  /* the CUDA tier and chain */
    {"MINE_DIRECT", "1"},                /* expert reads unbuffered and overlapped */
    {"MINE_PF", "1"},                    /* read ahead for the next layer */
    {"CUDA_EXPERT_GB", "2.5"},           /* VRAM allowance, GB */
    {"COLI_CUDA_CHAIN_ROWS", "2048"},    /* a prompt's rows per chunk */
    {"RAM_GB", "2.5"},                   /* RAM budget the expert cache is sized from, GB */
    {"COLI_CUDA_CHAIN_MOE", "1"},        /* a decode step's routed experts inside the GPU frame */
    {"MINE_HEAT_AUTO", "0"},             /* no warm start from earlier runs: it changes the text */
    {"MINE_AUTOCAP", "0"},               /* the expert cache keeps the size it got at load */
    {"COLI_KV_PLAN", "0"},               /* the KV cache grows with the conversation */
    {"MINE_GPU_AWAKE", "0"},             /* no keep-alive work on the GPU */
    {"GQ_Q8K", "1"},                     /* the CPU's kernel for GGUF experts */
    {"COLI_HIGH_QOS", "1"},              /* Windows: no power throttling of the engine */
    {"MINE_CAP_LAYERS", "0"},            /* every layer the same number of cache slots */
    {"MINE_OFFER", "3"},                 /* cheaper VRAM swaps */
    {"Q36_GREEDY_CARD", "1"},            /* a greedy token is picked on the GPU */
    {"MINE_FRAME_TRIM", "1"},            /* fewer GPU launches per step */
    {"MINE_EMBED_DISK", "1"},            /* embedding rows read from disk; the RAM holds experts instead */
    {"MINE_EVICT", "want"},              /* which expert leaves the RAM cache */
    {"MINE_OVL", "1"},                   /* compute the experts in RAM while the others are read */
};

static void sparecore_apply_defaults(void) {
    fprintf(stderr, "[sparecore] settings:");
    for (size_t i = 0; i < sizeof sparecore_defaults / sizeof sparecore_defaults[0]; i++) {
        const char *name = sparecore_defaults[i][0], *value = sparecore_defaults[i][1], *env = getenv(name);
        if (!env) setenv(name, value, 1);
        fprintf(stderr, " %s=%s%s", name, env ? env : value, env && strcmp(env, value) ? "(changed)" : "");
    }
    fprintf(stderr, "\n");
}
#endif
