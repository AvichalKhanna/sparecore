/* mine_mxp_format.h: the .mxp file of cold experts at a lower bit width (levers 1 and 5).
 * Written by tools/mxp/mxp_repack.c, read by mine_mxp.h. Little-endian.
 *
 *   [0, 4096)                 MxpHeader, zero-padded
 *   [4096, rec_base)          int32 rec[n_layer * n_expert]: record number of (layer, expert), -1 absent
 *   rec_base + i * rec_bytes  record i: gate (d_ff rows of d_model) | up (same) | down (d_model rows of
 *                             d_ff), each in ggml row-major block order as a GGUF has it, at byte offsets
 *                             0, bytes[0], bytes[0] + bytes[1]; zero-padded to rec_bytes
 *
 * Every record starts on a 4096-byte boundary and is a whole number of 4096-byte blocks, so one
 * unbuffered read fetches an expert. Types are ggml type ids (equal to colibri's GQ_* ids).
 */
#ifndef MINE_MXP_FORMAT_H
#define MINE_MXP_FORMAT_H
#include <stdint.h>

#define MXP_ALIGN 4096
#define MXP_MAGIC 0x3150584Du   /* "MXP1" */
#define MXP_VERSION 1
#define MXP_MAX_LAYERS 64

typedef struct {
    uint32_t magic, version;
    int32_t n_layer, n_expert, d_model, d_ff;
    int32_t type[3];                        /* gate, up, down in the records */
    uint64_t bytes[3];                      /* one expert's gate, up, down */
    uint64_t rec_bytes;                     /* one record, a multiple of MXP_ALIGN */
    uint64_t rec_base;                      /* offset of record 0, a multiple of MXP_ALIGN */
    int32_t n_rec;
    int32_t src_type[3][MXP_MAX_LAYERS];    /* the GGUF's types (gate, up, down) per layer */
} MxpHeader;
_Static_assert(sizeof(MxpHeader) <= MXP_ALIGN, "MxpHeader must fit its page");

#endif /* MINE_MXP_FORMAT_H */
