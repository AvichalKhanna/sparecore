/* Metal glue for the Qwen3.6 engine.
 *
 * One device, one queue, one library compiled from metal/qwen36.metal (built
 * into the executable), tensors, file-mapping windows, the command batch and
 * one thin wrapper per kernel. A wrapper checks sizes, binds buffers and
 * dispatches; it knows nothing about the model. qwen36.c decides what runs
 * and in which order. */
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
#include "qwen36_gpu.h"
#include "ggml_grids.h"
#include "shaders/blockdec_table.h"

static const char q36_source[] = {
#embed "metal/qwen36.metal"
    , 0
};

/* Twins of the argument structs in metal/qwen36.metal: same fields, same order. */
typedef struct { uint32_t n, rows, in, out, mode; float eps; uint32_t group, stride, ld; } q36_dense_args;
typedef struct {
    uint32_t rows, hidden, qh, kv, hd, qd, rotary, heads;
    uint32_t vh, kh, kd, vd, convk, convd, pos, cap;
    uint32_t snap;
    uint32_t low;                               /* DeltaNet: the state has its low plane */
    uint32_t tiled, adirect;                    /* DeltaNet: a GGUF's head order and A (q36_shape) */
} q36_state_args;
typedef struct { uint32_t rows, H, E, K, G, T, shared_gate; } q36_router_args;
typedef struct { uint32_t H, I, K, rows, first, n; uint64_t scales; } q36_expert_args;
typedef struct { uint32_t rows, in, out, type, row_bytes; float scale; uint32_t lpr; } q36_gq_args;
typedef struct {
    uint32_t H, I, K, rows, first, n;
    uint32_t tg, tu, td, rbg, rbu, rbd;
    uint64_t up, down;
    float sg[8], su[8], sd[8];
    uint32_t lpr;                               /* fast mode: a row's lanes (the _vec kernels) */
} q36_expert_gq_args;

enum {
    K_RMSNORM, K_RMSNORM_FAST, K_DOT_I8, K_GATE, K_ADD,
    K_DN_AUX, K_DN_CONV, K_DN_L2, K_DN_DELTA,
    K_ATTN_SPLIT, K_ATTN_ROPE, K_ATTN_KV, K_ATTN, K_ATTN_SCORES, K_ATTN_VALUES,
    K_ROUTER_DOT, K_ROUTER_SOFTMAX, K_ROUTER_SELECT, K_SILU_MUL, K_SHARED_GATE, K_SCALE_ROWS,
    K_EXPERT_GATE_UP, K_EXPERT_DOWN, K_EXPERT_SUM, K_KEEPALIVE, K_DOT_I8_MM,
    K_ATTN_QK, K_ATTN_SOFTMAX, K_ATTN_PV, K_EXPERT_GATE_UP_MM, K_EXPERT_DOWN_MM, K_DN_SCAN, K_ATTN_WEIGHTS,
    K_RMSNORM_ROW, K_ROUTER_SOFTMAX_ROW, K_ROUTER_SELECT_ROW, K_SHARED_GATE_ROW,
    K_DN_DELTA_ROW, K_ATTN_GQA_QK, K_ATTN_GQA_SOFTMAX, K_ATTN_GQA_PV, K_ATTN_GQA_REDUCE,
    K_DOT_I8_VEC4,
    K_DOT_I8_R4_ROWS,
    K_DOT_I8_VEC4_ROWS,
    K_DOT_I8_VEC4_ROWS2, K_DOT_I8_VEC4_ROWS3, K_DOT_I8_VEC4_ROWS4,
    K_DOT_I8_R8_ROWS2, K_DOT_I8_R8_ROWS3, K_DOT_I8_R8_ROWS4,
    K_ATTN_KV_HALF, K_ATTN_QK_HALF, K_ATTN_PV_HALF, K_ATTN_GQA_QK_HALF, K_ATTN_GQA_PV_HALF,
    K_ATTN_QK8, K_ATTN_QK8_HALF, K_ATTN_PV8, K_ATTN_PV8_HALF, K_RMSNORM_WIDE,
    K_ROUTER_SOFTMAX_FAST, K_DN_CHUNK_GRAM, K_DN_CHUNK_INV, K_DN_CHUNK_UW, K_DN_CHUNK_STEP, K_DN_FOLD, K_DN_AUX4,
    K_EXPERT_GATE_UP_MM4, K_EXPERT_DOWN_MM4, K_DOT_I8_R4, K_ROUTER_DOT2,
    K_GQ_DEQUANT, K_DOT_GQ_EXACT, K_DOT_GQ_VEC, K_DOT_GQ_MM, K_DOT_F32, K_EXPERT_GATE_UP_GQ, K_EXPERT_DOWN_GQ,
    K_EXPERT_GATE_UP_GQ_VEC, K_EXPERT_DOWN_GQ_VEC, K_EXPERT_GATE_UP_GQ_MM, K_EXPERT_DOWN_GQ_MM, K_DOT_GQ_ROW32,
    K_EXPERT_GATE_UP_GQ_VEC32, K_EXPERT_DOWN_GQ_VEC16, K_EXPERT_DOWN_GQ_VEC32, K_EXPERT_GATE_UP_GQ_MM4,
    K_EXPERT_DOWN_GQ_MM4, K_EXPERT_GATE_UP_GQ_IDS, K_EXPERT_GATE_UP_GQ_IDS32, K_EXPERT_DOWN_GQ_IDS,
    K_EXPERT_DOWN_GQ_IDS16, K_EXPERT_DOWN_GQ_IDS32, K_EXPERT_GATE_UP_GQ_IDS_R4, K_EXPERT_DOWN_GQ_IDS_R8, K_DOT_GQ_ROW32_R4,
    K_EXPERT_GATE_UP_GQ_IDST, K_EXPERT_DOWN_GQ_IDST, K_ADD_RMSNORM_WIDE, K_SHARED_GATE_SCALE, K_ROUTER_PICK,
    K_DOT_KQ, K_EXPERT_GATE_UP_KQ, K_EXPERT_DOWN_KQ, K_ATTN_PREP, K_ATTN_PREP_HALF, K_DOT_F32_R4,
    K_DOT_KQ8, K_EXPERT_GATE_UP_KQ8, K_EXPERT_DOWN_KQ8, K_ATTN_DEC, K_ATTN_DEC_HALF, K_ATTN_DEC_MERGE,
    K_EXPERT_SUM_NORM, K_ROUTER_ONE, K_DOT_KQ3, K_EXPERT_GATE_UP_KQP, K_DOT_KQS, K_DOT_KQ3S, K_DOT_GQ3_MIX, K_COUNT
};
static const char *const q36_kernel_names[K_COUNT] = {
    "q36_rmsnorm", "q36_rmsnorm_fast", "q36_dot_i8", "q36_gate", "q36_add",
    "q36_dn_aux", "q36_dn_conv", "q36_dn_l2", "q36_dn_delta",
    "q36_attn_split", "q36_attn_rope", "q36_attn_kv", "q36_attn", "q36_attn_scores", "q36_attn_values",
    "q36_router_dot", "q36_router_softmax", "q36_router_select", "q36_silu_mul",
    "q36_shared_gate", "q36_scale_rows", "q36_expert_gate_up", "q36_expert_down", "q36_expert_sum",
    "q36_keepalive", "q36_dot_i8_mm", "q36_attn_qk", "q36_attn_softmax", "q36_attn_pv",
    "q36_expert_gate_up_mm", "q36_expert_down_mm", "q36_dn_scan", "q36_attn_weights",
    "q36_rmsnorm_row", "q36_router_softmax_row", "q36_router_select_row",
    "q36_shared_gate_row",
    "q36_dn_delta_row",
    "q36_attn_gqa_qk", "q36_attn_gqa_softmax", "q36_attn_gqa_pv", "q36_attn_gqa_reduce",
    "q36_dot_i8_vec4",
    "q36_dot_i8_r4_rows",
    "q36_dot_i8_vec4_rows",
    "q36_dot_i8_vec4_rows2", "q36_dot_i8_vec4_rows3", "q36_dot_i8_vec4_rows4",
    "q36_dot_i8_r8_rows2", "q36_dot_i8_r8_rows3", "q36_dot_i8_r8_rows4",
    "q36_attn_kv_half", "q36_attn_qk_half", "q36_attn_pv_half", "q36_attn_gqa_qk_half", "q36_attn_gqa_pv_half",
    "q36_attn_qk8", "q36_attn_qk8_half", "q36_attn_pv8", "q36_attn_pv8_half",
    "q36_rmsnorm_wide", "q36_router_softmax_fast", "q36_dn_chunk_gram", "q36_dn_chunk_inv", "q36_dn_chunk_uw",
    "q36_dn_chunk_step", "q36_dn_fold", "q36_dn_aux4", "q36_expert_gate_up_mm4", "q36_expert_down_mm4", "q36_dot_i8_r4",
    "q36_router_dot2",
    "q36_gq_dequant", "q36_dot_gq_exact", "q36_dot_gq_vec", "q36_dot_gq_mm", "q36_dot_f32", "q36_expert_gate_up_gq",
    "q36_expert_down_gq", "q36_expert_gate_up_gq_vec", "q36_expert_down_gq_vec", "q36_expert_gate_up_gq_mm",
    "q36_expert_down_gq_mm", "q36_dot_gq_row32", "q36_expert_gate_up_gq_vec32", "q36_expert_down_gq_vec16",
    "q36_expert_down_gq_vec32", "q36_expert_gate_up_gq_mm4", "q36_expert_down_gq_mm4", "q36_expert_gate_up_gq_ids",
    "q36_expert_gate_up_gq_ids32", "q36_expert_down_gq_ids", "q36_expert_down_gq_ids16", "q36_expert_down_gq_ids32",
    "q36_expert_gate_up_gq_ids_r4", "q36_expert_down_gq_ids_r8", "q36_dot_gq_row32_r4",
    "q36_expert_gate_up_gq_idst", "q36_expert_down_gq_idst", "q36_add_rmsnorm_wide", "q36_shared_gate_scale",
    "q36_router_pick", "q36_dot_kq", "q36_expert_gate_up_kq", "q36_expert_down_kq",
    "q36_attn_prep", "q36_attn_prep_half", "q36_dot_f32_r4", "q36_dot_kq8", "q36_expert_gate_up_kq8",
    "q36_expert_down_kq8", "q36_attn_dec", "q36_attn_dec_half", "q36_attn_dec_merge", "q36_expert_sum_norm",
    "q36_router_one", "q36_dot_kq3", "q36_expert_gate_up_kqp", "q36_dot_kqs", "q36_dot_kq3s",
    "q36_dot_gq3_mix",
};

static id<MTLDevice> g_device;
static id<MTLBuffer> g_dn_chunk_scratch;       /* q36_dn_chunk: eight prepared chunks */
static id<MTLBuffer> g_gq_table;               /* the GGUF decoders' values (q36_gq_table_fill) */
static id<MTLCommandQueue> g_queue;
static id<MTLComputePipelineState> g_pipe[K_COUNT];
static id<MTLCommandBuffer> g_batch;           /* open, not committed yet */
static id<MTLComputeCommandEncoder> g_encoder;
static id<MTLCommandBuffer> g_last;            /* last committed batch */
static id<MTLCommandBuffer> g_marks[4];        /* q36_gpu_mark's tickets */
static unsigned g_mark_next;
static atomic_int g_failed;                    /* a committed batch ended in error */
static int g_exact;                            /* QWEN36_METAL_EXACT=1: exact kernels everywhere */
/* Batches whose GPU time goes to a timer, up to the next sync. A fast prompt
 * layer commits up to about 260 (its windows, the shared expert, each group
 * of eight experts); past the limit a batch is not timed, and sync says so. */
#define Q36_TIMED_CAPACITY 512
static id<MTLCommandBuffer> g_timed[Q36_TIMED_CAPACITY];
static double *g_timed_ms[Q36_TIMED_CAPACITY];
static uint64_t g_timed_dropped;
static int g_ntimed;

struct q36_tensor {
    __strong id<MTLBuffer> buffer;
    size_t offset, bytes;
};

static char g_device_name[256] = "none";

/* The kernel library on device, compiled from the source built into this
 * object; nil after printing why it failed. */
static id<MTLLibrary> q36_compile(id<MTLDevice> device) {
    /* The kernels are written against IEEE float without fast-math
     * shortcuts; the fixed results of the exact kernels depend on it. */
    MTLCompileOptions *options = [MTLCompileOptions new];
    if (@available(macOS 15.0, *)) {
        options.mathMode = MTLMathModeSafe;
        options.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsPrecise;
    } else {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
        options.fastMathEnabled = NO;
#pragma clang diagnostic pop
    }
    NSError *error = nil;
    id<MTLLibrary> library = [device newLibraryWithSource:[NSString stringWithUTF8String:q36_source]
                                                  options:options error:&error];
    if (!library)
        fprintf(stderr, "[qwen36-metal] kernel compilation failed: %s\n",
                error ? error.localizedDescription.UTF8String : "unknown error");
    return library;
}

const char *q36_gpu_default_device_name(void) {
    static char name[256];
    @autoreleasepool {
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        snprintf(name, sizeof name, "%s", device ? device.name.UTF8String : "");
    }
    return name;
}

int q36_gpu_compile_check(void) {
    @autoreleasepool {
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        id<MTLLibrary> library = device ? q36_compile(device) : nil;
        if (!library) return 0;
        for (int i = 0; i < K_COUNT; i++)
            if (![library newFunctionWithName:@(q36_kernel_names[i])]) {
                fprintf(stderr, "[qwen36-metal] kernel %s missing from the library\n", q36_kernel_names[i]);
                return 0;
            }
    }
    return 1;
}

/* The table of shaders/blockdec_table.h, in which metal/qwen36.metal's GGUF decoders find
 * kvalues_iq4nl (and the grids of the IQ types they will take), as bdtab_fill
 * (backend_vulkan.c) writes it from ggml_grids.h. No kernel here reads the block sizes or
 * vq2's books: they stay zero. */
_Static_assert(BDT_IQ4NL == 214 && BDT_KSIGNS == 86 && BDT_IQ2XXS == 246 && BDT_IQ2XS == 758 && BDT_IQ2S == 1782 &&
               BDT_IQ3XXS == 3830 && BDT_IQ3S == 4086, "metal/qwen36.metal's Q36_BDT_*");
static void q36_gq_table_fill(uint32_t *t) {
    memset(t, 0, (size_t)BDT_WORDS * 4);
    for (int i = 0; i < 128; i++) t[BDT_KSIGNS + i] = GGML_KSIGNS_IQ2XS[i];
    for (int i = 0; i < 16; i++) {
        t[BDT_IQ4NL + i] = (uint32_t)(int32_t)GGML_KVALUES_IQ4NL[i];
        t[BDT_MXFP4 + i] = (uint32_t)(int32_t)GGML_KVALUES_MXFP4[i];
    }
    memcpy(t + BDT_IQ2XXS, GGML_IQ2XXS_GRID, sizeof GGML_IQ2XXS_GRID);
    memcpy(t + BDT_IQ2XS, GGML_IQ2XS_GRID, sizeof GGML_IQ2XS_GRID);
    memcpy(t + BDT_IQ2S, GGML_IQ2S_GRID, sizeof GGML_IQ2S_GRID);
    memcpy(t + BDT_IQ3XXS, GGML_IQ3XXS_GRID, sizeof GGML_IQ3XXS_GRID);
    memcpy(t + BDT_IQ3S, GGML_IQ3S_GRID, sizeof GGML_IQ3S_GRID);
    memcpy(t + BDT_IQ1S, GGML_IQ1S_GRID, sizeof GGML_IQ1S_GRID);
}
/* each grid fills the words up to the next offset, as backend_vulkan.c checks it for bdtab_fill */
_Static_assert(BDT_IQ2XS - BDT_IQ2XXS == sizeof GGML_IQ2XXS_GRID / 4 &&
               BDT_IQ2S - BDT_IQ2XS == sizeof GGML_IQ2XS_GRID / 4 &&
               BDT_IQ3XXS - BDT_IQ2S == sizeof GGML_IQ2S_GRID / 4 &&
               BDT_IQ3S - BDT_IQ3XXS == sizeof GGML_IQ3XXS_GRID / 4 &&
               BDT_IQ1S - BDT_IQ3S == sizeof GGML_IQ3S_GRID / 4 && BDT_VQ2 - BDT_IQ1S == sizeof GGML_IQ1S_GRID / 4,
               "shaders/blockdec_table.h does not match ggml_grids.h");

int q36_gpu_init(void) {
    if (g_device) return 1;
    @autoreleasepool {
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (!device || !device.hasUnifiedMemory) return 0;
        NSError *error = nil;
        id<MTLLibrary> library = q36_compile(device);
        if (!library) return 0;
        for (int i = 0; i < K_COUNT; i++) {
            id<MTLFunction> fn = [library newFunctionWithName:@(q36_kernel_names[i])];
            g_pipe[i] = fn ? [device newComputePipelineStateWithFunction:fn error:&error] : nil;
            /* The SIMD reductions assume 32-lane groups. */
            if (!g_pipe[i] || g_pipe[i].threadExecutionWidth != 32) {
                fprintf(stderr, "[qwen36-metal] pipeline %s unavailable\n", q36_kernel_names[i]);
                for (int j = 0; j <= i; j++) g_pipe[j] = nil;
                return 0;
            }
        }
        g_queue = [device newCommandQueue];
        if (!g_queue) return 0;
        uint32_t *table = malloc((size_t)BDT_WORDS * 4);
        if (table) {
            q36_gq_table_fill(table);
            g_gq_table = [device newBufferWithBytes:table length:(NSUInteger)BDT_WORDS * 4
                                            options:MTLResourceStorageModeShared];
            free(table);
        }
        if (!g_gq_table) {
            g_queue = nil;
            return 0;
        }
        g_device = device;
        snprintf(g_device_name, sizeof g_device_name, "%s", device.name.UTF8String);
        const char *exact = getenv("QWEN36_METAL_EXACT");
        g_exact = exact && !strcmp(exact, "1");
    }
    return 1;
}

static void q36_keepalive_stop(void);

void q36_gpu_cleanup(void) {
    q36_gpu_sync();
    q36_keepalive_stop();
    @autoreleasepool {
        for (int i = 0; i < K_COUNT; i++) g_pipe[i] = nil;
        g_dn_chunk_scratch = nil;
        g_gq_table = nil;
        g_queue = nil;
        g_device = nil;
    }
    snprintf(g_device_name, sizeof g_device_name, "none");
}

void q36_gpu_set_exact(int on) { g_exact = on; }
int q36_gpu_is_exact(void) { return g_exact != 0; }

const char *q36_gpu_device_name(void) {
    return g_device_name;   /* copied at init: no autoreleased string for a C caller */
}

/* ---- tensors ---------------------------------------------------------- */

static q36_tensor *q36_tensor_make(id<MTLBuffer> buffer, size_t offset, size_t bytes) {
    q36_tensor *t = calloc(1, sizeof(*t));
    if (!t) return NULL;
    t->buffer = buffer;
    t->offset = offset;
    t->bytes = bytes;
    return t;
}

q36_tensor *q36_tensor_new(size_t bytes) {
    if (!g_device || !bytes) return NULL;
    /* C callers need not have an autorelease pool. The returned descriptor
     * takes its own strong buffer reference before framework temporaries are
     * drained; failed descriptor allocation releases the buffer in this pool. */
    @autoreleasepool {
        id<MTLBuffer> buffer = [g_device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        if (!buffer) return NULL;
        memset(buffer.contents, 0, bytes);
        return q36_tensor_make(buffer, 0, bytes);
    }
}

q36_tensor *q36_tensor_upload(const void *data, size_t bytes) {
    q36_tensor *t = q36_tensor_new(bytes);
    if (t && data) memcpy(q36_tensor_data(t), data, bytes);
    return t;
}

q36_tensor *q36_tensor_view(q36_tensor *base, size_t offset, size_t bytes) {
    if (!base || offset > base->bytes || bytes > base->bytes - offset) return NULL;
    return q36_tensor_make(base->buffer, base->offset + offset, bytes);
}

void q36_tensor_free(q36_tensor *t) {
    if (!t) return;
    @autoreleasepool { t->buffer = nil; }   /* C callers need not have an autorelease pool */
    free(t);
}

void *q36_tensor_data(q36_tensor *t) {
    return t ? (char *)t->buffer.contents + t->offset : NULL;
}

size_t q36_tensor_bytes(const q36_tensor *t) {
    return t ? t->bytes : 0;
}

/* ---- file mappings ------------------------------------------------------ */

#define Q36_MAX_WINDOWS 1024
#define Q36_WINDOW_BYTES ((size_t)64 << 20)

struct q36_map {
    const char *base;
    size_t bytes, extent, page;
    int count;
    size_t offset[Q36_MAX_WINDOWS], length[Q36_MAX_WINDOWS];
    __strong id<MTLBuffer> window[Q36_MAX_WINDOWS];
};

q36_map *q36_map_new(const void *base, size_t bytes) {
    long page = sysconf(_SC_PAGESIZE);
    if (!g_device || !base || !bytes || page <= 0 || ((uintptr_t)base % (size_t)page)) return NULL;
    q36_map *m = calloc(1, sizeof(*m));
    if (!m) return NULL;
    m->base = base;
    m->bytes = bytes;
    m->page = (size_t)page;
    m->extent = (bytes + m->page - 1) & ~(m->page - 1);
    return m;
}

/* A new window, [begin, end) of the mapping, and the view at offset in it. */
static q36_tensor *q36_map_window(q36_map *m, size_t begin, size_t end, size_t offset, size_t bytes) {
    if (end - begin > (size_t)g_device.maxBufferLength) return NULL;
    id<MTLBuffer> window = [g_device newBufferWithBytesNoCopy:(void *)(m->base + begin) length:end - begin
                                                      options:MTLResourceStorageModeShared deallocator:nil];
    if (!window) return NULL;
    m->offset[m->count] = begin;
    m->length[m->count] = end - begin;
    m->window[m->count] = window;
    m->count++;
    return q36_tensor_make(window, offset - begin, bytes);
}

/* Windows start on multiples of half their size, so any tensor up to 32 MiB
 * fits in one of them; a larger tensor gets a window of its own. */
q36_tensor *q36_map_view(q36_map *m, size_t offset, size_t bytes) {
    if (!m || !bytes || offset > m->bytes || bytes > m->bytes - offset) return NULL;
    for (int i = 0; i < m->count; i++) {
        if (offset >= m->offset[i] && offset - m->offset[i] <= m->length[i] &&
            bytes <= m->length[i] - (offset - m->offset[i]))
            return q36_tensor_make(m->window[i], offset - m->offset[i], bytes);
    }
    if (m->count == Q36_MAX_WINDOWS) return NULL;
    size_t cap = ((size_t)g_device.maxBufferLength < Q36_WINDOW_BYTES ?
                  (size_t)g_device.maxBufferLength : Q36_WINDOW_BYTES) & ~(m->page - 1);
    size_t stride = (cap / 2) & ~(m->page - 1);
    if (stride < m->page) stride = m->page;
    size_t begin = offset / stride * stride;
    size_t end = begin + cap < m->extent ? begin + cap : m->extent;
    if (bytes > end - offset) {
        begin = offset & ~(m->page - 1);
        end = (offset + bytes + m->page - 1) & ~(m->page - 1);
    }
    return q36_map_window(m, begin, end, offset, bytes);
}

q36_tensor *q36_map_view_own(q36_map *m, size_t offset, size_t bytes) {
    if (!m || !bytes || offset > m->bytes || bytes > m->bytes - offset || m->count == Q36_MAX_WINDOWS) return NULL;
    return q36_map_window(m, offset & ~(m->page - 1), (offset + bytes + m->page - 1) & ~(m->page - 1), offset, bytes);
}

void q36_map_free(q36_map *m) {
    if (!m) return;
    for (int i = 0; i < m->count; i++) m->window[i] = nil;
    free(m);
}

/* ---- the command batch -------------------------------------------------- */

/* One serial encoder per batch: each dispatch sees the results of the ones
 * encoded before it, so no explicit barriers are needed. */
static int g_concurrent;                        /* q36_gpu_concurrent */
/* q36_gpu_auto_barriers: a concurrent encoder with a barrier before each dispatch, except between the dispatches of
 * one q36_gpu_together group (g_together_open: the group has one already) */
static int g_auto, g_together, g_together_open;

/* q36_gpu_account: the dispatches encoded and the GPU's busy time of the committed batches (GPUEndTime -
 * GPUStartTime, gaps between dispatches inside a batch included). q36_gpu_profile: each dispatch in a batch of its
 * own, committed and waited for, its time added to its kernel's. */
static _Atomic uint64_t g_dispatches, g_gpu_ns;
static int g_prof_on, g_prof_prev = -1;
static double g_prof_ms[K_COUNT];
static uint64_t g_prof_n[K_COUNT];

static void q36_busy(id<MTLCommandBuffer> cb) {
    double s = cb.GPUEndTime - cb.GPUStartTime;
    if (s > 0 && s < 60) atomic_fetch_add(&g_gpu_ns, (uint64_t)(s * 1e9));
}

static void q36_prof_close(void) {
    if (g_encoder) {
        [g_encoder endEncoding];
        g_encoder = nil;
    }
    if (g_batch) {
        [g_batch commit];
        [g_batch waitUntilCompleted];
        if (g_batch.status == MTLCommandBufferStatusError) atomic_store(&g_failed, 1);
        if (g_prof_prev >= 0) {
            g_prof_ms[g_prof_prev] += (g_batch.GPUEndTime - g_batch.GPUStartTime) * 1e3;
            g_prof_n[g_prof_prev]++;
        }
        q36_busy(g_batch);
        g_last = nil;
        g_batch = nil;
    }
    g_prof_prev = -1;
}

void q36_gpu_account(uint64_t *dispatches, double *gpu_ms) {
    *dispatches = atomic_load(&g_dispatches);
    *gpu_ms = (double)atomic_load(&g_gpu_ns) / 1e6;
}

void q36_gpu_profile(int on) {
    if (g_prof_on) q36_prof_close();
    g_prof_on = on != 0;
}

void q36_gpu_profile_report(FILE *f, int tokens) {
    if (tokens < 1) return;
    int order[K_COUNT], n = 0;
    double total = 0;
    for (int k = 0; k < K_COUNT; k++)
        if (g_prof_n[k]) order[n++] = k, total += g_prof_ms[k];
    for (int i = 1; i < n; i++)
        for (int j = i; j > 0 && g_prof_ms[order[j]] > g_prof_ms[order[j - 1]]; j--) {
            int t = order[j]; order[j] = order[j - 1]; order[j - 1] = t;
        }
    fprintf(f, "[qwen36-metal] QWEN36_PROFILE: %d tokens, %.2f ms a token on the GPU's kernels alone "
               "(each timed by itself):\n", tokens, total / tokens);
    for (int i = 0; i < n && i < 20; i++)
        fprintf(f, "[qwen36-metal]   %-32s %7.3f ms a token  %5.1f calls a token  %5.1f%%\n",
                q36_kernel_names[order[i]], g_prof_ms[order[i]] / tokens, (double)g_prof_n[order[i]] / tokens,
                100 * g_prof_ms[order[i]] / (total > 0 ? total : 1));
    memset(g_prof_ms, 0, sizeof g_prof_ms);
    memset(g_prof_n, 0, sizeof g_prof_n);
}

static id<MTLComputeCommandEncoder> q36_encoder(int kernel) {
    atomic_fetch_add(&g_dispatches, 1);
    if (g_prof_on) {
        q36_prof_close();
        g_prof_prev = kernel;
    }
    if (!g_encoder) {
        if (!g_batch) g_batch = [g_queue commandBuffer];
        g_encoder = [g_batch computeCommandEncoderWithDispatchType:g_concurrent || g_auto ? MTLDispatchTypeConcurrent
                                                                                          : MTLDispatchTypeSerial];
    } else if (g_auto && !(g_together && g_together_open)) {
        [g_encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];   /* after everything encoded before */
    }
    if (g_together) g_together_open = 1;
    [g_encoder setComputePipelineState:g_pipe[kernel]];
    return g_encoder;
}

void q36_gpu_concurrent(int on) {
    on = on != 0;
    if (on == g_concurrent) return;
    if (g_encoder) {                            /* encoders of one batch run in order */
        [g_encoder endEncoding];
        g_encoder = nil;
    }
    g_concurrent = on;
}

void q36_gpu_auto_barriers(int on) {
    on = on != 0;
    if (on == g_auto) return;
    if (g_encoder) {
        [g_encoder endEncoding];
        g_encoder = nil;
    }
    g_auto = on;
    g_together = g_together_open = 0;
}

void q36_gpu_together(int on) {
    g_together = on != 0 && g_auto;
    g_together_open = 0;
}

void q36_gpu_barrier(void) {
    if (g_encoder && g_concurrent) [g_encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];
}

int q36_gpu_flush(void) {
    if (g_prof_on) q36_prof_close();
    if (g_encoder) {
        [g_encoder endEncoding];
        g_encoder = nil;
    }
    if (g_batch) {
        [g_batch addCompletedHandler:^(id<MTLCommandBuffer> cb) {
            if (cb.status == MTLCommandBufferStatusError) atomic_store(&g_failed, 1);
            q36_busy(cb);
        }];
        [g_batch commit];
        g_last = g_batch;
        g_batch = nil;
    }
    return !atomic_load(&g_failed);
}

/* The GPU reports when it started and finished each batch: the time is
 * measured without waiting for anything, and read at the next sync. */
int q36_gpu_flush_timed(double *ms) {
    if (g_batch) {
        if (g_ntimed < Q36_TIMED_CAPACITY) {
            g_timed[g_ntimed] = g_batch;
            g_timed_ms[g_ntimed++] = ms;
        } else g_timed_dropped++;
    }
    return q36_gpu_flush();
}

int q36_gpu_mark(void) {
    if (!q36_gpu_flush()) return 0;
    unsigned t = g_mark_next++ % 4;
    g_marks[t] = g_last;
    return (int)t + 1;
}

int q36_gpu_wait_mark(int mark) {
    if (mark < 1 || mark > 4) return 0;
    @autoreleasepool {
        if (g_marks[mark - 1]) {
            [g_marks[mark - 1] waitUntilCompleted];
            g_marks[mark - 1] = nil;
        }
    }
    return !atomic_load(&g_failed);
}

/* A queue runs its batches in order: waiting for the last one waits for all. */
int q36_gpu_sync(void) {
    @autoreleasepool {
        q36_gpu_flush();
        if (g_last) {
            [g_last waitUntilCompleted];
            g_last = nil;
        }
        for (int i = 0; i < g_ntimed; i++) {
            [g_timed[i] waitUntilCompleted];
            *g_timed_ms[i] += (g_timed[i].GPUEndTime - g_timed[i].GPUStartTime) * 1e3;
            g_timed[i] = nil;
        }
        g_ntimed = 0;
        if (g_timed_dropped) {
            fprintf(stderr, "[qwen36-metal] COLI_TIMERS: %llu batches not timed (more than %d before a sync)\n",
                    (unsigned long long)g_timed_dropped, Q36_TIMED_CAPACITY);
            g_timed_dropped = 0;
        }
    }
    return !atomic_load(&g_failed);
}

/* ---- keep-alive ----------------------------------------------------------- */

/* Decode stops the GPU at every layer (the choices go to the CPU, experts
 * come from disk) and the power manager takes those gaps for idleness: the
 * clocks drop and the same kernels run up to half as fast as alone. While
 * decode runs, a thread keeps one threadgroup of q36_keepalive going on a
 * second queue, as ds4 does for its tensor-parallel decode; it sleeps once
 * the deadline passes. QWEN36_METAL_KEEPALIVE=0 turns it off, to measure. */
/* About 0.1 ms per dispatch on an M1. The engine's batches can wait behind a
 * dispatch of the other queue: with 3 ms dispatches that cost 95 ms per token,
 * at 0.1 ms nothing measurable, and the clocks stay up as well. */
#define Q36_KEEPALIVE_ITERS 3000u
static pthread_mutex_t g_ka_mutex = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t g_ka_wake = PTHREAD_COND_INITIALIZER;
static pthread_t g_ka_thread;
static id<MTLCommandQueue> g_ka_queue;
static id<MTLBuffer> g_ka_buffer;
static int g_ka_state, g_ka_stop;               /* state: 0 not started, 1 running, -1 off */
static uint64_t g_ka_runs;                      /* dispatches completed, under g_ka_mutex */
static double g_ka_until;                       /* monotonic seconds */

static double q36_now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec + (double)t.tv_nsec * 1e-9;
}

static void *q36_keepalive_thread(void *arg) {
    (void)arg;
    const uint32_t iters = Q36_KEEPALIVE_ITERS;
    pthread_mutex_lock(&g_ka_mutex);
    for (;;) {
        while (!g_ka_stop && q36_now() >= g_ka_until) pthread_cond_wait(&g_ka_wake, &g_ka_mutex);
        if (g_ka_stop) break;
        pthread_mutex_unlock(&g_ka_mutex);
        @autoreleasepool {
            id<MTLCommandBuffer> cb = [g_ka_queue commandBuffer];
            id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
            [e setComputePipelineState:g_pipe[K_KEEPALIVE]];
            [e setBuffer:g_ka_buffer offset:0 atIndex:0];
            [e setBytes:&iters length:sizeof(iters) atIndex:1];
            [e dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [e endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
        }
        pthread_mutex_lock(&g_ka_mutex);
        g_ka_runs++;
    }
    pthread_mutex_unlock(&g_ka_mutex);
    return NULL;
}

void q36_gpu_keepalive(double seconds) {
    if (!g_device) return;
    pthread_mutex_lock(&g_ka_mutex);
    if (!g_ka_state) {
        const char *off = getenv("QWEN36_METAL_KEEPALIVE");
        g_ka_state = -1;
        if (!off || strcmp(off, "0")) {
            @autoreleasepool {
                g_ka_queue = [g_device newCommandQueue];
                g_ka_buffer = [g_device newBufferWithLength:256 * sizeof(float) options:MTLResourceStorageModeShared];
            }
            if (g_ka_queue && g_ka_buffer && !pthread_create(&g_ka_thread, NULL, q36_keepalive_thread, NULL))
                g_ka_state = 1;
        }
    }
    g_ka_until = seconds > 0 ? q36_now() + seconds : 0;
    pthread_cond_signal(&g_ka_wake);
    pthread_mutex_unlock(&g_ka_mutex);
}

uint64_t q36_gpu_keepalive_runs(void) {
    pthread_mutex_lock(&g_ka_mutex);
    uint64_t n = g_ka_runs;
    pthread_mutex_unlock(&g_ka_mutex);
    return n;
}

static void q36_keepalive_stop(void) {
    pthread_mutex_lock(&g_ka_mutex);
    int running = g_ka_state == 1;
    g_ka_stop = 1;
    pthread_cond_signal(&g_ka_wake);
    pthread_mutex_unlock(&g_ka_mutex);
    if (running) pthread_join(g_ka_thread, NULL);
    g_ka_state = g_ka_stop = 0;
    @autoreleasepool {
        g_ka_queue = nil;
        g_ka_buffer = nil;
    }
}

/* ---- wrappers ------------------------------------------------------------- */

static int q36_fits(const q36_tensor *t, uint64_t bytes) {
    return t && bytes <= t->bytes;
}

static void q36_bind(id<MTLComputeCommandEncoder> e, q36_tensor *t, NSUInteger index) {
    [e setBuffer:t->buffer offset:t->offset atIndex:index];
}

static void q36_bind_at(id<MTLComputeCommandEncoder> e, q36_tensor *t, uint64_t skip, NSUInteger index) {
    [e setBuffer:t->buffer offset:t->offset + skip atIndex:index];
}

static void q36_threads(id<MTLComputeCommandEncoder> e, uint64_t n) {
    [e dispatchThreads:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:MTLSizeMake(n < 64 ? n : 64, 1, 1)];
}

static void q36_groups(id<MTLComputeCommandEncoder> e, uint64_t x, uint64_t y) {
    [e dispatchThreadgroups:MTLSizeMake(x, y, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
}

/* q36_groups for the decode kernels whose SIMD groups each take their own outputs (the dense and expert rows):
 * QWEN36_SG=2, 4 or 8 puts that many in a threadgroup, so a GPU core holds more of them at once; the outputs and
 * their bits are the same. */
/* Decode's Q4_K, Q6_K and IQ4_XS matrices through q36_dot_kq and q36_expert_*_kq, x in registers for 4 rows, two
 * SIMD groups a threadgroup (llama.cpp's layout); QWEN36_KQ=0 turns it off. Measured 30 December 2026 on an M5 Pro,
 * Qwen3-30B-A3B IQ4_XS: 81 tok/s against 63. */
static int q36_kq_on(void) {
    static int on = -1;
    if (on < 0) {
        const char *v = getenv("QWEN36_KQ");
        on = !(v && !strcmp(v, "0"));
    }
    return on && !g_exact;
}

/* QWEN36_KR=8: the kernels with 8 rows a SIMD group (q36_*_kq8) */
static int q36_kr(void) {
    static int kr = -1;
    if (kr < 0) {
        const char *v = getenv("QWEN36_KR");
        kr = v && !strcmp(v, "8") ? 8 : 4;
    }
    return kr;
}

/* QWEN36_KQ_SPLIT=2, 4 or 8: a dense matrix of at most Q36_SPLIT_OUT outputs (attention's, not the vocabulary's) with
 * that many SIMD groups splitting each 4 rows' blocks (q36_dot_kqs, q36_dot_kq3s); 0 (the default) one SIMD group */
#define Q36_SPLIT_OUT 65536
static int q36_kq_split(void) {
    static int n = -1;
    if (n < 0) {
        const char *v = getenv("QWEN36_KQ_SPLIT");
        n = v ? atoi(v) : 0;
        if (n != 2 && n != 4 && n != 8) n = 0;
    }
    return n;
}

/* every type the decoders read (q36_gq_step): Q8_0, Q2_K .. Q6_K, IQ2_XXS, IQ2_XS, IQ3_XXS, IQ4_NL, IQ3_S, IQ2_S,
 * IQ4_XS; Q4_K, Q6_K and IQ4_XS have llama.cpp's own lane layouts */
/* The types the 4-row kernels read: Q4_K, Q6_K and IQ4_XS in llama.cpp's layouts. QWEN36_KQ=all: every type, the
 * others through the general decoder (q36_gq_step), which was slower on a 2-bit model than the older kernels
 * (Qwen3.6-35B-A3B UD-Q2_K_XL, M5 Pro, 30 December 2026: 37.6 tok/s against 52.6). */
static int q36_kq_type(int t) {
    static int all = -1;
    if (all < 0) {
        const char *v = getenv("QWEN36_KQ");
        all = v && !strcmp(v, "all");
    }
    return t == 12 || t == 14 || t == 23 ||
           (all && (t == 8 || (t >= 10 && t <= 13) || (t >= 16 && t <= 18) || (t >= 20 && t <= 22)));
}

static void q36_groups_kq(id<MTLComputeCommandEncoder> e, uint64_t outputs, uint64_t y, int kr) {
    uint64_t groups = (outputs + kr - 1) / kr;   /* kr rows a SIMD group, two a threadgroup */
    [e dispatchThreadgroups:MTLSizeMake((NSUInteger)((groups + 1) / 2), (NSUInteger)y, 1)
      threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
}

static void q36_groups_sg(id<MTLComputeCommandEncoder> e, int kernel, uint64_t x, uint64_t y) {
    static int sg = -1;
    if (sg < 0) {
        const char *v = getenv("QWEN36_SG");
        int n = v ? atoi(v) : 1;
        sg = n == 2 || n == 4 || n == 8 ? n : 1;
    }
    int n = sg;
    while (n > 1 && g_pipe[kernel].maxTotalThreadsPerThreadgroup < (NSUInteger)(32 * n)) n /= 2;
    [e dispatchThreadgroups:MTLSizeMake((NSUInteger)((x + n - 1) / n), (NSUInteger)y, 1)
      threadsPerThreadgroup:MTLSizeMake((NSUInteger)(32 * n), 1, 1)];
}

static q36_state_args q36_state(const q36_shape *s) {
    return (q36_state_args){
        (uint32_t)s->rows, (uint32_t)s->hidden, (uint32_t)s->q_heads, (uint32_t)s->kv_heads,
        (uint32_t)s->head_dim, (uint32_t)s->q_head_dim, (uint32_t)s->rotary, 0,
        (uint32_t)s->v_heads, (uint32_t)s->k_heads, (uint32_t)s->k_dim, (uint32_t)s->v_dim,
        (uint32_t)s->conv_kernel, (uint32_t)s->conv_dim, (uint32_t)s->pos, (uint32_t)s->cap,
        s->snap > 0 ? (uint32_t)s->snap - 1 : ~0u, 1, s->tiled ? 1u : 0u, s->a_direct ? 1u : 0u};
}

#define F4 (uint64_t)sizeof(float)
/* Batches of at most Q36_ROW_ROWS rows (generation) run the norm, the router's
 * softmax and top-k and the shared gate as one threadgroup per row (the *_row
 * kernels: the same bits, loads in parallel); vectors up to Q36_ROW_MAX floats. */
#define Q36_ROW_ROWS 8
#define Q36_ROW_MAX 4096
static void q36_rows(id<MTLComputeCommandEncoder> e, uint64_t rows) {
    [e dispatchThreadgroups:MTLSizeMake(rows, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

int q36_rmsnorm(q36_tensor *y, q36_tensor *x, q36_tensor *w, int rows, int dim, float eps, int plain) {
    if (rows < 1 || dim < 1 || !q36_fits(x, (uint64_t)rows * dim * F4) ||
        !q36_fits(y, (uint64_t)rows * dim * F4) || !q36_fits(w, (uint64_t)dim * F4)) return 0;
    @autoreleasepool {
        q36_dense_args a = {0, (uint32_t)rows, (uint32_t)dim, 0, plain ? 1u : 0u, eps, 0, 0, 0};
        /* The FAST kernel supports every positive dimension, including tails.
         * Keep the original exact selection as a fallback and for exact mode. */
        int fast = !g_exact && g_pipe[K_RMSNORM_FAST].maxTotalThreadsPerThreadgroup >= 32;
        int row = rows <= Q36_ROW_ROWS && dim <= Q36_ROW_MAX;
        /* a few long rows (decode): a threadgroup per row; many rows: a SIMD group each */
        int wide = fast && rows <= Q36_ROW_ROWS && dim >= 1024 && dim % 4 == 0 && (x->offset | y->offset) % 16 == 0 &&
                   g_pipe[K_RMSNORM_WIDE].maxTotalThreadsPerThreadgroup >= 256;
        id<MTLComputeCommandEncoder> e = q36_encoder(wide ? K_RMSNORM_WIDE : fast ? K_RMSNORM_FAST :
                                                     (row ? K_RMSNORM_ROW : K_RMSNORM));
        q36_bind(e, x, 0); q36_bind(e, w, 1); q36_bind(e, y, 2);
        [e setBytes:&a length:sizeof(a) atIndex:3];
        if (wide) q36_rows(e, (uint64_t)rows);
        else if (fast) q36_groups(e, (uint64_t)rows, 1);
        else if (row) q36_rows(e, (uint64_t)rows);
        else q36_threads(e, (uint64_t)rows);
    }
    return 1;
}

int q36_dot_i8(q36_tensor *y, q36_tensor *x, q36_tensor *q, q36_tensor *sc, int rows, int in, int out) {
    if (rows < 1 || in < 1 || out < 1 || !q36_fits(q, (uint64_t)out * in) || !q36_fits(sc, (uint64_t)out * F4) ||
        !q36_fits(x, (uint64_t)rows * in * F4) || !q36_fits(y, (uint64_t)rows * out * F4)) return 0;
    @autoreleasepool {
        q36_dense_args a = {0, (uint32_t)rows, (uint32_t)in, (uint32_t)out, 0, 0, 0, 0, 0};
        if (!g_exact && rows > 8 && out % 32 == 0 && in % 32 == 0 && x->offset % 16 == 0 && y->offset % 8 == 0) {
            /* prompt batches: the matrix units, not bit-identical (q36_dot_i8_mm) */
            id<MTLComputeCommandEncoder> e = q36_encoder(K_DOT_I8_MM);
            if (!e) return 0;
            q36_bind(e, q, 0); q36_bind(e, sc, 1); q36_bind(e, x, 2); q36_bind(e, y, 3);
            [e setBytes:&a length:sizeof(a) atIndex:4];
            [e setThreadgroupMemoryLength:32 * 32 * F4 atIndex:0];
            [e dispatchThreadgroups:MTLSizeMake((NSUInteger)(rows + 31) / 32, (NSUInteger)(out + 127) / 128, 1)
              threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            return 1;
        }
        int vector = !g_exact && in % 4 == 0, four = !vector && out % 4 == 0;
        if (rows >= 2 && rows <= 8 && (vector || four)) {
            /* a small batch (a speculative verify): each weight read once for every row, each row's bits as
             * in the one-row kernel; up to 4 rows with 4 (fast) or 8 (exact) outputs per SIMD group */
            int per = rows > 4 ? (four ? 4 : 1) : vector ? (out % 4 ? 1 : 4) : (out % 8 ? 4 : 8);
            int k = per == 4 && vector ? K_DOT_I8_VEC4_ROWS2 + rows - 2 : per == 8 ? K_DOT_I8_R8_ROWS2 + rows - 2
                    : vector ? K_DOT_I8_VEC4_ROWS : K_DOT_I8_R4_ROWS;
            id<MTLComputeCommandEncoder> e = q36_encoder(k);
            if (!e) return 0;
            q36_bind(e, q, 0); q36_bind(e, sc, 1); q36_bind(e, x, 2); q36_bind(e, y, 3);
            [e setBytes:&a length:sizeof(a) atIndex:4];
            q36_groups(e, (uint64_t)out / per, 1);
            return 1;
        }
        id<MTLComputeCommandEncoder> e = q36_encoder(vector ? K_DOT_I8_VEC4 : four ? K_DOT_I8_R4 : K_DOT_I8);
        if (!e) return 0;
        q36_bind(e, q, 0); q36_bind(e, sc, 1); q36_bind(e, x, 2); q36_bind(e, y, 3);
        [e setBytes:&a length:sizeof(a) atIndex:4];
        q36_groups(e, (uint64_t)rows * out / (four ? 4 : 1), 1);
    }
    return 1;
}

int q36_dot_i8_heads(q36_tensor *y, q36_tensor *x, q36_tensor *q, q36_tensor *sc, int rows, int in, int out, int group,
                     int stride) {
    /* the weight rows the outputs take: up to the last head's part */
    uint64_t wrows = group > 0 && out % group == 0 ? (uint64_t)(out / group - 1) * stride + group : 0;
    if (g_exact || rows <= 8 || in < 32 || in % 32 || out < 32 || out % 32 || group < 32 || group % 32 || out % group ||
        stride < group || x->offset % 16 || y->offset % 8 || !q36_fits(q, wrows * in) || !q36_fits(sc, wrows * F4) ||
        !q36_fits(x, (uint64_t)rows * in * F4) || !q36_fits(y, (uint64_t)rows * out * F4)) return 0;
    @autoreleasepool {
        q36_dense_args a = {0, (uint32_t)rows, (uint32_t)in, (uint32_t)out, 0, 0, (uint32_t)group, (uint32_t)stride, 0};
        id<MTLComputeCommandEncoder> e = q36_encoder(K_DOT_I8_MM);
        q36_bind(e, q, 0); q36_bind(e, sc, 1); q36_bind(e, x, 2); q36_bind(e, y, 3);
        [e setBytes:&a length:sizeof(a) atIndex:4];
        [e setThreadgroupMemoryLength:32 * 32 * F4 atIndex:0];
        [e dispatchThreadgroups:MTLSizeMake((NSUInteger)(rows + 31) / 32, (NSUInteger)(out + 127) / 128, 1)
          threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }
    return 1;
}

int q36_dot_i8_cols(q36_tensor *y, int ldy, q36_tensor *x, q36_tensor *q, q36_tensor *sc, int rows, int in, int out) {
    if (g_exact || rows <= 8 || in < 32 || in % 32 || out < 32 || out % 32 || ldy < out || ldy % 2 || x->offset % 16 ||
        y->offset % 8 || !q36_fits(q, (uint64_t)out * in) || !q36_fits(sc, (uint64_t)out * F4) ||
        !q36_fits(x, (uint64_t)rows * in * F4) || !q36_fits(y, ((uint64_t)(rows - 1) * ldy + out) * F4)) return 0;
    @autoreleasepool {
        q36_dense_args a = {0, (uint32_t)rows, (uint32_t)in, (uint32_t)out, 0, 0, 0, 0, (uint32_t)ldy};
        id<MTLComputeCommandEncoder> e = q36_encoder(K_DOT_I8_MM);
        q36_bind(e, q, 0); q36_bind(e, sc, 1); q36_bind(e, x, 2); q36_bind(e, y, 3);
        [e setBytes:&a length:sizeof(a) atIndex:4];
        [e setThreadgroupMemoryLength:32 * 32 * F4 atIndex:0];
        [e dispatchThreadgroups:MTLSizeMake((NSUInteger)(rows + 31) / 32, (NSUInteger)(out + 127) / 128, 1)
          threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }
    return 1;
}

int q36_gate(q36_tensor *y, q36_tensor *x, q36_tensor *z, int n, int silu) {
    if (n < 1 || !q36_fits(x, n * F4) || !q36_fits(z, n * F4) || !q36_fits(y, n * F4)) return 0;
    @autoreleasepool {
        q36_dense_args a = {(uint32_t)n, 0, 0, 0, silu ? 1u : 0u, 0, 0, 0, 0};
        id<MTLComputeCommandEncoder> e = q36_encoder(K_GATE);
        q36_bind(e, x, 0); q36_bind(e, z, 1); q36_bind(e, y, 2);
        [e setBytes:&a length:sizeof(a) atIndex:3];
        q36_threads(e, (uint64_t)n);
    }
    return 1;
}

int q36_add_rmsnorm(q36_tensor *sum, q36_tensor *y, q36_tensor *x, q36_tensor *r, q36_tensor *w, int rows, int dim,
                    float eps) {
    uint64_t bytes = (uint64_t)rows * dim * F4;
    if (g_exact || rows < 1 || rows > Q36_ROW_ROWS || dim < 1024 || dim % 4 || !q36_fits(x, bytes) || !q36_fits(r, bytes) ||
        !q36_fits(sum, bytes) || !q36_fits(y, bytes) || !q36_fits(w, (uint64_t)dim * F4) ||
        (x->offset | r->offset | sum->offset | y->offset | w->offset) % 16 ||
        g_pipe[K_ADD_RMSNORM_WIDE].maxTotalThreadsPerThreadgroup < 256) return 0;
    @autoreleasepool {
        q36_dense_args a = {0, (uint32_t)rows, (uint32_t)dim, 0, 0, eps, 0, 0, 0};
        id<MTLComputeCommandEncoder> e = q36_encoder(K_ADD_RMSNORM_WIDE);
        q36_bind(e, x, 0); q36_bind(e, r, 1); q36_bind(e, sum, 2); q36_bind(e, w, 3); q36_bind(e, y, 4);
        [e setBytes:&a length:sizeof(a) atIndex:5];
        q36_rows(e, (uint64_t)rows);
    }
    return 1;
}

int q36_add(q36_tensor *y, q36_tensor *x, q36_tensor *r, int n) {
    if (n < 1 || !q36_fits(x, n * F4) || !q36_fits(r, n * F4) || !q36_fits(y, n * F4)) return 0;
    @autoreleasepool {
        q36_dense_args a = {(uint32_t)n, 0, 0, 0, 0, 0, 0, 0, 0};
        id<MTLComputeCommandEncoder> e = q36_encoder(K_ADD);
        q36_bind(e, x, 0); q36_bind(e, r, 1); q36_bind(e, y, 2);
        [e setBytes:&a length:sizeof(a) atIndex:3];
        q36_threads(e, (uint64_t)n);
    }
    return 1;
}

int q36_dn_aux(q36_tensor *decay, q36_tensor *beta, q36_tensor *x, q36_tensor *a, q36_tensor *b,
               q36_tensor *alog, q36_tensor *dt, const q36_shape *s) {
    uint64_t rows = (uint64_t)s->rows, vh = (uint64_t)s->v_heads, H = (uint64_t)s->hidden;
    if (!rows || !vh || !q36_fits(x, rows * H * F4) || !q36_fits(a, vh * H * F4) || !q36_fits(b, vh * H * F4) ||
        !q36_fits(alog, vh * F4) || !q36_fits(dt, vh * F4) || !q36_fits(decay, rows * vh * F4) ||
        !q36_fits(beta, rows * vh * F4)) return 0;
    @autoreleasepool {
        q36_state_args p = q36_state(s);
        /* batches of 4 rows or more: 4 rows per SIMD group, the same bits (q36_dn_aux4) */
        int four = rows >= 4;
        id<MTLComputeCommandEncoder> e = q36_encoder(four ? K_DN_AUX4 : K_DN_AUX);
        q36_bind(e, x, 0); q36_bind(e, a, 1); q36_bind(e, b, 2); q36_bind(e, alog, 3);
        q36_bind(e, dt, 4); q36_bind(e, decay, 5); q36_bind(e, beta, 6);
        [e setBytes:&p length:sizeof(p) atIndex:7];
        q36_groups(e, four ? (rows + 3) / 4 * vh : rows * vh, 1);
    }
    return 1;
}

int q36_dn_conv(q36_tensor *y, q36_tensor *ring, q36_tensor *x, q36_tensor *w, q36_tensor *snap,
                const q36_shape *s) {
    uint64_t rows = (uint64_t)s->rows, cd = (uint64_t)s->conv_dim, ck = (uint64_t)s->conv_kernel;
    if (!rows || !cd || ck < 2 || !q36_fits(x, rows * cd * F4) || !q36_fits(w, cd * ck * F4) ||
        !q36_fits(ring, cd * (ck - 1) * F4) || !q36_fits(y, rows * cd * F4) || s->snap < 0 ||
        (uint64_t)s->snap > rows || (s->snap && !q36_fits(snap, cd * (ck - 1) * F4))) return 0;
    @autoreleasepool {
        q36_state_args p = q36_state(s);
        id<MTLComputeCommandEncoder> e = q36_encoder(K_DN_CONV);
        q36_bind(e, x, 0); q36_bind(e, w, 1); q36_bind(e, ring, 2); q36_bind(e, y, 3);
        [e setBytes:&p length:sizeof(p) atIndex:4];
        q36_bind(e, s->snap ? snap : ring, 5);
        q36_threads(e, cd);
    }
    return 1;
}

int q36_dn_l2(q36_tensor *y, q36_tensor *x, const q36_shape *s) {
    uint64_t rows = (uint64_t)s->rows, cd = (uint64_t)s->conv_dim;
    if (!rows || !s->k_heads || !q36_fits(x, rows * cd * F4) || !q36_fits(y, rows * cd * F4)) return 0;
    @autoreleasepool {
        q36_state_args p = q36_state(s);
        id<MTLComputeCommandEncoder> e = q36_encoder(K_DN_L2);
        q36_bind(e, x, 0); q36_bind(e, y, 1);
        [e setBytes:&p length:sizeof(p) atIndex:2];
        q36_groups(e, rows * 2 * (uint64_t)s->k_heads, 1);
    }
    return 1;
}

/* Twin of q36_dn_chunk_args in metal/qwen36.metal. */
typedef struct { q36_state_args s; uint32_t first[8], n[8]; uint32_t chunk, capture; } q36_dn_chunk_args;

/* A segment of at most 8 rows of the prompt's DeltaNet chunks: the scan. */
static void q36_dn_short(q36_tensor *out, q36_tensor *state, q36_tensor *qk, q36_tensor *conv, q36_tensor *decay,
                         q36_tensor *beta, q36_tensor *snap, const q36_shape *s, int low, uint32_t first,
                         uint32_t n, int capture) {
    q36_state_args p = q36_state(s);
    p.rows = n;
    p.low = (uint32_t)low;
    p.snap = capture ? n - 1 : ~0u;
    id<MTLComputeCommandEncoder> e = q36_encoder(K_DN_SCAN);
    uint64_t vector_skip = (uint64_t)first * s->conv_dim * F4, scalar_skip = (uint64_t)first * s->v_heads * F4;
    q36_bind_at(e, qk, vector_skip, 0); q36_bind_at(e, conv, vector_skip, 1);
    q36_bind_at(e, decay, scalar_skip, 2); q36_bind_at(e, beta, scalar_skip, 3);
    q36_bind(e, state, 4);
    q36_bind_at(e, out, (uint64_t)first * s->v_heads * 128 * F4, 5);
    [e setBytes:&p length:sizeof(p) atIndex:6];
    q36_bind(e, snap, 7);
    [e dispatchThreadgroups:MTLSizeMake(8, (NSUInteger)s->v_heads, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

/* The prompt's DeltaNet in chunks of 32 rows (metal/qwen36.metal, q36_dn_chunk_*), cut at the
 * snapshot; segments of at most 8 rows run the scan. The state-independent parts of eight
 * chunks take three dispatches, then each chunk one. A state with its low plane is folded into
 * the high one first. The scratch holds eight prepared chunks: 10 MiB for 32 value heads. The
 * private scratch belongs to the one serial Metal backend, not to an expert cache. Encoded
 * commands retain an older buffer if this one grows. */
static int q36_dn_chunk(q36_tensor *out, q36_tensor *state, q36_tensor *qk, q36_tensor *conv,
                        q36_tensor *decay, q36_tensor *beta, q36_tensor *snap, const q36_shape *s, int low) {
    enum { SEGS = 96, STRIDE = 10304 };
    uint32_t first_of[SEGS], n_of[SEGS], capture_of[SEGS];
    int nseg = 0;
    for (uint32_t first = 0; first < (uint32_t)s->rows;) {
        uint32_t n = (uint32_t)s->rows - first;
        if (n > 32) n = 32;
        if (s->snap > 0 && (uint32_t)s->snap > first && (uint32_t)s->snap < first + n) n = (uint32_t)s->snap - first;
        if (nseg == SEGS) return 0;
        first_of[nseg] = first; n_of[nseg] = n;
        capture_of[nseg++] = s->snap > 0 && first + n == (uint32_t)s->snap;
        first += n;
    }
    const int kernels[5] = {K_DN_CHUNK_GRAM, K_DN_CHUNK_INV, K_DN_CHUNK_UW, K_DN_CHUNK_STEP, K_DN_FOLD};
    const NSUInteger shared[5] = {2112 * F4, 2048 * F4, 0, 1024 * F4, 0};
    for (int k = 0; k < 5; k++) {
        id<MTLComputePipelineState> pipe = g_pipe[kernels[k]];
        if (!pipe || pipe.threadExecutionWidth != 32 || pipe.maxTotalThreadsPerThreadgroup < 128 ||
            shared[k] + pipe.staticThreadgroupMemoryLength > g_device.maxThreadgroupMemoryLength) return 0;
    }
    uint64_t bytes = (uint64_t)8 * s->v_heads * STRIDE * F4;
    @autoreleasepool {
        if (!g_dn_chunk_scratch || g_dn_chunk_scratch.length < bytes) {
            id<MTLBuffer> next = [g_device newBufferWithLength:(NSUInteger)bytes options:MTLResourceStorageModePrivate];
            if (!next) return 0;                /* nothing encoded: the caller runs the scan */
            g_dn_chunk_scratch = next;
        }
        if (low) {
            uint32_t cells = (uint32_t)(s->v_heads * 128 * 128);
            id<MTLComputeCommandEncoder> e = q36_encoder(K_DN_FOLD);
            q36_bind(e, state, 0);
            [e setBytes:&cells length:sizeof(cells) atIndex:1];
            q36_threads(e, cells);
        }
        q36_dn_chunk_args a = {q36_state(s), {0}, {0}, 0, 0};
        a.s.low = (uint32_t)low;                /* the update keeps writing the low planes zero */
        for (int i = 0; i < nseg;) {
            if (n_of[i] <= 8) {
                q36_dn_short(out, state, qk, conv, decay, beta, snap, s, low, first_of[i], n_of[i], capture_of[i]);
                i++;
                continue;
            }
            /* the next eight chunks of at least 9 rows: prepared at once */
            int last = i, count = 0;
            for (int j = i; j < nseg && count < 8; j++)
                if (n_of[j] > 8) { a.first[count] = first_of[j]; a.n[count++] = n_of[j]; last = j; }
            id<MTLComputeCommandEncoder> e = q36_encoder(K_DN_CHUNK_GRAM);
            q36_bind(e, qk, 0); q36_bind(e, decay, 1); q36_bind(e, beta, 2);
            [e setBuffer:g_dn_chunk_scratch offset:0 atIndex:3];
            [e setBytes:&a length:sizeof(a) atIndex:4];
            [e setThreadgroupMemoryLength:shared[0] atIndex:0];
            [e dispatchThreadgroups:MTLSizeMake((NSUInteger)count, (NSUInteger)s->v_heads, 1)
              threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            e = q36_encoder(K_DN_CHUNK_INV);
            [e setBuffer:g_dn_chunk_scratch offset:0 atIndex:0];
            [e setBytes:&a length:sizeof(a) atIndex:1];
            [e setThreadgroupMemoryLength:shared[1] atIndex:0];
            [e dispatchThreadgroups:MTLSizeMake((NSUInteger)count, (NSUInteger)s->v_heads, 1)
              threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            e = q36_encoder(K_DN_CHUNK_UW);
            q36_bind(e, qk, 0); q36_bind(e, conv, 1); q36_bind(e, beta, 2);
            [e setBuffer:g_dn_chunk_scratch offset:0 atIndex:3];
            [e setBytes:&a length:sizeof(a) atIndex:4];
            [e dispatchThreadgroups:MTLSizeMake((NSUInteger)count, (NSUInteger)s->v_heads, 2)
              threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            for (int j = i, slot = 0; j <= last; j++) {
                if (n_of[j] <= 8) {             /* a short segment between them */
                    q36_dn_short(out, state, qk, conv, decay, beta, snap, s, low, first_of[j], n_of[j], capture_of[j]);
                    continue;
                }
                a.chunk = (uint32_t)slot++;
                a.capture = capture_of[j];
                e = q36_encoder(K_DN_CHUNK_STEP);
                q36_bind(e, qk, 0); q36_bind(e, state, 1); q36_bind(e, out, 2); q36_bind(e, snap, 3);
                [e setBuffer:g_dn_chunk_scratch offset:0 atIndex:4];
                [e setBytes:&a length:sizeof(a) atIndex:5];
                [e setThreadgroupMemoryLength:shared[3] atIndex:0];
                [e dispatchThreadgroups:MTLSizeMake(4, (NSUInteger)s->v_heads, 1)
                  threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
            i = last + 1;
        }
    }
    return 1;
}

int q36_dn_high_only(const q36_shape *s) {
    return !g_exact && s->k_dim % 32 == 0 && s->k_dim <= 128 && s->v_dim % 4 == 0 && s->conv_dim % 4 == 0;
}

int q36_dn_delta(q36_tensor *out, q36_tensor *state, q36_tensor *qk, q36_tensor *conv,
                 q36_tensor *decay, q36_tensor *beta, q36_tensor *snap, const q36_shape *s) {
    uint64_t rows = (uint64_t)s->rows, vh = (uint64_t)s->v_heads, kd = (uint64_t)s->k_dim, vd = (uint64_t)s->v_dim;
    uint64_t cd = (uint64_t)s->conv_dim;
    if (!rows || !vh || !s->k_heads || vh % (uint64_t)s->k_heads || kd < 1 || kd > 128 || !vd ||
        !q36_fits(qk, rows * cd * F4) || !q36_fits(conv, rows * cd * F4) || !q36_fits(decay, rows * vh * F4) ||
        !q36_fits(beta, rows * vh * F4) || !q36_fits(state, vh * kd * vd * F4) ||
        !q36_fits(out, rows * vh * vd * F4) || s->snap < 0 || (uint64_t)s->snap > rows) return 0;
    /* The low plane of the state: the exact kernels need it; in fast mode the
     * state may have the high plane only, which the fast kernels keep. */
    int low = q36_fits(state, 2 * vh * kd * vd * F4);
    if (s->snap && !q36_fits(snap, (low ? 2 : 1) * vh * kd * vd * F4)) return 0;
    if (!s->snap) snap = state;                 /* bound, never written */
    /* fast mode: q36_dn_scan, not bit-identical; its float4 accesses need
     * 16-byte alignment */
    int fast = q36_dn_high_only(s) &&
               (qk->offset | conv->offset | state->offset | out->offset | snap->offset) % 16 == 0;
    /* Prompt batches in fast mode: chunks of 32 rows on the matrix units
     * (q36_dn_chunk). */
    if (!fast && !low) return 0;
    if (fast && rows > 8 && kd == 128 && vd == 128 && vh <= 64 &&
        q36_dn_chunk(out, state, qk, conv, decay, beta, snap, s, low)) return 1;
    @autoreleasepool {
        q36_state_args p = q36_state(s);
        p.low = (uint32_t)low;
        id<MTLComputeCommandEncoder> e = q36_encoder(fast ? K_DN_SCAN : rows == 1 ? K_DN_DELTA_ROW : K_DN_DELTA);
        q36_bind(e, qk, 0); q36_bind(e, conv, 1); q36_bind(e, decay, 2); q36_bind(e, beta, 3);
        q36_bind(e, state, 4); q36_bind(e, out, 5);
        [e setBytes:&p length:sizeof(p) atIndex:6];
        q36_bind(e, snap, 7);
        if (fast)
            [e dispatchThreadgroups:MTLSizeMake((NSUInteger)(vd + 15) / 16, (NSUInteger)vh, 1)
              threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        else
            q36_groups(e, (vd + 31) / 32, vh);
    }
    return 1;
}

int q36_attn_split(q36_tensor *query, q36_tensor *gate, q36_tensor *key, q36_tensor *q, q36_tensor *k,
                   const q36_shape *s) {
    uint64_t rows = (uint64_t)s->rows, qh = (uint64_t)s->q_heads, kv = (uint64_t)s->kv_heads;
    uint64_t hd = (uint64_t)s->head_dim, qd = (uint64_t)s->q_head_dim;
    if (!rows || !qh || !kv || kv > qh || !q36_fits(q, rows * qh * qd * F4) || !q36_fits(k, rows * kv * hd * F4) ||
        !q36_fits(query, rows * qh * hd * F4) || !q36_fits(gate, rows * qh * hd * F4) ||
        !q36_fits(key, rows * kv * hd * F4)) return 0;
    @autoreleasepool {
        q36_state_args p = q36_state(s);
        id<MTLComputeCommandEncoder> e = q36_encoder(K_ATTN_SPLIT);
        q36_bind(e, q, 0); q36_bind(e, query, 1); q36_bind(e, gate, 2); q36_bind(e, k, 3); q36_bind(e, key, 4);
        [e setBytes:&p length:sizeof(p) atIndex:5];
        q36_threads(e, rows * qh * hd);
    }
    return 1;
}

static uint64_t q36_kv_bytes(const q36_tensor *kc, const q36_shape *s);   /* below, with q36_attn_kv */

int q36_attn_prep(q36_tensor *query, q36_tensor *gate, q36_tensor *key, q36_tensor *kc, q36_tensor *vc, q36_tensor *q,
                  q36_tensor *k, q36_tensor *v, q36_tensor *qn, q36_tensor *kn, q36_tensor *rot, float eps,
                  const q36_shape *s) {
    uint64_t qh = (uint64_t)s->q_heads, kvh = (uint64_t)s->kv_heads, hd = (uint64_t)s->head_dim,
             qd = (uint64_t)s->q_head_dim;
    if (g_exact || s->rows != 1 || hd != 128 || (rot && s->rotary != 128) || !qh || !kvh || kvh > qh ||
        s->pos >= s->cap || !q36_fits(q, qh * qd * F4) || !q36_fits(k, kvh * hd * F4) || !q36_fits(v, kvh * hd * F4) ||
        !q36_fits(query, qh * hd * F4) || !q36_fits(key, kvh * hd * F4) || (qd > hd && !q36_fits(gate, qh * hd * F4)) ||
        (qn && !q36_fits(qn, hd * F4)) || (kn && !q36_fits(kn, hd * F4)) || (rot && !q36_fits(rot, 64 * 2 * F4)))
        return 0;
    uint64_t es = q36_kv_bytes(kc, s);
    int kernel = es == F4 ? K_ATTN_PREP : K_ATTN_PREP_HALF;
    if (!q36_fits(vc, (uint64_t)s->kv_heads * (uint64_t)s->cap * hd * es) ||
        g_pipe[kernel].maxTotalThreadsPerThreadgroup < 32) return 0;
    @autoreleasepool {
        q36_state_args p = q36_state(s);
        struct { uint32_t flags; float eps; } a = {(qn ? 1u : 0u) | (kn ? 2u : 0u) | (rot ? 4u : 0u), eps};
        id<MTLComputeCommandEncoder> e = q36_encoder(kernel);
        q36_bind(e, q, 0); q36_bind(e, k, 1); q36_bind(e, v, 2); q36_bind(e, query, 3);
        q36_bind(e, qd > hd ? gate : query, 4); q36_bind(e, key, 5); q36_bind(e, kc, 6); q36_bind(e, vc, 7);
        q36_bind(e, qn ? qn : query, 8); q36_bind(e, kn ? kn : query, 9); q36_bind(e, rot ? rot : query, 10);
        [e setBytes:&p length:sizeof(p) atIndex:11];
        [e setBytes:&a length:sizeof(a) atIndex:12];
        q36_groups(e, qh + kvh, 1);
    }
    return 1;
}

int q36_attn_rope(q36_tensor *x, q36_tensor *rot, int heads, const q36_shape *s) {
    uint64_t rows = (uint64_t)s->rows, half = (uint64_t)s->rotary / 2;
    if (!rows || heads < 1 || !half || s->rotary > s->head_dim ||
        !q36_fits(x, rows * (uint64_t)heads * (uint64_t)s->head_dim * F4) || !q36_fits(rot, rows * half * 2 * F4))
        return 0;
    @autoreleasepool {
        q36_state_args p = q36_state(s);
        p.heads = (uint32_t)heads;
        id<MTLComputeCommandEncoder> e = q36_encoder(K_ATTN_ROPE);
        q36_bind(e, x, 0); q36_bind(e, rot, 1);
        [e setBytes:&p length:sizeof(p) atIndex:2];
        q36_threads(e, rows * (uint64_t)heads * half);
    }
    return 1;
}

/* The KV cache holds floats, or halves where q36_kv_half: its bytes tell. */
static uint64_t q36_kv_bytes(const q36_tensor *kc, const q36_shape *s) {
    uint64_t rows = (uint64_t)s->kv_heads * (uint64_t)s->cap * (uint64_t)s->head_dim;
    return q36_fits(kc, rows * F4) ? F4 : 2;
}

int q36_kv_half(const q36_shape *s) {
    return !g_exact && s->kv_heads > 0 && s->q_heads == 8 * s->kv_heads && s->head_dim % 64 == 0 &&
           s->head_dim <= 256 &&
           g_pipe[K_ATTN_GQA_QK_HALF].maxTotalThreadsPerThreadgroup >= 128 &&
           g_pipe[K_ATTN_GQA_SOFTMAX].maxTotalThreadsPerThreadgroup >= 256 &&
           g_pipe[K_ATTN_GQA_PV_HALF].maxTotalThreadsPerThreadgroup >= 128;
}

int q36_attn_kv(q36_tensor *kc, q36_tensor *vc, q36_tensor *k, q36_tensor *v, const q36_shape *s) {
    uint64_t rows = (uint64_t)s->rows, kv = (uint64_t)s->kv_heads, hd = (uint64_t)s->head_dim;
    uint64_t es = q36_kv_bytes(kc, s), cache = kv * (uint64_t)s->cap * hd * es;
    if (!rows || s->pos < 0 || (uint64_t)s->pos + rows > (uint64_t)s->cap || !q36_fits(k, rows * kv * hd * F4) ||
        !q36_fits(v, rows * kv * hd * F4) || !q36_fits(kc, cache) || !q36_fits(vc, cache)) return 0;
    @autoreleasepool {
        q36_state_args p = q36_state(s);
        id<MTLComputeCommandEncoder> e = q36_encoder(es == F4 ? K_ATTN_KV : K_ATTN_KV_HALF);
        q36_bind(e, k, 0); q36_bind(e, v, 1); q36_bind(e, kc, 2); q36_bind(e, vc, 3);
        [e setBytes:&p length:sizeof(p) atIndex:4];
        q36_threads(e, rows * kv * hd);
    }
    return 1;
}

int q36_attn(q36_tensor *out, q36_tensor *q, q36_tensor *kc, q36_tensor *vc, q36_tensor *scores, const q36_shape *s) {
    uint64_t rows = (uint64_t)s->rows, qh = (uint64_t)s->q_heads, kv = (uint64_t)s->kv_heads;
    uint64_t hd = (uint64_t)s->head_dim, es = kv ? q36_kv_bytes(kc, s) : F4, cache = kv * (uint64_t)s->cap * hd * es;
    if (!rows || !kv || qh % kv || hd < 1 || hd > 256 || (uint64_t)s->pos + rows > (uint64_t)s->cap ||
        !q36_fits(q, rows * qh * hd * F4) || !q36_fits(out, rows * qh * hd * F4) ||
        !q36_fits(kc, cache) || !q36_fits(vc, cache)) return 0;
    /* A half cache is read by the fast kernels only: every decode step takes
     * the GQA path and every batch of two rows or more the matrix path. */
    int half = es != F4;
    if (half && !q36_kv_half(s)) return 0;
    uint64_t chunk = rows < Q36_ATTN_CHUNK ? rows : Q36_ATTN_CHUNK;
    @autoreleasepool {
        q36_state_args p = q36_state(s);
        /* Decode GQA on matrix units. The first plane is live probabilities;
         * partial PV starts strictly after it, sized by the actual frontier.
         * A 257-token full cache needs more than two planes at hd=256. */
        uint64_t parts = ((uint64_t)s->pos + 256) / 256; /* Q36_GQA_PART */
        if (!g_exact && rows == 1 && qh / kv == 8 && hd % 64 == 0 && (s->pos >= 127 || half) && scores &&
            g_pipe[K_ATTN_GQA_QK].maxTotalThreadsPerThreadgroup >= 128 &&
            g_pipe[K_ATTN_GQA_SOFTMAX].maxTotalThreadsPerThreadgroup >= 256 &&
            g_pipe[K_ATTN_GQA_PV].maxTotalThreadsPerThreadgroup >= 128 &&
            q36_fits(scores, qh * ((uint64_t)s->cap + parts * hd) * F4)) {
            id<MTLComputeCommandEncoder> e = q36_encoder(half ? K_ATTN_GQA_QK_HALF : K_ATTN_GQA_QK);
            q36_bind(e, q, 0); q36_bind(e, kc, 1); q36_bind(e, scores, 2);
            [e setBytes:&p length:sizeof(p) atIndex:3];
            [e setThreadgroupMemoryLength:(64 + 8) * 32 * F4 atIndex:0];
            [e dispatchThreadgroups:MTLSizeMake((NSUInteger)(s->pos + 64) / 64, kv, 1)
              threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            e = q36_encoder(K_ATTN_GQA_SOFTMAX);
            q36_bind(e, scores, 0);
            [e setBytes:&p length:sizeof(p) atIndex:1];
            [e dispatchThreadgroups:MTLSizeMake(qh, 1, 1)
              threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            e = q36_encoder(half ? K_ATTN_GQA_PV_HALF : K_ATTN_GQA_PV);
            q36_bind(e, scores, 0); q36_bind(e, vc, 1);
            [e setBytes:&p length:sizeof(p) atIndex:2];
            [e setThreadgroupMemoryLength:(64 + 8) * 32 * F4 atIndex:0];
            [e dispatchThreadgroups:MTLSizeMake((NSUInteger)hd / 64, (NSUInteger)parts, kv)
              threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            e = q36_encoder(K_ATTN_GQA_REDUCE);
            q36_bind(e, scores, 0); q36_bind(e, out, 1);
            [e setBytes:&p length:sizeof(p) atIndex:2];
            q36_threads(e, qh * hd);
            return 1;
        }
        /* the maxima of every 32 positions after the scores */
        uint64_t tail = chunk * qh * (uint64_t)s->cap * F4, tiles = ((uint64_t)s->cap + 31) / 32;
        if (!g_exact && (rows > 8 || (half && rows > 1)) && qh == 8 * kv && hd % 256 == 0 && scores &&
            q36_fits(scores, tail + chunk * qh * tiles * F4)) {
            /* eight query heads per KV head: the matrices of 32 query vectors
             * (q36_attn_qk8, q36_attn_pv8), not bit-identical */
            for (uint64_t r0 = 0; r0 < rows; r0 += Q36_ATTN_CHUNK) {
                q36_state_args c = p;
                c.rows = (uint32_t)(rows - r0 < Q36_ATTN_CHUNK ? rows - r0 : Q36_ATTN_CHUNK);
                c.pos = p.pos + (uint32_t)r0;
                uint64_t skip = r0 * qh * hd * F4, n = (uint64_t)c.pos + c.rows;
                id<MTLComputeCommandEncoder> e = q36_encoder(half ? K_ATTN_QK8_HALF : K_ATTN_QK8);
                q36_bind_at(e, q, skip, 0); q36_bind(e, kc, 1); q36_bind(e, scores, 2);
                [e setBytes:&c length:sizeof(c) atIndex:3];
                q36_bind_at(e, scores, tail, 4);
                [e setThreadgroupMemoryLength:32 * 32 * F4 atIndex:0];
                [e dispatchThreadgroups:MTLSizeMake((c.rows + 3) / 4, (NSUInteger)(n + 127) / 128, kv)
                  threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                e = q36_encoder(half ? K_ATTN_PV8_HALF : K_ATTN_PV8);
                q36_bind(e, scores, 0); q36_bind(e, vc, 1); q36_bind_at(e, out, skip, 2);
                [e setBytes:&c length:sizeof(c) atIndex:3];
                q36_bind_at(e, scores, tail, 4);
                [e setThreadgroupMemoryLength:32 * 32 * F4 atIndex:0];
                [e dispatchThreadgroups:MTLSizeMake((c.rows + 3) / 4, (NSUInteger)hd / 256, kv)
                  threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            return 1;
        }
        if (!g_exact && (rows > 8 || (half && rows > 1)) && hd % 64 == 0 && scores &&
            q36_fits(scores, chunk * qh * (uint64_t)s->cap * F4)) {
            /* prompt rows, Q36_ATTN_CHUNK at a time: scores, softmax and values on
             * the matrix units (q36_attn_qk), not bit-identical */
            for (uint64_t r0 = 0; r0 < rows; r0 += Q36_ATTN_CHUNK) {
                q36_state_args c = p;
                c.rows = (uint32_t)(rows - r0 < Q36_ATTN_CHUNK ? rows - r0 : Q36_ATTN_CHUNK);
                c.pos = p.pos + (uint32_t)r0;
                uint64_t skip = r0 * qh * hd * F4, n = (uint64_t)c.pos + c.rows;
                id<MTLComputeCommandEncoder> e = q36_encoder(half ? K_ATTN_QK_HALF : K_ATTN_QK);
                q36_bind_at(e, q, skip, 0); q36_bind(e, kc, 1); q36_bind(e, scores, 2);
                [e setBytes:&c length:sizeof(c) atIndex:3];
                [e setThreadgroupMemoryLength:(32 + 16) * 32 * F4 atIndex:0];
                [e dispatchThreadgroups:MTLSizeMake((c.rows + 15) / 16, (NSUInteger)(n + 31) / 32, qh)
                  threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                e = q36_encoder(K_ATTN_SOFTMAX);
                q36_bind(e, scores, 0);
                [e setBytes:&c length:sizeof(c) atIndex:1];
                q36_groups(e, (uint64_t)c.rows * qh, 1);
                e = q36_encoder(half ? K_ATTN_PV_HALF : K_ATTN_PV);
                q36_bind(e, scores, 0); q36_bind(e, vc, 1); q36_bind_at(e, out, skip, 2);
                [e setBytes:&c length:sizeof(c) atIndex:3];
                [e setThreadgroupMemoryLength:(32 + 16) * 32 * F4 atIndex:0];
                [e dispatchThreadgroups:MTLSizeMake((c.rows + 15) / 16, (NSUInteger)hd / 32, qh)
                  threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
            return 1;
        }
        if (half) return 0;                     /* no exact kernel reads a half cache */
        /* decode: the same result from three parallel steps (q36_attn_scores); a small batch (a speculative
         * verify) runs them row after row, each row at its own position, so each row has a decode step's bits */
        if (rows <= 8 && scores && qh / kv <= 8 && q36_fits(scores, 3 * qh * (uint64_t)s->cap * F4)) {
            for (uint64_t r = 0; r < rows; r++) {
                q36_state_args pr = p;
                pr.rows = 1;
                pr.pos = p.pos + (uint32_t)r;
                uint64_t skip = r * qh * hd * F4;
                id<MTLComputeCommandEncoder> e = q36_encoder(K_ATTN_SCORES);
                q36_bind_at(e, q, skip, 0); q36_bind(e, kc, 1); q36_bind(e, scores, 2);
                [e setBytes:&pr length:sizeof(pr) atIndex:3];
                [e dispatchThreadgroups:MTLSizeMake((NSUInteger)(pr.pos + 32) / 32, kv, 1)
                  threadsPerThreadgroup:MTLSizeMake(32 * (NSUInteger)(qh / kv), 1, 1)];
                e = q36_encoder(K_ATTN_WEIGHTS);
                q36_bind(e, scores, 0);
                [e setBytes:&pr length:sizeof(pr) atIndex:1];
                [e dispatchThreadgroups:MTLSizeMake(qh, 1, 1)                   /* Q36_ATTN_THREADS */
                  threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                e = q36_encoder(K_ATTN_VALUES);
                q36_bind(e, scores, 0); q36_bind(e, vc, 1); q36_bind_at(e, out, skip, 2);
                [e setBytes:&pr length:sizeof(pr) atIndex:3];
                [e dispatchThreadgroups:MTLSizeMake((NSUInteger)(hd + 31) / 32, (NSUInteger)(qh + 1) / 2, 1)
                  threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            }
            return 1;
        }
        id<MTLComputeCommandEncoder> e = q36_encoder(K_ATTN);
        q36_bind(e, q, 0); q36_bind(e, kc, 1); q36_bind(e, vc, 2); q36_bind(e, out, 3);
        [e setBytes:&p length:sizeof(p) atIndex:4];
        q36_groups(e, rows * qh, 1);
    }
    return 1;
}

int q36_attn_decode(q36_tensor *out, q36_tensor *q, q36_tensor *kc, q36_tensor *vc, q36_tensor *scratch,
                    const q36_shape *s) {
    uint64_t qh = (uint64_t)s->q_heads, kv = (uint64_t)s->kv_heads, hd = (uint64_t)s->head_dim;
    if (g_exact || s->rows != 1 || !kv || qh != 8 * kv || hd % 32 || hd > 256 || s->pos < 0 || s->pos >= s->cap)
        return 0;
    uint64_t es = q36_kv_bytes(kc, s), cache = kv * (uint64_t)s->cap * hd * es;
    /* positions a threadgroup: 128, or fewer (a multiple of 32) so that there are 64 threadgroups or more over the KV
     * heads; a short context has as many threadgroups as its 32-position steps */
    uint64_t n = (uint64_t)s->pos + 1, want = (64 + kv - 1) / kv;
    uint64_t span = (n + want - 1) / want;
    span = span < 32 ? 32 : span > 128 ? 128 : (span + 31) / 32 * 32;
    uint64_t parts = (n + span - 1) / span;
    uint32_t span32 = (uint32_t)span;
    int kernel = es == F4 ? K_ATTN_DEC : K_ATTN_DEC_HALF;
    if (!q36_fits(q, qh * hd * F4) || !q36_fits(out, qh * hd * F4) || !q36_fits(kc, cache) || !q36_fits(vc, cache) ||
        (parts > 1 && !q36_fits(scratch, parts * qh * (hd + 2) * F4)) || (kc->offset | vc->offset) % 16 ||
        g_pipe[kernel].maxTotalThreadsPerThreadgroup < 256 || g_pipe[K_ATTN_DEC_MERGE].maxTotalThreadsPerThreadgroup < 64)
        return 0;
    @autoreleasepool {
        q36_state_args p = q36_state(s);
        id<MTLComputeCommandEncoder> e = q36_encoder(kernel);
        q36_bind(e, q, 0); q36_bind(e, kc, 1); q36_bind(e, vc, 2); q36_bind(e, out, 3);
        q36_bind(e, parts > 1 ? scratch : out, 4);
        [e setBytes:&p length:sizeof(p) atIndex:5];
        [e setBytes:&span32 length:sizeof(span32) atIndex:6];
        [e dispatchThreadgroups:MTLSizeMake((NSUInteger)parts, (NSUInteger)kv, 1)
          threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        if (parts > 1) {
            e = q36_encoder(K_ATTN_DEC_MERGE);
            q36_bind(e, scratch, 0); q36_bind(e, out, 1);
            [e setBytes:&p length:sizeof(p) atIndex:2];
            [e setBytes:&span32 length:sizeof(span32) atIndex:3];
            q36_threads(e, qh * hd);
        }
    }
    return 1;
}

int q36_router_dot(q36_tensor *y, q36_tensor *x, q36_tensor *q, q36_tensor *sc, int rows, int in, int out) {
    /* FAST uses the dense vector/matrix reductions for actual and lookahead
     * routing. Exact mode retains the ordered router arithmetic below. */
    if (!g_exact) return q36_dot_i8(y, x, q, sc, rows, in, out);
    if (rows < 1 || in < 1 || out < 1 || !q36_fits(q, (uint64_t)out * in) || !q36_fits(sc, (uint64_t)out * F4) ||
        !q36_fits(x, (uint64_t)rows * in * F4) || !q36_fits(y, (uint64_t)rows * out * F4)) return 0;
    @autoreleasepool {
        q36_dense_args a = {0, (uint32_t)rows, (uint32_t)in, (uint32_t)out, 0, 0, 0, 0, 0};
        id<MTLComputeCommandEncoder> e = q36_encoder(K_ROUTER_DOT);
        q36_bind(e, q, 0); q36_bind(e, sc, 1); q36_bind(e, x, 2); q36_bind(e, y, 3);
        [e setBytes:&a length:sizeof(a) atIndex:4];
        q36_threads(e, (uint64_t)rows * out);
    }
    return 1;
}

int q36_router_dot2(q36_tensor *y, q36_tensor *x, q36_tensor *q, q36_tensor *sc,
                    q36_tensor *y2, q36_tensor *x2, q36_tensor *q2, q36_tensor *sc2, int in, int out) {
    if (!g_exact) return q36_dot_i8(y, x, q, sc, 1, in, out) && q36_dot_i8(y2, x2, q2, sc2, 1, in, out);
    if (in < 1 || out < 1 || !q36_fits(q, (uint64_t)out * in) || !q36_fits(sc, (uint64_t)out * F4) ||
        !q36_fits(x, (uint64_t)in * F4) || !q36_fits(y, (uint64_t)out * F4) || !q36_fits(q2, (uint64_t)out * in) ||
        !q36_fits(sc2, (uint64_t)out * F4) || !q36_fits(x2, (uint64_t)in * F4) || !q36_fits(y2, (uint64_t)out * F4))
        return 0;
    @autoreleasepool {
        q36_dense_args a = {0, 1, (uint32_t)in, (uint32_t)out, 0, 0, 0, 0, 0};
        id<MTLComputeCommandEncoder> e = q36_encoder(K_ROUTER_DOT2);
        q36_bind(e, q, 0); q36_bind(e, sc, 1); q36_bind(e, x, 2); q36_bind(e, y, 3);
        [e setBytes:&a length:sizeof(a) atIndex:4];
        q36_bind(e, q2, 5); q36_bind(e, sc2, 6); q36_bind(e, x2, 7); q36_bind(e, y2, 8);
        q36_threads(e, 2 * (uint64_t)out);
    }
    return 1;
}

int q36_shared_dot(q36_tensor *y, q36_tensor *x, q36_tensor *q, q36_tensor *sc, int rows, int in, int out) {
    if (!g_exact) return q36_dot_i8(y, x, q, sc, rows, in, out);
    return q36_router_dot(y, x, q, sc, rows, in, out);
}

int q36_router_softmax(q36_tensor *prob, q36_tensor *logits, q36_tensor *bias, int rows, int experts) {
    if (rows < 1 || experts < 1 || !q36_fits(logits, (uint64_t)rows * experts * F4) ||
        !q36_fits(prob, (uint64_t)rows * experts * F4) || !q36_fits(bias, (uint64_t)experts * F4)) return 0;
    @autoreleasepool {
        q36_router_args a = {(uint32_t)rows, 0, (uint32_t)experts, 0, 1, 0, 0};
        int row = rows <= Q36_ROW_ROWS && experts <= Q36_ROW_MAX;
        /* fast mode: a threadgroup per row and the sum in parallel, not in expert
         * order on one thread, for every batch size (the same bits in any batch) */
        int fast = !g_exact && g_pipe[K_ROUTER_SOFTMAX_FAST].maxTotalThreadsPerThreadgroup >= 256;
        id<MTLComputeCommandEncoder> e = q36_encoder(fast ? K_ROUTER_SOFTMAX_FAST : row ? K_ROUTER_SOFTMAX_ROW
                                                                                      : K_ROUTER_SOFTMAX);
        q36_bind(e, logits, 0); q36_bind(e, bias, 1); q36_bind(e, prob, 2);
        [e setBytes:&a length:sizeof(a) atIndex:3];
        if (fast || row) q36_rows(e, (uint64_t)rows); else q36_threads(e, (uint64_t)rows);
    }
    return 1;
}

int q36_router_select(q36_tensor *ids, q36_tensor *weights, q36_tensor *prob, int rows, int experts,
                      int topk, int groups, int topk_groups) {
    if (rows < 1 || experts < 1 || experts > 256 || topk < 1 || topk > 8 || topk > experts ||
        groups < 1 || experts % groups || !q36_fits(prob, (uint64_t)rows * experts * F4) ||
        !q36_fits(ids, (uint64_t)rows * topk * 4) || !q36_fits(weights, (uint64_t)rows * topk * F4)) return 0;
    @autoreleasepool {
        q36_router_args a = {(uint32_t)rows, 0, (uint32_t)experts, (uint32_t)topk, (uint32_t)groups,
                             (uint32_t)topk_groups, 0};
        int row = rows <= Q36_ROW_ROWS && groups == 1;
        id<MTLComputeCommandEncoder> e = q36_encoder(row ? K_ROUTER_SELECT_ROW : K_ROUTER_SELECT);
        q36_bind(e, prob, 0); q36_bind(e, ids, 1); q36_bind(e, weights, 2);
        [e setBytes:&a length:sizeof(a) atIndex:3];
        if (row) q36_rows(e, (uint64_t)rows); else q36_threads(e, (uint64_t)rows);
    }
    return 1;
}

int q36_silu_mul(q36_tensor *h, q36_tensor *g, q36_tensor *u, int n) {
    if (n < 1 || !q36_fits(g, n * F4) || !q36_fits(u, n * F4) || !q36_fits(h, n * F4)) return 0;
    @autoreleasepool {
        q36_dense_args a = {(uint32_t)n, 0, 0, 0, 0, 0, 0, 0, 0};
        id<MTLComputeCommandEncoder> e = q36_encoder(K_SILU_MUL);
        q36_bind(e, u, 0); q36_bind(e, g, 1); q36_bind(e, h, 2);
        [e setBytes:&a length:sizeof(a) atIndex:3];
        q36_threads(e, (uint64_t)n);
    }
    return 1;
}

int q36_shared_gate(q36_tensor *gate, q36_tensor *x, q36_tensor *w, int rows, int hidden) {
    if (rows < 1 || hidden < 1 || !q36_fits(x, (uint64_t)rows * hidden * F4) ||
        !q36_fits(gate, (uint64_t)rows * F4) || (w && !q36_fits(w, (uint64_t)hidden * F4))) return 0;
    @autoreleasepool {
        q36_router_args a = {(uint32_t)rows, (uint32_t)hidden, 0, 0, 1, 0, w ? 1u : 0u};
        int row = rows <= Q36_ROW_ROWS && w && hidden <= Q36_ROW_MAX;
        id<MTLComputeCommandEncoder> e = q36_encoder(row ? K_SHARED_GATE_ROW : K_SHARED_GATE);
        q36_bind(e, x, 0); q36_bind(e, w ? w : x, 1); q36_bind(e, gate, 2);
        [e setBytes:&a length:sizeof(a) atIndex:3];
        if (row) q36_rows(e, (uint64_t)rows); else q36_threads(e, (uint64_t)rows);
    }
    return 1;
}

int q36_shared_gate_scale(q36_tensor *shared, q36_tensor *x, q36_tensor *w, int rows, int hidden) {
    uint64_t bytes = (uint64_t)rows * hidden * F4;
    if (g_exact || !w || rows < 1 || rows > Q36_ROW_ROWS || hidden < 4 || hidden % 4 || !q36_fits(x, bytes) ||
        !q36_fits(shared, bytes) || !q36_fits(w, (uint64_t)hidden * F4) || (x->offset | shared->offset | w->offset) % 16 ||
        g_pipe[K_SHARED_GATE_SCALE].maxTotalThreadsPerThreadgroup < 256) return 0;
    @autoreleasepool {
        q36_router_args a = {(uint32_t)rows, (uint32_t)hidden, 0, 0, 1, 0, 1};
        id<MTLComputeCommandEncoder> e = q36_encoder(K_SHARED_GATE_SCALE);
        q36_bind(e, x, 0); q36_bind(e, w, 1); q36_bind(e, shared, 2);
        [e setBytes:&a length:sizeof(a) atIndex:3];
        q36_rows(e, (uint64_t)rows);
    }
    return 1;
}

int q36_router_pick(q36_tensor *ids, q36_tensor *weights, q36_tensor *prob, q36_tensor *logits, q36_tensor *bias,
                    int rows, int experts, int topk) {
    if (g_exact || rows < 1 || rows > Q36_ROW_ROWS || experts < 1 || experts > 256 || topk < 1 || topk > 8 ||
        topk > experts || !q36_fits(logits, (uint64_t)rows * experts * F4) ||
        !q36_fits(prob, (uint64_t)rows * experts * F4) || !q36_fits(bias, (uint64_t)experts * F4) ||
        !q36_fits(ids, (uint64_t)rows * topk * 4) || !q36_fits(weights, (uint64_t)rows * topk * F4) ||
        g_pipe[K_ROUTER_PICK].maxTotalThreadsPerThreadgroup < 256 ||
        g_pipe[K_ROUTER_SOFTMAX_FAST].maxTotalThreadsPerThreadgroup < 256) return 0;
    @autoreleasepool {
        q36_router_args a = {(uint32_t)rows, 0, (uint32_t)experts, (uint32_t)topk, 1, 0, 0};
        id<MTLComputeCommandEncoder> e = q36_encoder(K_ROUTER_PICK);
        q36_bind(e, logits, 0); q36_bind(e, bias, 1); q36_bind(e, prob, 2); q36_bind(e, ids, 3);
        q36_bind(e, weights, 4);
        [e setBytes:&a length:sizeof(a) atIndex:5];
        q36_rows(e, (uint64_t)rows);
    }
    return 1;
}

int q36_router_one(q36_tensor *ids, q36_tensor *weights, q36_tensor *prob, q36_tensor *logits, q36_tensor *bias,
                   q36_tensor *x, q36_tensor *w, int in, int experts, int topk) {
    if (g_exact || in < 4 || in % 4 || experts < 1 || experts > 256 || topk < 1 || topk > 8 || topk > experts ||
        !q36_fits(w, (uint64_t)experts * in * F4) || !q36_fits(x, (uint64_t)in * F4) ||
        !q36_fits(logits, (uint64_t)experts * F4) || !q36_fits(prob, (uint64_t)experts * F4) ||
        !q36_fits(bias, (uint64_t)experts * F4) || !q36_fits(ids, (uint64_t)topk * 4) ||
        !q36_fits(weights, (uint64_t)topk * F4) || (w->offset | x->offset) % 16 ||
        g_pipe[K_ROUTER_ONE].maxTotalThreadsPerThreadgroup < 256) return 0;
    @autoreleasepool {
        q36_router_args a = {1, (uint32_t)in, (uint32_t)experts, (uint32_t)topk, 1, 0, 0};
        id<MTLComputeCommandEncoder> e = q36_encoder(K_ROUTER_ONE);
        q36_bind(e, w, 0); q36_bind(e, x, 1); q36_bind(e, logits, 2); q36_bind(e, bias, 3); q36_bind(e, prob, 4);
        q36_bind(e, ids, 5); q36_bind(e, weights, 6);
        [e setBytes:&a length:sizeof(a) atIndex:7];
        q36_rows(e, 1);
    }
    return 1;
}

int q36_scale_rows(q36_tensor *x, q36_tensor *s, int rows, int hidden) {
    if (rows < 1 || hidden < 1 || !q36_fits(x, (uint64_t)rows * hidden * F4) || !q36_fits(s, (uint64_t)rows * F4))
        return 0;
    @autoreleasepool {
        q36_router_args a = {(uint32_t)rows, (uint32_t)hidden, 0, 0, 1, 0, 0};
        id<MTLComputeCommandEncoder> e = q36_encoder(K_SCALE_ROWS);
        q36_bind(e, x, 0); q36_bind(e, s, 1);
        [e setBytes:&a length:sizeof(a) atIndex:2];
        q36_threads(e, (uint64_t)rows * hidden);
    }
    return 1;
}

/* Bytes of one expert slot: three planar int4 matrices (3n/2 bytes), then,
 * from byte `scales`, their 3n/64 float scales. */
static uint64_t q36_slot_bytes(int hidden, int inter, size_t scales) {
    uint64_t n = (uint64_t)hidden * inter;
    if (scales < 3 * n / 2) return UINT64_MAX;
    return (uint64_t)scales + 3 * (n / 64) * F4;
}

/* Every pair names a bound slot and a choice inside the batch. The CPU wrote
 * the pairs, so reading them back here costs nothing. */
static int q36_pairs_ok(q36_tensor *pairs, int first, int n, q36_tensor *const slots[8], int rows, int topk,
                        uint64_t slot_bytes) {
    uint64_t choices = (uint64_t)rows * topk;
    if (first < 0 || n < 1 || choices > 0x10000000u || !q36_fits(pairs, ((uint64_t)first + n) * 4)) return 0;
    const uint32_t *p = (const uint32_t *)q36_tensor_data(pairs) + first;
    for (int i = 0; i < n; i++) {
        uint32_t slot = p[i] >> 28;
        if (slot > 7 || (p[i] & 0x0fffffffu) >= choices || !q36_fits(slots[slot], slot_bytes)) return 0;
    }
    return 1;
}

/* Where each slot's choices sit in pairs[first, first + n); the largest count,
 * or 0 when a slot's choices are not contiguous. */
static uint32_t q36_expert_ranges(q36_tensor *pairs, int first, int n, uint32_t off[8], uint32_t cnt[8]) {
    const uint32_t *pp = (const uint32_t *)q36_tensor_data(pairs) + first;
    uint32_t most = 0;
    memset(off, 0, 8 * sizeof(uint32_t));
    memset(cnt, 0, 8 * sizeof(uint32_t));
    for (int i = 0; i < n; i++) {
        uint32_t slot = pp[i] >> 28;
        if (slot > 7) return 0;
        if (!cnt[slot]) off[slot] = (uint32_t)i;
        else if (off[slot] + cnt[slot] != (uint32_t)i) return 0;
        if (++cnt[slot] > most) most = cnt[slot];
    }
    return most;
}

static int q36_experts(int kernel, q36_tensor *out, uint64_t out_bytes, q36_tensor *in, uint64_t in_bytes,
                       q36_tensor *pairs, int first, int n, q36_tensor *const slots[8], int rows, int hidden,
                       int inter, int topk, size_t scales, int width) {
    if (rows < 1 || topk < 1 || topk > 8 || hidden < 64 || inter < 64 || hidden % 64 || inter % 64 ||
        scales % 4 || !q36_fits(out, out_bytes) || !q36_fits(in, in_bytes) ||
        !q36_pairs_ok(pairs, first, n, slots, rows, topk, q36_slot_bytes(hidden, inter, scales))) return 0;
    @autoreleasepool {
        q36_expert_args a = {(uint32_t)hidden, (uint32_t)inter, (uint32_t)topk, (uint32_t)rows,
                             (uint32_t)first, (uint32_t)n, (uint64_t)scales};
        struct { uint32_t off[8], cnt[8]; } rg;
        uint32_t tile = 0;
        if (!g_exact && rows > 8 && (kernel == K_EXPERT_GATE_UP || kernel == K_EXPERT_DOWN))
            tile = q36_expert_ranges(pairs, first, n, rg.off, rg.cnt);
        if (tile > 0 && in->offset % 16 == 0 && out->offset % 8 == 0) {
            /* prompt batches on the matrix units (q36_expert_*_mm): up to 64
             * choices of a slot and 64 columns per threadgroup, the last one as
             * many row blocks of 8 as the slot has left */
            int gate_up = kernel == K_EXPERT_GATE_UP;
            NSUInteger cols = gate_up ? (NSUInteger)inter / 32 : (NSUInteger)hidden / 64;
            /* the last tile of each slot with 1 to 4 row blocks: q36_expert_*_mm4 */
            id<MTLComputeCommandEncoder> e = q36_encoder(gate_up ? K_EXPERT_GATE_UP_MM4 : K_EXPERT_DOWN_MM4);
            q36_bind(e, in, 0); q36_bind(e, pairs, 1); q36_bind(e, out, 2);
            [e setBytes:&a length:sizeof(a) atIndex:3];
            for (int k = 0; k < 8; k++) q36_bind(e, slots[k] ? slots[k] : pairs, (NSUInteger)(4 + k));
            [e setBytes:&rg length:sizeof(rg) atIndex:12];
            [e dispatchThreadgroups:MTLSizeMake(1, cols, 8) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            if (tile <= 32) return 1;           /* no slot has a tile of 5 row blocks or more */
            e = q36_encoder(gate_up ? K_EXPERT_GATE_UP_MM : K_EXPERT_DOWN_MM);
            [e setThreadgroupMemoryLength:64 * 32 * F4 atIndex:0];
            [e dispatchThreadgroups:MTLSizeMake((tile + 63) / 64, cols, 8) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            return 1;
        }
        id<MTLComputeCommandEncoder> e = q36_encoder(kernel);
        q36_bind(e, in, 0); q36_bind(e, pairs, 1); q36_bind(e, out, 2);
        [e setBytes:&a length:sizeof(a) atIndex:3];
        for (int k = 0; k < 8; k++) q36_bind(e, slots[k] ? slots[k] : pairs, (NSUInteger)(4 + k));
        NSUInteger most = g_pipe[kernel].maxTotalThreadsPerThreadgroup;
        [e dispatchThreads:MTLSizeMake((NSUInteger)width, (NSUInteger)n, 1)
            threadsPerThreadgroup:MTLSizeMake(most < 64 ? most : 64, 1, 1)];
    }
    return 1;
}

int q36_expert_gate_up(q36_tensor *h, q36_tensor *x, q36_tensor *pairs, int first, int n,
                       q36_tensor *const slots[8], int rows, int hidden, int inter, int topk, size_t scales) {
    uint64_t choices = (uint64_t)rows * topk;
    return q36_experts(K_EXPERT_GATE_UP, h, choices * inter * F4, x, (uint64_t)rows * hidden * F4, pairs, first, n,
                       slots, rows, hidden, inter, topk, scales, inter);
}

int q36_expert_down(q36_tensor *y, q36_tensor *h, q36_tensor *pairs, int first, int n,
                    q36_tensor *const slots[8], int rows, int hidden, int inter, int topk, size_t scales) {
    uint64_t choices = (uint64_t)rows * topk;
    return q36_experts(K_EXPERT_DOWN, y, choices * hidden * F4, h, choices * inter * F4, pairs, first, n,
                       slots, rows, hidden, inter, topk, scales, hidden);
}

int q36_expert_sum(q36_tensor *out, q36_tensor *y, q36_tensor *weights, q36_tensor *shared,
                   q36_tensor *residual, int rows, int hidden, int topk) {
    uint64_t cells = (uint64_t)rows * hidden;
    if (rows < 1 || hidden < 1 || topk < 1 || topk > 8 || cells > UINT32_MAX ||
        !q36_fits(out, cells * F4) || !q36_fits(y, cells * topk * F4) ||
        !q36_fits(weights, (uint64_t)rows * topk * F4) || !q36_fits(shared, cells * F4) ||
        !q36_fits(residual, cells * F4)) return 0;
    @autoreleasepool {
        q36_expert_args a = {(uint32_t)hidden, 0, (uint32_t)topk, (uint32_t)rows, 0, 0, 0};
        id<MTLComputeCommandEncoder> e = q36_encoder(K_EXPERT_SUM);
        q36_bind(e, y, 0); q36_bind(e, weights, 1); q36_bind(e, shared, 2);
        q36_bind(e, residual, 3); q36_bind(e, out, 4);
        [e setBytes:&a length:sizeof(a) atIndex:5];
        q36_threads(e, cells);
    }
    return 1;
}

int q36_expert_sum_norm(q36_tensor *out, q36_tensor *normal, q36_tensor *y, q36_tensor *weights, q36_tensor *shared,
                        q36_tensor *residual, q36_tensor *w, int rows, int hidden, int topk, float eps) {
    uint64_t cells = (uint64_t)rows * hidden;
    if (g_exact || rows < 1 || rows > Q36_ROW_ROWS || hidden < 4 || hidden % 4 || topk < 1 || topk > 8 ||
        !q36_fits(out, cells * F4) || !q36_fits(normal, cells * F4) || !q36_fits(y, cells * topk * F4) ||
        !q36_fits(weights, (uint64_t)rows * topk * F4) || !q36_fits(shared, cells * F4) ||
        !q36_fits(residual, cells * F4) || !q36_fits(w, (uint64_t)hidden * F4) ||
        (out->offset | normal->offset | y->offset | shared->offset | residual->offset | w->offset) % 16 ||
        g_pipe[K_EXPERT_SUM_NORM].maxTotalThreadsPerThreadgroup < 256) return 0;
    @autoreleasepool {
        struct { uint32_t H, K, rows; float eps; } a = {(uint32_t)hidden, (uint32_t)topk, (uint32_t)rows, eps};
        id<MTLComputeCommandEncoder> e = q36_encoder(K_EXPERT_SUM_NORM);
        q36_bind(e, y, 0); q36_bind(e, weights, 1); q36_bind(e, shared, 2); q36_bind(e, residual, 3);
        q36_bind(e, out, 4); q36_bind(e, w, 5); q36_bind(e, normal, 6);
        [e setBytes:&a length:sizeof(a) atIndex:7];
        q36_rows(e, (uint64_t)rows);
    }
    return 1;
}

/* ---- GGUF matrices --------------------------------------------------------- */

uint64_t q36_gq_row_bytes(int type, int n) {
    int block, bytes;
    switch (type) {             /* ggml_quants.h's GQ_TYPES */
    case 8:  block = 32;  bytes = 34;  break;    /* Q8_0 */
    case 12: block = 256; bytes = 144; break;    /* Q4_K */
    case 13: block = 256; bytes = 176; break;    /* Q5_K */
    case 14: block = 256; bytes = 210; break;    /* Q6_K */
    case 20: block = 32;  bytes = 18;  break;    /* IQ4_NL */
    case 23: block = 256; bytes = 136; break;    /* IQ4_XS */
    case 10: block = 256; bytes = 84;  break;    /* Q2_K */
    case 11: block = 256; bytes = 110; break;    /* Q3_K */
    case 16: block = 256; bytes = 66;  break;    /* IQ2_XXS */
    case 17: block = 256; bytes = 74;  break;    /* IQ2_XS */
    case 18: block = 256; bytes = 98;  break;    /* IQ3_XXS */
    case 21: block = 256; bytes = 110; break;    /* IQ3_S */
    case 22: block = 256; bytes = 82;  break;    /* IQ2_S */
    default: return 0;
    }
    return n > 0 && n % block == 0 ? (uint64_t)(n / block) * bytes : 0;
}

/* Fast mode's matrix-vector kernels (q36_gqf_part): the lanes a row of the type and n inputs takes, a power of two from
 * the type's lanes a block (4 a Q8_0 block, 8 a Q4_K or Q5_K block, 16 a Q6_K block, 1 a step of the others) up to
 * the row's, at most 32. */
static uint32_t q36_gq_lanes(int type, int n) {
    uint32_t lpb = type == 8 ? 4 : type == 12 || type == 13 ? 8 : type == 14 ? 16 : 1, lpr = lpb;
    uint32_t units = lpb * (uint32_t)n / (type == 8 || lpb == 1 ? 32 : 256);
    while (lpr < 32 && lpr < units) lpr *= 2;
    return lpr;
}

/* The checks of a product of `rows` rows of x by a GGUF matrix of out rows; its row bytes, 0 when refused.
 * The blocks' f16 fields are read as halves: the weights must start at an even offset. */
static uint64_t q36_gq_fits(q36_tensor *y, q36_tensor *x, q36_tensor *w, int type, int rows, int in, int out) {
    uint64_t rb = q36_gq_row_bytes(type, in);
    if (rows < 1 || out < 1 || !rb || rb > UINT32_MAX || (uint64_t)rows * out > UINT32_MAX ||
        !q36_fits(w, rb * (uint64_t)out) || w->offset % 2 || !q36_fits(x, (uint64_t)rows * in * F4) ||
        !q36_fits(y, (uint64_t)rows * out * F4)) return 0;
    return rb;
}

int q36_gq_dequant(q36_tensor *y, q36_tensor *w, int type, int rows, int in) {
    uint64_t rb = q36_gq_row_bytes(type, in);
    if (rows < 1 || !rb || rb > UINT32_MAX || (uint64_t)rows * (in / 32) > UINT32_MAX ||
        !q36_fits(w, rb * (uint64_t)rows) || w->offset % 2 || !q36_fits(y, (uint64_t)rows * in * F4)) return 0;
    @autoreleasepool {
        q36_gq_args a = {(uint32_t)rows, (uint32_t)in, 0, (uint32_t)type, (uint32_t)rb, 1.f, 0};
        id<MTLComputeCommandEncoder> e = q36_encoder(K_GQ_DEQUANT);
        q36_bind(e, w, 0); [e setBuffer:g_gq_table offset:0 atIndex:1]; q36_bind(e, y, 2);
        [e setBytes:&a length:sizeof(a) atIndex:3];
        q36_threads(e, (uint64_t)rows * (in / 32));
    }
    return 1;
}

int q36_dot_gq(q36_tensor *y, q36_tensor *x, q36_tensor *w, int type, float scale, int rows, int in, int out) {
    uint64_t rb = q36_gq_fits(y, x, w, type, rows, in, out);
    if (!rb) return 0;
    @autoreleasepool {
        q36_gq_args a = {(uint32_t)rows, (uint32_t)in, (uint32_t)out, (uint32_t)type, (uint32_t)rb, scale,
                         q36_gq_lanes(type, in)};
        /* fast mode: decode and verifies on q36_gq_lanes lanes a row (the one-row 32-lane kernel where it fits),
         * prompt batches on the matrix units */
        static int one = -1;   /* one output a SIMD group in decode; QWEN36_DENSE_ROWS=4 takes four, to compare */
        if (one < 0) {
            const char *v = getenv("QWEN36_DENSE_ROWS");
            one = !(v && !strcmp(v, "4"));
        }
        int kq = rows == 1 && q36_kq_on() && q36_kq_type(type) && in % 256 == 0 &&
                 g_pipe[K_DOT_KQ].maxTotalThreadsPerThreadgroup >= 64;
        int split = kq && out <= Q36_SPLIT_OUT && q36_kq_split() &&
                    g_pipe[K_DOT_KQS].maxTotalThreadsPerThreadgroup >= (NSUInteger)(32 * q36_kq_split()) ? q36_kq_split() : 0;
        int k = g_exact ? K_DOT_GQ_EXACT : split ? K_DOT_KQS
                : kq ? (q36_kr() == 8 && g_pipe[K_DOT_KQ8].maxTotalThreadsPerThreadgroup >= 64 ? K_DOT_KQ8 : K_DOT_KQ)
                : rows == 1 && a.lpr == 32 ? (one ? K_DOT_GQ_ROW32 : K_DOT_GQ_ROW32_R4)
                : rows <= 8 ? K_DOT_GQ_VEC
                : g_pipe[K_DOT_GQ_MM].maxTotalThreadsPerThreadgroup >= 128 ? K_DOT_GQ_MM : K_DOT_GQ_EXACT;
        id<MTLComputeCommandEncoder> e = q36_encoder(k);
        if (!e) return 0;
        q36_bind(e, w, 0); [e setBuffer:g_gq_table offset:0 atIndex:1]; q36_bind(e, x, 2); q36_bind(e, y, 3);
        [e setBytes:&a length:sizeof(a) atIndex:4];
        if (k == K_DOT_GQ_MM) {
            [e setThreadgroupMemoryLength:32 * 32 * F4 atIndex:0];      /* the x tile */
            [e dispatchThreadgroups:MTLSizeMake((NSUInteger)(rows + 31) / 32, (NSUInteger)(out + 127) / 128, 1)
              threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else if (k == K_DOT_KQS) {
            [e dispatchThreadgroups:MTLSizeMake((NSUInteger)((out + 3) / 4), 1, 1)
              threadsPerThreadgroup:MTLSizeMake((NSUInteger)(32 * split), 1, 1)];
        } else if (k == K_DOT_KQ || k == K_DOT_KQ8) {
            q36_groups_kq(e, (uint64_t)out, 1, k == K_DOT_KQ8 ? 8 : 4);
        } else if (k == K_DOT_GQ_ROW32_R4) {
            q36_groups(e, ((uint64_t)out + 3) / 4, 1);
        } else if (k == K_DOT_GQ_VEC || k == K_DOT_GQ_ROW32) {
            q36_groups_sg(e, k, ((uint64_t)out + 32 / a.lpr - 1) / (32 / a.lpr), 1);
        } else {
            q36_threads(e, (uint64_t)rows * out);
        }
    }
    return 1;
}

int q36_dot_f32(q36_tensor *y, q36_tensor *x, q36_tensor *w, int rows, int in, int out) {
    if (rows < 1 || in < 1 || out < 1 || (uint64_t)rows * out > UINT32_MAX || !q36_fits(w, (uint64_t)out * in * F4) ||
        w->offset % 4 || !q36_fits(x, (uint64_t)rows * in * F4) || !q36_fits(y, (uint64_t)rows * out * F4)) return 0;
    @autoreleasepool {
        q36_gq_args a = {(uint32_t)rows, (uint32_t)in, (uint32_t)out, 0, 0, 1.f, 0};
        static int four = -1;   /* q36_dot_f32_r4 for one row; QWEN36_ROUTER4=0 turns it off */
        if (four < 0) {
            const char *v = getenv("QWEN36_ROUTER4");
            four = !(v && !strcmp(v, "0"));
        }
        int r4 = four && !g_exact && rows == 1 && in % 4 == 0 && (w->offset | x->offset) % 16 == 0 &&
                 g_pipe[K_DOT_F32_R4].maxTotalThreadsPerThreadgroup >= 64;
        id<MTLComputeCommandEncoder> e = q36_encoder(r4 ? K_DOT_F32_R4 : K_DOT_F32);
        q36_bind(e, w, 0); q36_bind(e, x, 1); q36_bind(e, y, 2);
        [e setBytes:&a length:sizeof(a) atIndex:3];
        if (r4) q36_groups_kq(e, (uint64_t)out, 1, 4);
        else q36_groups(e, (uint64_t)rows * out, 1);
    }
    return 1;
}

/* q36_dot_gq3 when a matrix has no 4-row kernel: one dispatch of q36_dot_gq3_mix, matrix m with kq[m] on the 4-row
 * kernel's sums, any other on q36_dot_gq_row32's, which q36_dot_gq takes for one row when the type has 32 lanes a row
 * (q36_gq_lanes). Before it a file that kept q, k and v in Q8_0 or Q5_K (Qwen3-30B-A3B IQ4_XS) ran them as three
 * dispatches with QWEN36_QKV=1 too, since 0.1.25 limited the 4-row kernels to Q4_K, Q6_K and IQ4_XS: 769 dispatches a
 * token with it and without (M5 Pro, 30 December 2026). 0 with nothing encoded when a matrix takes neither kernel. */
static int q36_dot_gq3_mixed(q36_tensor *const y[3], q36_tensor *x, q36_tensor *const w[3], const int type[3],
                             const float scale[3], int in, const int out[3], int n, const int kq[3]) {
    if (g_pipe[K_DOT_GQ3_MIX].maxTotalThreadsPerThreadgroup < 64) return 0;
    struct { uint32_t in, type[3], rb[3], out[3], groups[3], kq[3]; float scale[3]; } a =
        {(uint32_t)in, {0}, {0}, {0}, {0}, {0}, {1, 1, 1}};
    uint64_t groups = 0;
    for (int m = 0; m < n; m++) {
        uint64_t rb = q36_gq_fits(y[m], x, w[m], type[m], 1, in, out[m]);
        if (!rb || (!kq[m] && q36_gq_lanes(type[m], in) != 32)) return 0;
        a.type[m] = (uint32_t)type[m];
        a.rb[m] = (uint32_t)rb;
        a.out[m] = (uint32_t)out[m];
        a.kq[m] = kq[m] ? 1u : 0u;
        a.groups[m] = (uint32_t)(kq[m] ? (out[m] + 3) / 4 : out[m]);
        a.scale[m] = scale[m];
        groups += a.groups[m];
    }
    @autoreleasepool {
        id<MTLComputeCommandEncoder> e = q36_encoder(K_DOT_GQ3_MIX);
        if (!e) return 0;
        for (int m = 0; m < 3; m++) q36_bind(e, w[m < n ? m : 0], (NSUInteger)m);
        [e setBuffer:g_gq_table offset:0 atIndex:3];
        q36_bind(e, x, 4);
        for (int m = 0; m < 3; m++) q36_bind(e, y[m < n ? m : 0], (NSUInteger)(5 + m));
        [e setBytes:&a length:sizeof(a) atIndex:8];
        [e dispatchThreadgroups:MTLSizeMake((NSUInteger)((groups + 1) / 2), 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    }
    return 1;
}

int q36_dot_gq3(q36_tensor *const y[3], q36_tensor *x, q36_tensor *const w[3], const int type[3], const float scale[3],
                int in, const int out[3], int n) {
    if (g_exact || n < 2 || n > 3 || !q36_fits(x, (uint64_t)in * F4)) return 0;
    /* each matrix as q36_dot_gq takes it for one row: the 4-row kernels for their types and whole 256-input blocks */
    int kq[3] = {0, 0, 0}, every = 1;
    for (int m = 0; m < n; m++) {
        kq[m] = q36_kq_on() && q36_kq_type(type[m]) && in >= 256 && in % 256 == 0 &&
                g_pipe[K_DOT_KQ].maxTotalThreadsPerThreadgroup >= 64;
        every = every && kq[m];
    }
    if (!every || g_pipe[K_DOT_KQ3].maxTotalThreadsPerThreadgroup < 64)
        return q36_dot_gq3_mixed(y, x, w, type, scale, in, out, n, kq);
    struct { uint32_t in, type[3], rb[3], out[3], groups[3]; float scale[3]; } a = {(uint32_t)in, {0}, {0}, {0}, {0}, {1, 1, 1}};
    uint64_t groups = 0;
    for (int m = 0; m < n; m++) {
        uint64_t rb = q36_gq_row_bytes(type[m], in);
        if (!q36_kq_type(type[m]) || !rb || rb > UINT32_MAX || out[m] < 1 || !q36_fits(w[m], rb * (uint64_t)out[m]) ||
            !q36_fits(y[m], (uint64_t)out[m] * F4)) return 0;
        a.type[m] = (uint32_t)type[m];
        a.rb[m] = (uint32_t)rb;
        a.out[m] = (uint32_t)out[m];
        a.groups[m] = (uint32_t)((out[m] + 3) / 4);
        a.scale[m] = scale[m];
        groups += a.groups[m];
    }
    @autoreleasepool {
        int split = q36_kq_split() && g_pipe[K_DOT_KQ3S].maxTotalThreadsPerThreadgroup >= (NSUInteger)(32 * q36_kq_split())
                    ? q36_kq_split() : 0;
        id<MTLComputeCommandEncoder> e = q36_encoder(split ? K_DOT_KQ3S : K_DOT_KQ3);
        for (int m = 0; m < 3; m++) q36_bind(e, w[m < n ? m : 0], (NSUInteger)m);
        [e setBuffer:g_gq_table offset:0 atIndex:3];
        q36_bind(e, x, 4);
        for (int m = 0; m < 3; m++) q36_bind(e, y[m < n ? m : 0], (NSUInteger)(5 + m));
        [e setBytes:&a length:sizeof(a) atIndex:8];
        if (split)
            [e dispatchThreadgroups:MTLSizeMake((NSUInteger)groups, 1, 1)
              threadsPerThreadgroup:MTLSizeMake((NSUInteger)(32 * split), 1, 1)];
        else
            [e dispatchThreadgroups:MTLSizeMake((NSUInteger)((groups + 1) / 2), 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    }
    return 1;
}

static int q36_experts_gq(int kernel, q36_tensor *out, uint64_t out_bytes, q36_tensor *in, uint64_t in_bytes,
                          q36_tensor *pairs, int first, int n, q36_tensor *const slots[8], int rows, int hidden,
                          int inter, int topk, const q36_gq_experts *t, int width) {
    uint64_t rbg = t ? q36_gq_row_bytes(t->gate, hidden) : 0, rbu = t ? q36_gq_row_bytes(t->up, hidden) : 0;
    uint64_t rbd = t ? q36_gq_row_bytes(t->down, inter) : 0;
    if (rows < 1 || topk < 1 || topk > 8 || !rbg || !rbu || !rbd || rbg > UINT32_MAX || rbu > UINT32_MAX ||
        rbd > UINT32_MAX || !q36_fits(out, out_bytes) || !q36_fits(in, in_bytes) ||
        !q36_pairs_ok(pairs, first, n, slots, rows, topk, (rbg + rbu) * inter + rbd * hidden)) return 0;
    for (int k = 0; k < 8; k++)
        if (slots[k] && slots[k]->offset % 2) return 0;   /* the blocks' f16 fields are read as halves */
    @autoreleasepool {
        /* fast mode: the lanes a row of q36_gqf_part (gate and up share a row's lanes) */
        int gate_up = kernel == K_EXPERT_GATE_UP_GQ;
        uint32_t lpr = gate_up ? q36_gq_lanes(t->gate, hidden) : q36_gq_lanes(t->down, inter);
        if (gate_up && q36_gq_lanes(t->up, hidden) > lpr) lpr = q36_gq_lanes(t->up, hidden);
        q36_expert_gq_args a = {(uint32_t)hidden, (uint32_t)inter, (uint32_t)topk, (uint32_t)rows, (uint32_t)first,
                                (uint32_t)n, (uint32_t)t->gate, (uint32_t)t->up, (uint32_t)t->down, (uint32_t)rbg,
                                (uint32_t)rbu, (uint32_t)rbd, rbg * inter, (rbg + rbu) * inter, {0}, {0}, {0}, lpr};
        memcpy(a.sg, t->sg, sizeof a.sg);
        memcpy(a.su, t->su, sizeof a.su);
        memcpy(a.sd, t->sd, sizeof a.sd);
        struct { uint32_t off[8], cnt[8]; } rg;
        uint32_t tile = !g_exact && rows > 8 ? q36_expert_ranges(pairs, first, n, rg.off, rg.cnt) : 0;
        int mm = gate_up ? K_EXPERT_GATE_UP_GQ_MM : K_EXPERT_DOWN_GQ_MM;
        int mm4 = gate_up ? K_EXPERT_GATE_UP_GQ_MM4 : K_EXPERT_DOWN_GQ_MM4;
        if (tile > 0 && g_pipe[mm].maxTotalThreadsPerThreadgroup >= 128 &&
            g_pipe[mm4].maxTotalThreadsPerThreadgroup >= 128) {
            /* fast prompt batches on the matrix units, as q36_experts': up to 64 choices of a slot and 64 columns
             * a threadgroup (gate_up: 32 outputs, gate and up both), the last tile of each slot with 1 to 4 row
             * blocks of 8 in q36_expert_*_gq_mm4 */
            NSUInteger cols = gate_up ? ((NSUInteger)inter + 31) / 32 : ((NSUInteger)hidden + 63) / 64;
            id<MTLComputeCommandEncoder> e = q36_encoder(mm4);
            q36_bind(e, in, 0); q36_bind(e, pairs, 1); q36_bind(e, out, 2);
            [e setBytes:&a length:sizeof(a) atIndex:3];
            for (int k = 0; k < 8; k++) q36_bind(e, slots[k] ? slots[k] : pairs, (NSUInteger)(4 + k));
            [e setBuffer:g_gq_table offset:0 atIndex:12];
            [e setBytes:&rg length:sizeof(rg) atIndex:13];
            [e dispatchThreadgroups:MTLSizeMake(1, cols, 8) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            if (tile <= 32) return 1;           /* no slot has a tile of 5 row blocks or more */
            e = q36_encoder(mm);
            [e setThreadgroupMemoryLength:64 * 32 * F4 atIndex:0];
            [e dispatchThreadgroups:MTLSizeMake((tile + 63) / 64, cols, 8)
              threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            return 1;
        }
        if (!g_exact)
            kernel = gate_up ? (lpr == 32 ? K_EXPERT_GATE_UP_GQ_VEC32 : K_EXPERT_GATE_UP_GQ_VEC)
                     : lpr == 32 ? K_EXPERT_DOWN_GQ_VEC32 : lpr == 16 ? K_EXPERT_DOWN_GQ_VEC16 : K_EXPERT_DOWN_GQ_VEC;
        id<MTLComputeCommandEncoder> e = q36_encoder(kernel);
        q36_bind(e, in, 0); q36_bind(e, pairs, 1); q36_bind(e, out, 2);
        [e setBytes:&a length:sizeof(a) atIndex:3];
        for (int k = 0; k < 8; k++) q36_bind(e, slots[k] ? slots[k] : pairs, (NSUInteger)(4 + k));
        [e setBuffer:g_gq_table offset:0 atIndex:12];
        if (!g_exact) {
            q36_groups(e, ((uint64_t)width + 32 / lpr - 1) / (32 / lpr), (uint64_t)n);
        } else {
            NSUInteger most = g_pipe[kernel].maxTotalThreadsPerThreadgroup;
            [e dispatchThreads:MTLSizeMake((NSUInteger)width, (NSUInteger)n, 1)
                threadsPerThreadgroup:MTLSizeMake(most < 64 ? most : 64, 1, 1)];
        }
    }
    return 1;
}

/* q36_expert_*_gq_ids: the choices [first, first + n) of ids, each expert read at e * stride of the layer's buffer. */
static int q36_experts_gq_ids(int gate_up, q36_tensor *out, uint64_t out_bytes, q36_tensor *in, uint64_t in_bytes,
                              q36_tensor *ids, int first, int n, q36_tensor *experts, uint64_t stride, int count,
                              int rows, int hidden, int inter, int topk, const q36_gq_experts *t) {
    uint64_t rbg = t ? q36_gq_row_bytes(t->gate, hidden) : 0, rbu = t ? q36_gq_row_bytes(t->up, hidden) : 0;
    uint64_t rbd = t ? q36_gq_row_bytes(t->down, inter) : 0, choices = (uint64_t)rows * topk;
    if (g_exact || rows < 1 || topk < 1 || topk > 8 || count < 1 || first < 0 || n < 1 ||
        (uint64_t)first + n > choices || !rbg || !rbu || !rbd || rbg > UINT32_MAX || rbu > UINT32_MAX ||
        rbd > UINT32_MAX || (rbg + rbu) * inter + rbd * hidden > stride || stride % 2 || !experts ||
        experts->offset % 2 || stride > experts->bytes / (uint64_t)count || !q36_fits(out, out_bytes) ||
        !q36_fits(in, in_bytes) || !q36_fits(ids, choices * 4)) return 0;
    @autoreleasepool {
        uint32_t lpr = gate_up ? q36_gq_lanes(t->gate, hidden) : q36_gq_lanes(t->down, inter);
        if (gate_up && q36_gq_lanes(t->up, hidden) > lpr) lpr = q36_gq_lanes(t->up, hidden);
        q36_expert_gq_args a = {(uint32_t)hidden, (uint32_t)inter, (uint32_t)topk, (uint32_t)rows, (uint32_t)first,
                                (uint32_t)n, (uint32_t)t->gate, (uint32_t)t->up, (uint32_t)t->down, (uint32_t)rbg,
                                (uint32_t)rbu, (uint32_t)rbd, rbg * inter, (rbg + rbu) * inter, {0}, {0}, {0}, lpr};
        memcpy(a.sg, t->sg, sizeof a.sg);   /* slot 0's factors: every expert's (the caller has no others) */
        memcpy(a.su, t->su, sizeof a.su);
        memcpy(a.sd, t->sd, sizeof a.sd);
        struct { uint64_t stride; uint32_t E, pad; } r = {stride, (uint32_t)count, 0};
        /* one row a lane group; QWEN36_IDS_ROWS=4 takes NR rows (4 for gate_up, 8 for down), slower on an M5 Pro
         * as first written (35 tok/s instead of 50, a friend's run of 0.1.9) */
        static int one = -1;
        if (one < 0) {
            const char *v = getenv("QWEN36_IDS_ROWS");
            one = !(v && !strcmp(v, "4"));
        }
        static int tables = -1;   /* QWEN36_IDS_TABLES=1: the decoders' tables in threadgroup memory */
        if (tables < 0) {
            const char *v = getenv("QWEN36_IDS_TABLES");
            tables = v && !strcmp(v, "1");
        }
        uint32_t nr = one ? 1 : gate_up ? 4 : 8;
        int tt = gate_up ? K_EXPERT_GATE_UP_GQ_IDST : K_EXPERT_DOWN_GQ_IDST;
        int use_tt = one && tables && g_pipe[tt].maxTotalThreadsPerThreadgroup >= 256;
        int kq = q36_kq_on() && q36_kq_type(t->gate) && q36_kq_type(t->up) && q36_kq_type(t->down) &&
                 hidden % 256 == 0 && inter % 256 == 0 &&
                 g_pipe[gate_up ? K_EXPERT_GATE_UP_KQ : K_EXPERT_DOWN_KQ].maxTotalThreadsPerThreadgroup >= 64;
        int kq8 = kq && q36_kr() == 8 &&
                  g_pipe[gate_up ? K_EXPERT_GATE_UP_KQ8 : K_EXPERT_DOWN_KQ8].maxTotalThreadsPerThreadgroup >= 64;
        static int pair = -1;   /* QWEN36_GU_PAIR=1: gate and up read together, 2 outputs a SIMD group */
        if (pair < 0) {
            const char *v = getenv("QWEN36_GU_PAIR");
            pair = v && !strcmp(v, "1");
        }
        int kqp = kq && !kq8 && gate_up && pair && t->gate == t->up &&
                  g_pipe[K_EXPERT_GATE_UP_KQP].maxTotalThreadsPerThreadgroup >= 64;
        int kernel = kqp ? K_EXPERT_GATE_UP_KQP : kq ? (gate_up ? (kq8 ? K_EXPERT_GATE_UP_KQ8 : K_EXPERT_GATE_UP_KQ)
                                   : (kq8 ? K_EXPERT_DOWN_KQ8 : K_EXPERT_DOWN_KQ)) : use_tt ? tt : !one ? (gate_up ? K_EXPERT_GATE_UP_GQ_IDS_R4 : K_EXPERT_DOWN_GQ_IDS_R8)
                     : gate_up ? (lpr == 32 ? K_EXPERT_GATE_UP_GQ_IDS32 : K_EXPERT_GATE_UP_GQ_IDS)
                     : lpr == 32 ? K_EXPERT_DOWN_GQ_IDS32 : lpr == 16 ? K_EXPERT_DOWN_GQ_IDS16 : K_EXPERT_DOWN_GQ_IDS;
        id<MTLComputeCommandEncoder> e = q36_encoder(kernel);
        q36_bind(e, in, 0); q36_bind(e, ids, 1); q36_bind(e, out, 2);
        [e setBytes:&a length:sizeof(a) atIndex:3];
        q36_bind(e, experts, 4);
        [e setBytes:&r length:sizeof(r) atIndex:5];
        [e setBuffer:g_gq_table offset:0 atIndex:12];
        uint64_t width = gate_up ? (uint64_t)inter : (uint64_t)hidden, per = (32 / lpr) * nr;   /* outputs a group */
        if (kq) {
            q36_groups_kq(e, width, (uint64_t)n, kqp ? 2 : kq8 ? 8 : 4);
        } else if (use_tt) {
            uint64_t groups = (width + per - 1) / per;   /* eight SIMD groups a threadgroup, one of these each */
            [e dispatchThreadgroups:MTLSizeMake((NSUInteger)((groups + 7) / 8), (NSUInteger)n, 1)
              threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else if (one)
            q36_groups_sg(e, kernel, (width + per - 1) / per, (uint64_t)n);
        else
            q36_groups(e, (width + per - 1) / per, (uint64_t)n);
    }
    return 1;
}

int q36_expert_gate_up_gq_ids(q36_tensor *h, q36_tensor *x, q36_tensor *ids, int first, int n, q36_tensor *experts,
                              uint64_t stride, int count, int rows, int hidden, int inter, int topk,
                              const q36_gq_experts *t) {
    uint64_t choices = (uint64_t)rows * topk;
    return q36_experts_gq_ids(1, h, choices * inter * F4, x, (uint64_t)rows * hidden * F4, ids, first, n, experts,
                              stride, count, rows, hidden, inter, topk, t);
}

int q36_expert_down_gq_ids(q36_tensor *y, q36_tensor *h, q36_tensor *ids, int first, int n, q36_tensor *experts,
                           uint64_t stride, int count, int rows, int hidden, int inter, int topk,
                           const q36_gq_experts *t) {
    uint64_t choices = (uint64_t)rows * topk;
    return q36_experts_gq_ids(0, y, choices * hidden * F4, h, choices * inter * F4, ids, first, n, experts, stride,
                              count, rows, hidden, inter, topk, t);
}

int q36_expert_gate_up_gq(q36_tensor *h, q36_tensor *x, q36_tensor *pairs, int first, int n,
                          q36_tensor *const slots[8], int rows, int hidden, int inter, int topk,
                          const q36_gq_experts *t) {
    uint64_t choices = (uint64_t)rows * topk;
    return q36_experts_gq(K_EXPERT_GATE_UP_GQ, h, choices * inter * F4, x, (uint64_t)rows * hidden * F4, pairs, first,
                          n, slots, rows, hidden, inter, topk, t, inter);
}

int q36_expert_down_gq(q36_tensor *y, q36_tensor *h, q36_tensor *pairs, int first, int n,
                       q36_tensor *const slots[8], int rows, int hidden, int inter, int topk,
                       const q36_gq_experts *t) {
    uint64_t choices = (uint64_t)rows * topk;
    return q36_experts_gq(K_EXPERT_DOWN_GQ, y, choices * hidden * F4, h, choices * inter * F4, pairs, first, n,
                          slots, rows, hidden, inter, topk, t, hidden);
}
