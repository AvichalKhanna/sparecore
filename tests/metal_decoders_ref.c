/* The CPU's side of tests/test_metal_decoders.cpp: ggml_quants.h is C only. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "../src/ggml_quants.h"
#include "../src/shaders/blockdec_table.h"
int ref_row(int type, const uint8_t *src, float *dst, int n) { return gq_dequant_row(type, src, dst, n); }
long ref_row_bytes(int type, int n) { return (long)gq_row_bytes(type, n); }
int ref_table_words(void) { return BDT_WORDS; }
void ref_table(uint32_t *t) {   /* q36_gq_table_fill (qwen36_metal.m) */
    memset(t, 0, (size_t)BDT_WORDS * 4);
    for (int i = 0; i < 128; i++) t[BDT_KSIGNS + i] = GGML_KSIGNS_IQ2XS[i];
    for (int i = 0; i < 16; i++) t[BDT_IQ4NL + i] = (uint32_t)(int32_t)GGML_KVALUES_IQ4NL[i];
    memcpy(t + BDT_IQ2XXS, GGML_IQ2XXS_GRID, sizeof GGML_IQ2XXS_GRID);
    memcpy(t + BDT_IQ2XS, GGML_IQ2XS_GRID, sizeof GGML_IQ2XS_GRID);
    memcpy(t + BDT_IQ2S, GGML_IQ2S_GRID, sizeof GGML_IQ2S_GRID);
    memcpy(t + BDT_IQ3XXS, GGML_IQ3XXS_GRID, sizeof GGML_IQ3XXS_GRID);
    memcpy(t + BDT_IQ3S, GGML_IQ3S_GRID, sizeof GGML_IQ3S_GRID);
}
