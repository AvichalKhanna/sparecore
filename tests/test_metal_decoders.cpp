// The GGUF decoders of src/metal/qwen36.metal, compiled as C++ and held to the CPU's (ggml_quants.h) bit for bit, on
// any computer: `make test-metal-decoders`. It checks the arithmetic, not a GPU; tests/test_qwen36_kernels.c does that
// on a Mac. tests/metal_decoders.py cuts metal_decoders.inc out of the shader source.
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
extern "C" {
int ref_row(int type, const uint8_t *src, float *dst, int n);
long ref_row_bytes(int type, int n);
void ref_table(uint32_t *t);
int ref_table_words(void);
}
#define device
#define thread
#define constant static const
typedef unsigned int uint;
typedef unsigned char uchar;
typedef unsigned short ushort;
typedef unsigned long long metal_ulong;
#define ulong metal_ulong   // sys/types.h may have its own
typedef _Float16 half;
template <class T, int N> struct vec {
    union { T v[N]; struct { T x, y, z, w; }; };
    vec() : v{} {}
    explicit vec(T a) { for (T &e : v) e = a; }
    template <class U> explicit vec(const vec<U, N> &o) { for (int i = 0; i < N; i++) v[i] = T(o.v[i]); }
    vec(T a, T b, T c, T d) : v{a, b, c, d} {}
    T &operator[](int i) { return v[i]; }
    const T &operator[](int i) const { return v[i]; }
};
#define OPS(op) \
    template <class T, int N> vec<T, N> operator op(vec<T, N> a, const vec<T, N> &b) { for (int i = 0; i < N; i++) a.v[i] = a.v[i] op b.v[i]; return a; } \
    template <class T, int N, class S> vec<T, N> operator op(vec<T, N> a, S b) { for (int i = 0; i < N; i++) a.v[i] = a.v[i] op T(b); return a; } \
    template <class T, int N> vec<T, N> operator op(float a, vec<T, N> b) { for (int i = 0; i < N; i++) b.v[i] = T(a) op b.v[i]; return b; }
OPS(+) OPS(-) OPS(*)
#undef OPS
#define OPS(op) \
    template <int N> vec<uint, N> operator op(vec<uint, N> a, const vec<uint, N> &b) { for (int i = 0; i < N; i++) a.v[i] = a.v[i] op b.v[i]; return a; } \
    template <int N> vec<uint, N> operator op(vec<uint, N> a, uint b) { for (int i = 0; i < N; i++) a.v[i] = a.v[i] op b; return a; }
OPS(&) OPS(|) OPS(<<) OPS(>>)
#undef OPS
template <int N> vec<uint, N> &operator|=(vec<uint, N> &a, const vec<uint, N> &b) { return a = a | b; }
typedef vec<float, 4> float4;
typedef vec<uint, 4> uint4;
typedef vec<int, 4> int4;
typedef vec<uchar, 4> uchar4;
typedef vec<signed char, 4> char4;
typedef uchar4 packed_uchar4;
typedef char4 packed_char4;
#include METAL_DECODERS

int main() {
    static const struct { int id; const char *name; } types[] = {
        {8, "Q8_0"}, {10, "Q2_K"}, {11, "Q3_K"}, {12, "Q4_K"}, {13, "Q5_K"}, {14, "Q6_K"}, {16, "IQ2_XXS"},
        {17, "IQ2_XS"}, {18, "IQ3_XXS"}, {20, "IQ4_NL"}, {21, "IQ3_S"}, {22, "IQ2_S"}, {23, "IQ4_XS"}};
    const int n = 256 * 4000;
    uint32_t *table = (uint32_t *)malloc(sizeof(uint32_t) * ref_table_words());
    float *ref = (float *)malloc(sizeof(float) * n);
    ref_table(table);
    const int *tab = (const int *)table;
    int bad_types = 0;
    srand(7);
    for (auto &t : types) {
        long bytes = ref_row_bytes(t.id, n);
        uint8_t *row = (uint8_t *)malloc(bytes);
        for (long i = 0; i < bytes; i++) row[i] = (uint8_t)(rand() >> 5);
        ref_row(t.id, row, ref, n);
        long bad = 0, nans = 0;
        for (int q = 0; q < n / 32; q++) {
            float4 w[8];
            q36_gq_step(t.id, row, q, tab, w);
            for (int m = 0; m < 8; m++) {
                float4 f = q36_gq_four(t.id, row, q, m, tab);
                for (int k = 0; k < 4; k++) {
                    float r = ref[32 * q + 4 * m + k], a = w[m][k], b = f[k];
                    if (r != r) { nans++; bad += a == a || b == b; continue; }     // a random half may be a NaN
                    bad += memcmp(&r, &a, 4) != 0 || memcmp(&r, &b, 4) != 0;
                }
            }
        }
        printf("%-8s %s  %ld of %d weights differ (%ld NaN)\n", t.name, bad ? "FAIL" : "ok  ", bad, n, nans);
        bad_types += bad != 0;
        free(row);
    }
    printf(bad_types ? "FAIL: %d types\n" : "PASS\n", bad_types);
    return bad_types != 0;
}
