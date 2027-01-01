// test_kv4.cu: unit test + timing of sc_kv4.cuh (the 4-bit per-channel-K / rotated-V KV cache) on Qwen3-4B's shape.
//   1. write path: a prompt chunk of S rows then single decode rows (kv4_put_k + kv4_ring_k, the engine's order),
//      positions 0..n-1 of random keys (with a few large channels, as real keys) and values;
//   2. checks: (a) kv4_attn_k + kv4_merge_k against a double-precision attention over the SAME stored data (read back
//      and decoded on the CPU) -> tests the attention kernel alone; (b) kv4_deq_k against the CPU decode of the same
//      data; (c) the whole thing against exact attention over the float inputs (the format's own error, for scale);
//   3. timing at 4K / 8K / 16K positions against the int8 paged kernel (mkq_attn8g_k) and a float16 reference kernel.
// Build: c.bat (nvcc -O3 -arch=sm_75). Run only with the GPU free.
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <algorithm>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include "../../src/sc_kv4.cuh"

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { printf("CUDA %s at %d: %s\n", #x, __LINE__, cudaGetErrorString(e_)); exit(1); } } while (0)

static int popc32(unsigned x) { int c = 0; while (x) { c += x & 1; x >>= 1; } return c; }
static float h2f(__half h) { return __half2float(h); }
static float rn(void) { double u = (rand() + 1.0) / (RAND_MAX + 2.0), v = (rand() + 1.0) / (RAND_MAX + 2.0); return (float)(sqrt(-2 * log(u)) * cos(6.283185307 * v)); }
static float sgn(int d) { return (popc32((unsigned)d * 0x2545F491u + 0x9E3779B9u) & 1) ? -1.f : 1.f; }
static void fwht(double *x, int n) {
    for (int h = 1; h < n; h <<= 1) for (int i = 0; i < n; i += 2 * h) for (int j = i; j < i + h; j++) { double a = x[j], b = x[j + h]; x[j] = a + b; x[j + h] = a - b; }
    for (int i = 0; i < n; i++) x[i] /= sqrt((double)n);
}
static const float LUT[2][16] = {
    {-8, -7, -6, -5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5, 6, 7},
    {-2.7326f, -2.0690f, -1.6181f, -1.2562f, -0.9424f, -0.6568f, -0.3881f, -0.1284f, 0.1284f, 0.3881f, 0.6568f, 0.9424f, 1.2562f, 1.6181f, 2.0690f, 2.7326f}};

// a simple float16 decode attention (one warp a position per head group), the speed reference for float16 KV
template <int G, int HD>
__global__ void f16_attn_k(const float *q, const __half *kc, const __half *vc, float *part, int n, int cap, float scale) {
    constexpr int DPS = HD / 8;
    __shared__ float wm[4][G], wl[4][G], wa[4][G][HD];
    const int h = blockIdx.x, b = blockIdx.y, NB = gridDim.y, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, grp = lane >> 3, sub = lane & 7;
    float qr[G][DPS], m[G], l[G], acc[G][DPS];
    for (int g = 0; g < G; g++) { m[g] = -3e38f; l[g] = 0; for (int k = 0; k < DPS; k++) { acc[g][k] = 0; qr[g][k] = q[(h * G + g) * HD + sub * DPS + k] * scale; } }
    const int per = (n + NB - 1) / NB, w0 = b * per, w1 = min(n, w0 + per);
    for (int w = w0 + warp * 4 + grp; w - grp < w1; w += 16) {
        const bool ok = w < w1; const int t = ok ? w : w0;
        const __half *kq = kc + ((size_t)h * cap + t) * HD + sub * DPS, *vq = vc + ((size_t)h * cap + t) * HD + sub * DPS;
        float kv[DPS], vv[DPS];
        for (int k = 0; k < DPS; k += 2) { __half2 a = *reinterpret_cast<const __half2 *>(kq + k), c = *reinterpret_cast<const __half2 *>(vq + k);
            kv[k] = __low2float(a); kv[k + 1] = __high2float(a); vv[k] = __low2float(c); vv[k + 1] = __high2float(c); }
        float s[G];
        for (int g = 0; g < G; g++) { float a = 0; for (int k = 0; k < DPS; k++) a += qr[g][k] * kv[k]; s[g] = a; }
        for (int off = 1; off < 8; off <<= 1) for (int g = 0; g < G; g++) s[g] += __shfl_xor_sync(0xffffffffu, s[g], off);
        if (ok) for (int g = 0; g < G; g++) { float mn = fmaxf(m[g], s[g]), c = __expf(m[g] - mn), e = __expf(s[g] - mn); l[g] = l[g] * c + e; for (int k = 0; k < DPS; k++) acc[g][k] = acc[g][k] * c + e * vv[k]; m[g] = mn; }
    }
    for (int off = 8; off < 32; off <<= 1) for (int g = 0; g < G; g++) {
        float m2 = __shfl_xor_sync(0xffffffffu, m[g], off), l2 = __shfl_xor_sync(0xffffffffu, l[g], off), mn = fmaxf(m[g], m2);
        float f1 = m[g] > -1e38f ? __expf(m[g] - mn) : 0, f2 = m2 > -1e38f ? __expf(m2 - mn) : 0;
        for (int k = 0; k < DPS; k++) { float a2 = __shfl_xor_sync(0xffffffffu, acc[g][k], off); acc[g][k] = acc[g][k] * f1 + a2 * f2; }
        l[g] = l[g] * f1 + l2 * f2; m[g] = mn; }
    if (lane == 0) for (int g = 0; g < G; g++) { wm[warp][g] = m[g]; wl[warp][g] = l[g]; }
    if (grp == 0) for (int g = 0; g < G; g++) for (int k = 0; k < DPS; k++) wa[warp][g][sub * DPS + k] = acc[g][k];
    __syncthreads();
    float *pb = part + ((size_t)h * NB + b) * G * (2 + HD);
    for (int i = tid; i < G * HD; i += blockDim.x) { int g = i / HD, d = i % HD; float M = -3e38f; for (int k = 0; k < 4; k++) M = fmaxf(M, wm[k][g]);
        float L = 0, A = 0; for (int k = 0; k < 4; k++) { float f = wm[k][g] > -1e38f ? __expf(wm[k][g] - M) : 0; L += wl[k][g] * f; A += wa[k][g][d] * f; }
        pb[(size_t)g * (2 + HD) + 2 + d] = A; if (d == 0) { pb[(size_t)g * (2 + HD)] = M; pb[(size_t)g * (2 + HD) + 1] = L; } }
}

int main(int argc, char **argv) {
    const int KVH = 8, G = 4, HD = 128, H = KVH * G, win = argc > 1 ? atoi(argv[1]) : 128, vlut = argc > 2 ? atoi(argv[2]) : 0;
    const int R = win + 32;
    const float scale = 1.f / sqrtf((float)HD);
    int fails = 0;
    /* ---------------- correctness at n = 1000 (prompt chunk 700, then 300 decode rows) ---------------- */
    for (int pass = 0; pass < 2; pass++) {
        const int n = pass ? 16384 : 1000, cap = (n + 31) / 32 * 32 + 32, S0 = pass ? n - 37 : 700;
        srand(11 + pass);
        std::vector<float> K((size_t)n * KVH * HD), V(K.size()), q((size_t)H * HD);
        for (int t = 0; t < n; t++) for (int h = 0; h < KVH; h++) for (int d = 0; d < HD; d++) {
            const float big = (d % 64 < 3) ? 12.f : 1.f;   // a few large channels, as RoPE'd keys have
            K[((size_t)t * KVH + h) * HD + d] = rn() * big + (d == 5 ? 3.f : 0.f);
            V[((size_t)t * KVH + h) * HD + d] = rn();
        }
        for (auto &x : q) x = rn();
        unsigned char *kc, *vc; __half *kp, *vs, *kr, *vr; float *src_k, *src_v, *dq, *dpart, *dout;
        CK(cudaMalloc(&kc, (size_t)KVH * cap * HD / 2)); CK(cudaMalloc(&vc, (size_t)KVH * cap * HD / 2));
        CK(cudaMalloc(&kp, (size_t)KVH * (cap / 32) * 2 * HD * 2)); CK(cudaMalloc(&vs, (size_t)KVH * cap * (HD / 32) * 2));
        CK(cudaMalloc(&kr, (size_t)KVH * R * HD * 2)); CK(cudaMalloc(&vr, (size_t)KVH * R * HD * 2));
        CK(cudaMalloc(&src_k, K.size() * 4)); CK(cudaMalloc(&src_v, V.size() * 4));
        CK(cudaMemcpy(src_k, K.data(), K.size() * 4, cudaMemcpyHostToDevice)); CK(cudaMemcpy(src_v, V.data(), V.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMalloc(&dq, q.size() * 4)); CK(cudaMemcpy(dq, q.data(), q.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMalloc(&dpart, (size_t)KVH * 64 * G * (2 + HD) * 4)); CK(cudaMalloc(&dout, (size_t)H * HD * 4));
        Kv4P p = {}; p.KVH = KVH; p.hd = HD; p.cap = cap; p.R = R; p.win = win; p.H = H; p.vlut = vlut;
        p.src_row = (long long)KVH * HD; p.src_head = HD; p.scale = scale; p.q_seg = HD;
        int held = 0, nq = 0;
        auto step = [&](int pb, int S) {   // mine_kvq.cuh cc_kv4's PUT, line for line: unring on a rewind, groups, ring
            p.pos_base = pb; p.src_off = (long long)pb * KVH * HD;   // source = the step's rows (here: K/V from row pb)
            const int f0 = std::max(0, (pb - win) / 32 * 32);
            if (nq > f0) { const int r1 = std::min(nq, pb); if (r1 > f0) { p.t0 = f0; kv4_unring_k<<<dim3(r1 - f0, KVH), 128>>>(kr, vr, kc, kp, vc, vs, p); } nq = f0; }
            const int nn = pb + S, nq2 = std::max(0, (nn - win) / 32 * 32);
            if (nq2 > nq) { p.g0 = nq / 32; kv4_put_k<float><<<dim3((nq2 - nq) / 32, KVH), 128>>>(kc, kp, vc, vs, kr, vr, src_k, src_v, p); }
            const int r0 = std::max(nq2, pb);
            if (nn > r0) { p.t0 = r0; kv4_ring_k<float><<<dim3(nn - r0, KVH), 128>>>(kr, vr, src_k, src_v, p); }
            CK(cudaGetLastError()); nq = nq2; held = nn;
        };
        step(0, S0);
        for (int t = S0; t < n; t++) step(t, 1);
        if (!pass) {   // a rewind 300 rows back (below the packed frontier), the same rows written again
            for (int t = n - 300; t < n; t++) step(t, 1);
        }
        CK(cudaDeviceSynchronize());
        p.n = held; p.nq = nq;
        int NB = std::max(1, std::min(64, (nq / 32) / 16));
        kv4_attn_k<G, HD><<<dim3(KVH, NB), 128>>>(dq, kc, kp, vc, vs, kr, vr, dpart, p);
        kv4_merge_k<<<H, 128>>>(dpart, dout, nullptr, p, NB);
        CK(cudaGetLastError()); CK(cudaDeviceSynchronize());
        std::vector<float> o((size_t)H * HD); CK(cudaMemcpy(o.data(), dout, o.size() * 4, cudaMemcpyDeviceToHost));
        // read back the stored data and decode it on the CPU (double)
        std::vector<unsigned char> hkc((size_t)KVH * cap * HD / 2), hvc(hkc.size());
        std::vector<__half> hkp((size_t)KVH * (cap / 32) * 2 * HD), hvs((size_t)KVH * cap * (HD / 32)), hkr((size_t)KVH * R * HD), hvr(hkr.size());
        CK(cudaMemcpy(hkc.data(), kc, hkc.size(), cudaMemcpyDeviceToHost)); CK(cudaMemcpy(hvc.data(), vc, hvc.size(), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(hkp.data(), kp, hkp.size() * 2, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(hvs.data(), vs, hvs.size() * 2, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(hkr.data(), kr, hkr.size() * 2, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(hvr.data(), vr, hvr.size() * 2, cudaMemcpyDeviceToHost));
        std::vector<double> Kd((size_t)KVH * n * HD), Vd(Kd.size());   // [h][t][d], original domain
        for (int h = 0; h < KVH; h++) for (int t = 0; t < n; t++) {
            double vrow[256];
            for (int d = 0; d < HD; d++) {
                double kk, vv;
                if (t < nq) {
                    const unsigned kb = hkc[((size_t)h * cap + t) * (HD / 2) + d / 2], vb = hvc[((size_t)h * cap + t) * (HD / 2) + d / 2];
                    const int ck = (d & 1) ? kb >> 4 : kb & 15, cv = (d & 1) ? vb >> 4 : vb & 15;
                    const __half *par = &hkp[((size_t)h * (cap / 32) + t / 32) * 2 * HD];
                    kk = (double)h2f(par[d]) + ck * (double)h2f(par[HD + d]);
                    vv = LUT[vlut][cv] * (double)h2f(hvs[((size_t)h * cap + t) * (HD / 32) + d / 32]);
                } else { kk = h2f(hkr[((size_t)h * R + t % R) * HD + d]); vv = h2f(hvr[((size_t)h * R + t % R) * HD + d]); }
                Kd[((size_t)h * n + t) * HD + d] = kk; vrow[d] = vv;
            }
            fwht(vrow, HD);
            for (int d = 0; d < HD; d++) Vd[((size_t)h * n + t) * HD + d] = vrow[d] * sgn(d);
        }
        double e1 = 0, n1 = 0, e2 = 0, n2 = 0, kerr = 0, kn = 0, verr = 0, vn = 0;
        for (int h = 0; h < KVH; h++) for (int g = 0; g < G; g++) {
            const float *qq = &q[(size_t)(h * G + g) * HD];
            std::vector<double> s1(n), s2(n); double M1 = -1e300, M2 = -1e300;
            for (int t = 0; t < n; t++) {
                double a = 0, b = 0;
                for (int d = 0; d < HD; d++) { a += qq[d] * Kd[((size_t)h * n + t) * HD + d]; b += qq[d] * (double)K[((size_t)t * KVH + h) * HD + d]; }
                s1[t] = a * scale; s2[t] = b * scale; M1 = std::max(M1, s1[t]); M2 = std::max(M2, s2[t]);
            }
            double L1 = 0, L2 = 0; for (int t = 0; t < n; t++) { s1[t] = exp(s1[t] - M1); L1 += s1[t]; s2[t] = exp(s2[t] - M2); L2 += s2[t]; }
            for (int d = 0; d < HD; d++) {
                double A1 = 0, A2 = 0;
                for (int t = 0; t < n; t++) { A1 += s1[t] * Vd[((size_t)h * n + t) * HD + d]; A2 += s2[t] * V[((size_t)t * KVH + h) * HD + d]; }
                A1 /= L1; A2 /= L2;
                const double ov = o[(size_t)(h * G + g) * HD + d];
                e1 += (ov - A1) * (ov - A1); n1 += A1 * A1; e2 += (A1 - A2) * (A1 - A2); n2 += A2 * A2;
            }
        }
        for (int h = 0; h < KVH; h++) for (int t = 0; t < n; t++) for (int d = 0; d < HD; d++) {
            double a = K[((size_t)t * KVH + h) * HD + d], b = Kd[((size_t)h * n + t) * HD + d]; kerr += (a - b) * (a - b); kn += a * a;
            a = V[((size_t)t * KVH + h) * HD + d]; b = Vd[((size_t)h * n + t) * HD + d]; verr += (a - b) * (a - b); vn += a * a;
        }
        // DEQ kernel vs the CPU decode
        __half *dk, *dv; CK(cudaMalloc(&dk, (size_t)KVH * cap * HD * 2)); CK(cudaMalloc(&dv, (size_t)KVH * cap * HD * 2));
        p.t0 = 0; p.dcap = cap;
        kv4_deq_k<<<dim3(n, KVH), 128>>>(dk, dv, kc, kp, vc, vs, kr, vr, p); CK(cudaGetLastError());
        std::vector<__half> hdk((size_t)KVH * cap * HD), hdv(hdk.size());
        CK(cudaMemcpy(hdk.data(), dk, hdk.size() * 2, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(hdv.data(), dv, hdv.size() * 2, cudaMemcpyDeviceToHost));
        double dmax = 0;
        for (int h = 0; h < KVH; h++) for (int t = 0; t < n; t++) for (int d = 0; d < HD; d++) {
            const double a = h2f(hdk[((size_t)h * cap + t) * HD + d]), b = Kd[((size_t)h * n + t) * HD + d];
            const double c = h2f(hdv[((size_t)h * cap + t) * HD + d]), e = Vd[((size_t)h * n + t) * HD + d];
            dmax = std::max(dmax, std::max(fabs(a - b) / (fabs(b) + 1.0), fabs(c - e) / (fabs(e) + 1.0)));
        }
        {   // the warp kernel against the block one: the same halves (up to the rounding of a different add order)
            __half *wk, *wv; CK(cudaMalloc(&wk, (size_t)KVH * cap * HD * 2)); CK(cudaMalloc(&wv, (size_t)KVH * cap * HD * 2));
            kv4_deqw_k<HD><<<dim3((n + 7) / 8, KVH), 256>>>(wk, wv, kc, kp, vc, vs, kr, vr, p, n); CK(cudaGetLastError());
            std::vector<__half> a1((size_t)KVH * cap * HD), a2(a1.size());
            CK(cudaMemcpy(a1.data(), wk, a1.size() * 2, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(a2.data(), wv, a2.size() * 2, cudaMemcpyDeviceToHost));
            double wmax = 0;
            for (int h = 0; h < KVH; h++) for (int t = 0; t < n; t++) for (int d = 0; d < HD; d++) {
                const size_t i = ((size_t)h * cap + t) * HD + d;
                wmax = std::max(wmax, std::max(fabs(h2f(a1[i]) - h2f(hdk[i])) / (fabs(h2f(hdk[i])) + 1.0), fabs(h2f(a2[i]) - h2f(hdv[i])) / (fabs(h2f(hdv[i])) + 1.0)));
            }
            printf("      deq warp kernel vs block kernel: max rel %.2e %s\n", wmax, wmax < 2e-3 ? "OK" : "FAIL"); fails += !(wmax < 2e-3);
            if (pass) {
                cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b); float t1 = 1e9, t2 = 1e9, ms;
                for (int r = 0; r < 20; r++) {
                    cudaEventRecord(a); kv4_deq_k<<<dim3(n, KVH), 128>>>(dk, dv, kc, kp, vc, vs, kr, vr, p); cudaEventRecord(b); cudaEventSynchronize(b); cudaEventElapsedTime(&ms, a, b); t1 = std::min(t1, ms);
                    cudaEventRecord(a); kv4_deqw_k<HD><<<dim3((n + 7) / 8, KVH), 256>>>(wk, wv, kc, kp, vc, vs, kr, vr, p, n); cudaEventRecord(b); cudaEventSynchronize(b); cudaEventElapsedTime(&ms, a, b); t2 = std::min(t2, ms);
                }
                printf("      deq of %d positions, one layer: block kernel %.0f us, warp kernel %.0f us\n", n, t1 * 1e3, t2 * 1e3);
            }
            cudaFree(wk); cudaFree(wv);
        }
        const double ra = sqrt(e1 / n1);
        printf("n=%d win=%d vlut=%d (nq %d, ring %d): attention kernel vs double over stored data: rel %.2e %s | deq vs CPU max rel %.2e %s\n"
               "      format error: keys rel %.4f, values rel %.4f, attention output vs exact float inputs rel %.4f\n",
               n, win, vlut, nq, n - nq, ra, ra < 2e-5 ? "OK" : "FAIL", dmax, dmax < 2e-3 ? "OK" : "FAIL", sqrt(kerr / kn), sqrt(verr / vn), sqrt(e2 / n2));
        fails += !(ra < 2e-5) + !(dmax < 2e-3);
        cudaFree(dk); cudaFree(dv);
        /* ---------------- timing (pass 1 only, n = 16384, and n reduced to 4K / 8K) against float16 ---------------- */
        if (pass) {
            __half *f16k, *f16v; CK(cudaMalloc(&f16k, (size_t)KVH * cap * HD * 2)); CK(cudaMalloc(&f16v, (size_t)KVH * cap * HD * 2));
            CK(cudaMemset(f16k, 0, (size_t)KVH * cap * HD * 2)); CK(cudaMemset(f16v, 0, (size_t)KVH * cap * HD * 2));
            cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
            // warm the clocks
            for (int i = 0; i < 200; i++) kv4_attn_k<G, HD><<<dim3(KVH, 32), 128>>>(dq, kc, kp, vc, vs, kr, vr, dpart, p);
            CK(cudaDeviceSynchronize());
            for (int nn : {4096, 8192, 16384}) {
                Kv4P pt = p; pt.n = nn; pt.nq = std::min(nq, std::max(0, (nn - win) / 32 * 32));
                float best4 = 1e9, best16 = 1e9;
                for (int nbv : {8, 16, 32, 64}) {
                    for (int r = 0; r < 30; r++) {
                        cudaEventRecord(a);
                        kv4_attn_k<G, HD><<<dim3(KVH, nbv), 128>>>(dq, kc, kp, vc, vs, kr, vr, dpart, pt);
                        kv4_merge_k<<<H, 128>>>(dpart, dout, nullptr, pt, nbv);
                        cudaEventRecord(b); cudaEventSynchronize(b); float ms; cudaEventElapsedTime(&ms, a, b); best4 = std::min(best4, ms);
                        cudaEventRecord(a);
                        f16_attn_k<G, HD><<<dim3(KVH, nbv), 128>>>(dq, f16k, f16v, dpart, nn, cap, scale);
                        kv4_merge_k<<<H, 128>>>(dpart, dout, nullptr, pt, nbv);   // same merge cost for both
                        cudaEventRecord(b); cudaEventSynchronize(b); cudaEventElapsedTime(&ms, a, b); best16 = std::min(best16, ms);
                    }
                }
                printf("  %5d positions, one layer: kv4 %.1f us, float16 %.1f us (x%.2f); x36 layers: %.2f vs %.2f ms a token\n",
                       nn, best4 * 1e3, best16 * 1e3, best16 / best4, best4 * 36, best16 * 36);
            }
            CK(cudaGetLastError());
            cudaFree(f16k); cudaFree(f16v);
        }
        cudaFree(kc); cudaFree(vc); cudaFree(kp); cudaFree(vs); cudaFree(kr); cudaFree(vr); cudaFree(src_k); cudaFree(src_v);
        cudaFree(dq); cudaFree(dpart); cudaFree(dout);
    }
    printf(fails ? "FAILED (%d)\n" : "ALL OK\n", fails);
    return fails != 0;
}
