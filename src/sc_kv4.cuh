/* sc_kv4.cuh: a 4-bit KV cache on the CUDA chain's device: keys per channel, values rotated (SPARECORE_KV4).
 * CUDA only (NVIDIA): plain integer / float arithmetic and warp shuffles, no tensor cores, any sm_75+ card.
 *
 * Format of one attention layer (KVH kv heads, head dim HD, cap positions, a multiple of 32):
 *   keys, per channel (KIVI's keys): positions in groups of 32; per (head, group, channel) a float16 minimum and step,
 *     each key element a 4-bit code, value = min + code * step.        kc [KVH][cap][HD/2] bytes, kp [KVH][cap/32][2][HD] half
 *     Keys carry a few large channels (RoPE's low frequencies); a scale per channel holds them, a scale per token
 *     spreads their size over every channel's step (4-bit keys per token: KL 0.08 from float16 on Qwen3-4B, per
 *     channel 0.0035 with 4-bit values, kvsim.h).
 *   values, per token, rotated: random signs then a normalised Walsh-Hadamard transform over the head (orthogonal, so
 *     sum_t p_t v_t can be taken in the rotated space and turned back once a head), then blocks of 32 with a float16
 *     scale, each element a 4-bit code read through a 16-entry table (q4_0's code - 8, or Lloyd-Max levels).
 *                                                                       vc [KVH][cap][HD/2] bytes, vs [KVH][cap][HD/32] half
 *   the newest positions in float16, a ring of R = win + 32 rows a head: keys as they are, values ROTATED (so their
 *     products add to the same rotated sums).                          kr, vr [KVH][R][HD] half, position t at t % R
 * The positions [0, nq) are packed, [nq, n) are in the ring, nq = max(0, (n - win) / 32 * 32): a group is packed when
 * all its 32 positions are at least `win` behind the newest. 4.75 bits a value with the scales (keys 4 + 32/32 per
 * channel group, values 4 + 16/32): 3.37x fewer bytes than float16 for the packed part.
 *
 * Write (a step of S rows from pos_base): kv4_put_k packs the groups that leave the window (their rows from the ring
 * or from the step's own rows), then kv4_ring_k stores the step's rows that stay recent. Read: kv4_attn_k (one new
 * token, flash-decoding parts over the groups, the ring in the last part) + kv4_merge_k (parts joined, values rotated
 * back, gate); kv4_deq_k turns positions back into a float16 cache (a prompt chunk's attention, the host's copy). */
#ifndef SC_KV4_CUH
#define SC_KV4_CUH
#include <cuda_runtime.h>
#include <cuda_fp16.h>

#define KV4_GRP 32

struct Kv4P {
    int KVH, hd, cap, R, win;      /* R: ring rows (win + 32) */
    int H;                          /* query heads (G = H / KVH) */
    int vlut;                       /* 0: q4_0 (code - 8), 1: Lloyd-Max levels of N(0,1) */
    /* write */
    int pos_base, g0;               /* the step's first position; first group to pack (grid x = groups) */
    long long src_off, src_row, src_head;   /* the step's row s of head h at src_off + s*src_row + h*src_head */
    int t0;                         /* ring writes / dequantization: from position t0 (grid x = positions) */
    int dcap;                       /* dequantization target's rows a head */
    /* read */
    int n, nq;                      /* positions held (the new one included), the packed ones */
    float scale;
    int q_off, q_seg, o_off, has_gate, g_off, g_seg;
};

__constant__ float kv4_lut[2][16] = {
    {-8.f, -7.f, -6.f, -5.f, -4.f, -3.f, -2.f, -1.f, 0.f, 1.f, 2.f, 3.f, 4.f, 5.f, 6.f, 7.f},
    {-2.7326f, -2.0690f, -1.6181f, -1.2562f, -0.9424f, -0.6568f, -0.3881f, -0.1284f,
      0.1284f, 0.3881f, 0.6568f, 0.9424f, 1.2562f, 1.6181f, 2.0690f, 2.7326f}};
/* the Lloyd-Max levels' midpoints (positive half): a value / RMS past mid[k] is level k+1 or beyond */
__constant__ float kv4_lmid[7] = {0.25825f, 0.52245f, 0.7996f, 1.0993f, 1.43715f, 1.84355f, 2.4008f};

__device__ __forceinline__ float kv4_sign(int d) { return (__popc((unsigned)d * 0x2545F491u + 0x9E3779B9u) & 1) ? -1.f : 1.f; }

/* x[0, n) in shared memory, normalised Walsh-Hadamard by the block (n a power of two) */
__device__ __forceinline__ void kv4_fwht(float *x, int n) {
    for (int len = 1; len < n; len <<= 1) {
        __syncthreads();
        for (int i = threadIdx.x; i < n / 2; i += blockDim.x) {
            const int j = (i / len) * 2 * len + (i % len);
            const float a = x[j], b = x[j + len];
            x[j] = a + b; x[j + len] = a - b;
        }
    }
    __syncthreads();
    const float s = rsqrtf((float)n);
    for (int i = threadIdx.x; i < n; i += blockDim.x) x[i] *= s;
    __syncthreads();
}

template <typename ST> __device__ __forceinline__ float kv4_ld(const ST *p, long long i);
template <> __device__ __forceinline__ float kv4_ld<float>(const float *p, long long i) { return p[i]; }
template <> __device__ __forceinline__ float kv4_ld<__half>(const __half *p, long long i) { return __half2float(p[i]); }

/* one value row (rotated, hd values in x[]) into codes + float16 scales */
__device__ __forceinline__ void kv4_pack_v(const float *x, unsigned char *codes, __half *sc, int hd, int vlut, float *bs) {
    const int nb = hd / 32;
    for (int b = threadIdx.x; b < nb; b += blockDim.x) {
        float amax = 0.f, mx = 0.f, e = 0.f;
        for (int k = 0; k < 32; k++) { const float v = x[b * 32 + k]; e += v * v; if (fabsf(v) > amax) { amax = fabsf(v); mx = v; } }
        const float d = vlut ? sqrtf(e / 32.f) : mx / -8.f;   /* q4_0: the signed absmax / -8 */
        const __half dh = __float2half_rn(d);
        sc[b] = dh; bs[b] = vlut ? __half2float(dh) : d;      /* q4_0 codes from the unrounded d, as ggml does */
    }
    __syncthreads();
    for (int j = threadIdx.x; j < hd / 2; j += blockDim.x) {
        int c2[2];
        for (int u = 0; u < 2; u++) {
            const int dd = 2 * j + u; const float d = bs[dd >> 5], v = x[dd];
            int c;
            if (!vlut) { const float id = d != 0.f ? 1.f / d : 0.f; c = (int)(signed char)(int)(v * id + 8.5f); c = c < 0 ? 0 : c > 15 ? 15 : c; }
            else {
                const float a = d > 0.f ? fabsf(v) / d : 0.f; int k = 0;
                while (k < 7 && a > kv4_lmid[k]) k++;
                c = v >= 0.f ? 8 + k : 7 - k;
            }
            c2[u] = c;
        }
        codes[j] = (unsigned char)(c2[0] | (c2[1] << 4));
    }
    __syncthreads();
}

/* PUT: groups [g0, g0 + gridDim.x) of every head packed. Grid (groups, KVH), block 128. The rows of a group come from
 * the ring (t < pos_base) or the step's source. Keys: per channel min / step; values: each row rotated and packed. */
template <typename ST>
__global__ static void __launch_bounds__(128) kv4_put_k(unsigned char *__restrict__ kc, __half *__restrict__ kp,
        unsigned char *__restrict__ vc, __half *__restrict__ vs, const __half *__restrict__ kr, const __half *__restrict__ vr,
        const ST *__restrict__ sk, const ST *__restrict__ sv, Kv4P p) {
    __shared__ float x[KV4_GRP][256 + 1];
    __shared__ float bs[8];
    const int g = p.g0 + blockIdx.x, h = blockIdx.y, hd = p.hd, tid = threadIdx.x;
    for (int i = tid; i < KV4_GRP * hd; i += blockDim.x) {
        const int r = i / hd, d = i % hd, t = g * KV4_GRP + r;
        x[r][d] = t < p.pos_base ? __half2float(kr[((size_t)h * p.R + t % p.R) * hd + d])
                                 : kv4_ld(sk, p.src_off + (long long)(t - p.pos_base) * p.src_row + (long long)h * p.src_head + d);
    }
    __syncthreads();
    __half *par = kp + ((size_t)h * (p.cap / KV4_GRP) + g) * 2 * hd;
    for (int d = tid; d < hd; d += blockDim.x) {
        float lo = x[0][d], hi = lo;
        for (int r = 1; r < KV4_GRP; r++) { lo = fminf(lo, x[r][d]); hi = fmaxf(hi, x[r][d]); }
        const __half mnh = __float2half_rn(lo), sth = __float2half_rn((hi - lo) / 15.f);
        par[d] = mnh; par[hd + d] = sth;
        const float mn = __half2float(mnh), st = __half2float(sth), inv = st > 0.f ? 1.f / st : 0.f;
        for (int r = 0; r < KV4_GRP; r++) {
            int c = st > 0.f ? __float2int_rn((x[r][d] - mn) * inv) : 0;
            x[r][d] = (float)(c < 0 ? 0 : c > 15 ? 15 : c);
        }
    }
    __syncthreads();
    for (int i = tid; i < KV4_GRP * hd / 2; i += blockDim.x) {
        const int r = i / (hd / 2), j = i % (hd / 2), t = g * KV4_GRP + r;
        kc[((size_t)h * p.cap + t) * (hd / 2) + j] = (unsigned char)((int)x[r][2 * j] | ((int)x[r][2 * j + 1] << 4));
    }
    __syncthreads();
    for (int r = 0; r < KV4_GRP; r++) {   /* values: ring rows are rotated already, the step's rows are rotated here */
        const int t = g * KV4_GRP + r;
        float *row = x[0];
        if (t < p.pos_base) {
            for (int d = tid; d < hd; d += blockDim.x) row[d] = __half2float(vr[((size_t)h * p.R + t % p.R) * hd + d]);
            __syncthreads();
        } else {
            for (int d = tid; d < hd; d += blockDim.x)
                row[d] = kv4_ld(sv, p.src_off + (long long)(t - p.pos_base) * p.src_row + (long long)h * p.src_head + d) * kv4_sign(d);
            kv4_fwht(row, hd);
        }
        kv4_pack_v(row, vc + ((size_t)h * p.cap + t) * (hd / 2), vs + ((size_t)h * p.cap + t) * (hd / 32), hd, p.vlut, bs);
    }
}

/* RING: the step's rows at positions [t0, t0 + gridDim.x) (t0 >= pos_base) into the ring, values rotated. Grid (rows, KVH). */
template <typename ST>
__global__ static void __launch_bounds__(128) kv4_ring_k(__half *__restrict__ kr, __half *__restrict__ vr,
        const ST *__restrict__ sk, const ST *__restrict__ sv, Kv4P p) {
    __shared__ float x[256];
    const int t = p.t0 + blockIdx.x, h = blockIdx.y, hd = p.hd;
    const long long sb = p.src_off + (long long)(t - p.pos_base) * p.src_row + (long long)h * p.src_head;
    __half *ko = kr + ((size_t)h * p.R + t % p.R) * hd, *vo = vr + ((size_t)h * p.R + t % p.R) * hd;
    for (int d = threadIdx.x; d < hd; d += blockDim.x) { ko[d] = __float2half_rn(kv4_ld(sk, sb + d)); x[d] = kv4_ld(sv, sb + d) * kv4_sign(d); }
    kv4_fwht(x, hd);
    for (int d = threadIdx.x; d < hd; d += blockDim.x) vo[d] = __float2half_rn(x[d]);
}

/* DEQ: positions [t0, t0 + gridDim.x) into float16 caches dk, dv [KVH][dcap][hd] (the original domain). Grid (rows, KVH). */
__global__ static void __launch_bounds__(128) kv4_deq_k(__half *__restrict__ dk, __half *__restrict__ dv,
        const unsigned char *__restrict__ kc, const __half *__restrict__ kp, const unsigned char *__restrict__ vc,
        const __half *__restrict__ vs, const __half *__restrict__ kr, const __half *__restrict__ vr, Kv4P p) {
    __shared__ float x[256];
    const int t = p.t0 + blockIdx.x, h = blockIdx.y, hd = p.hd;
    __half *ko = dk + ((size_t)h * p.dcap + t) * hd, *vo = dv + ((size_t)h * p.dcap + t) * hd;
    if (t < p.nq) {
        const unsigned char *k8 = kc + ((size_t)h * p.cap + t) * (hd / 2), *v8 = vc + ((size_t)h * p.cap + t) * (hd / 2);
        const __half *par = kp + ((size_t)h * (p.cap / KV4_GRP) + t / KV4_GRP) * 2 * hd, *sc = vs + ((size_t)h * p.cap + t) * (hd / 32);
        for (int d = threadIdx.x; d < hd; d += blockDim.x) {
            const unsigned kb = k8[d >> 1], vb = v8[d >> 1];
            const int ck = (d & 1) ? kb >> 4 : kb & 15, cv = (d & 1) ? vb >> 4 : vb & 15;
            ko[d] = __float2half_rn(__half2float(par[d]) + ck * __half2float(par[hd + d]));
            x[d] = kv4_lut[p.vlut][cv] * __half2float(sc[d >> 5]);
        }
    } else {
        for (int d = threadIdx.x; d < hd; d += blockDim.x) {
            ko[d] = kr[((size_t)h * p.R + t % p.R) * hd + d];
            x[d] = __half2float(vr[((size_t)h * p.R + t % p.R) * hd + d]);
        }
    }
    kv4_fwht(x, hd);
    for (int d = threadIdx.x; d < hd; d += blockDim.x) vo[d] = __float2half_rn(x[d] * kv4_sign(d));
}

/* the normalised Walsh-Hadamard transform of a row held by one warp: lane holds dims [lane*DPL, lane*DPL + DPL) */
template <int DPL>
__device__ __forceinline__ void kv4_wfwht(float (&x)[DPL], int lane) {
#pragma unroll
    for (int len = 1; len < DPL; len <<= 1)
#pragma unroll
        for (int k = 0; k < DPL; k++)
            if (!(k & len)) { const float a = x[k], b = x[k + len]; x[k] = a + b; x[k + len] = a - b; }
#pragma unroll
    for (int lo = 1; lo < 32; lo <<= 1) {   /* the stride len = lo * DPL crosses lanes */
        const bool hi = lane & lo;
#pragma unroll
        for (int k = 0; k < DPL; k++) { const float o = __shfl_xor_sync(0xffffffffu, x[k], lo); x[k] = hi ? o - x[k] : x[k] + o; }
    }
    const float s = rsqrtf((float)(DPL * 32));
#pragma unroll
    for (int k = 0; k < DPL; k++) x[k] *= s;
}
/* DEQ, the fast way: a warp a (row, head), 8 rows a block of 256. Grid (ceil(rows / 8), KVH). Same output as kv4_deq_k. */
template <int HD>
__global__ static void __launch_bounds__(256) kv4_deqw_k(__half *__restrict__ dk, __half *__restrict__ dv,
        const unsigned char *__restrict__ kc, const __half *__restrict__ kp, const unsigned char *__restrict__ vc,
        const __half *__restrict__ vs, const __half *__restrict__ kr, const __half *__restrict__ vr, Kv4P p, int rows) {
    constexpr int DPL = HD / 32;
    const int lane = threadIdx.x & 31, r = blockIdx.x * 8 + (threadIdx.x >> 5), h = blockIdx.y;
    if (r >= rows) return;   /* a whole warp leaves together */
    const int t = p.t0 + r, d0 = lane * DPL;
    float kx[DPL], vx[DPL];
    if (t < p.nq) {
        const unsigned char *k8 = kc + ((size_t)h * p.cap + t) * (HD / 2) + d0 / 2, *v8 = vc + ((size_t)h * p.cap + t) * (HD / 2) + d0 / 2;
        const __half *par = kp + ((size_t)h * (p.cap / KV4_GRP) + t / KV4_GRP) * 2 * HD;
        const float vsc = __half2float(vs[((size_t)h * p.cap + t) * (HD / 32) + d0 / 32]);
        const float *lut = kv4_lut[p.vlut];
#pragma unroll
        for (int j = 0; j < DPL / 2; j++) {
            const unsigned kb = k8[j], vb = v8[j];
            const int d = d0 + 2 * j;
            kx[2 * j] = __half2float(par[d]) + (float)(kb & 15) * __half2float(par[HD + d]);
            kx[2 * j + 1] = __half2float(par[d + 1]) + (float)(kb >> 4) * __half2float(par[HD + d + 1]);
            vx[2 * j] = lut[vb & 15] * vsc; vx[2 * j + 1] = lut[vb >> 4] * vsc;
        }
    } else {
        const __half *kq = kr + ((size_t)h * p.R + t % p.R) * HD + d0, *vq = vr + ((size_t)h * p.R + t % p.R) * HD + d0;
#pragma unroll
        for (int k = 0; k < DPL; k++) { kx[k] = __half2float(kq[k]); vx[k] = __half2float(vq[k]); }
    }
    kv4_wfwht<DPL>(vx, lane);
    __half *ko = dk + ((size_t)h * p.dcap + t) * HD + d0, *vo = dv + ((size_t)h * p.dcap + t) * HD + d0;
#pragma unroll
    for (int k = 0; k < DPL; k++) { ko[k] = __float2half_rn(kx[k]); vo[k] = __float2half_rn(vx[k] * kv4_sign(d0 + k)); }
}

/* UNRING: packed positions [t0, t0 + gridDim.x) back into the ring (a rewind below the packed frontier: those rows
 * are recent again and their group will be packed anew). Keys decoded, values decoded but left rotated. Grid (rows, KVH). */
__global__ static void __launch_bounds__(128) kv4_unring_k(__half *__restrict__ kr, __half *__restrict__ vr,
        const unsigned char *__restrict__ kc, const __half *__restrict__ kp, const unsigned char *__restrict__ vc,
        const __half *__restrict__ vs, Kv4P p) {
    const int t = p.t0 + blockIdx.x, h = blockIdx.y, hd = p.hd;
    const unsigned char *k8 = kc + ((size_t)h * p.cap + t) * (hd / 2), *v8 = vc + ((size_t)h * p.cap + t) * (hd / 2);
    const __half *par = kp + ((size_t)h * (p.cap / KV4_GRP) + t / KV4_GRP) * 2 * hd, *sc = vs + ((size_t)h * p.cap + t) * (hd / 32);
    __half *ko = kr + ((size_t)h * p.R + t % p.R) * hd, *vo = vr + ((size_t)h * p.R + t % p.R) * hd;
    for (int d = threadIdx.x; d < hd; d += blockDim.x) {
        const unsigned kb = k8[d >> 1], vb = v8[d >> 1];
        const int ck = (d & 1) ? kb >> 4 : kb & 15, cv = (d & 1) ? vb >> 4 : vb & 15;
        ko[d] = __float2half_rn(__half2float(par[d]) + ck * __half2float(par[hd + d]));
        vo[d] = __float2half_rn(kv4_lut[p.vlut][cv] * __half2float(sc[d >> 5]));
    }
}

/* nibble k (dims 2j, 2j + 1 in byte j: low, high) of a lane's 8 code bytes: as an integer, and as a float without an I2F
 * (0x4B000000 | c is the float 2^23 + c) */
__device__ __forceinline__ unsigned kv4_nibu(uint2 w, int k) { return ((k < 8 ? w.x : w.y) >> (4 * (k & 7))) & 15u; }
__device__ __forceinline__ float kv4_nibf(uint2 w, int k) { return __int_as_float(0x4B000000u | kv4_nibu(w, k)) - 8388608.f; }

/* ATTN part 1, one new token. Grid (KVH, NB), block 128 = 4 warps; a row is read by LPR = HD/16 lanes (DPS = 16 dims
 * each: 8 code bytes of K and of V, one V scale), a warp takes RPW = 32/LPR rows at a time. Block b takes groups [b*per, ...) of the packed positions; the last block also the
 * ring's positions [nq, n). A lane loads its 16 channels' min and step once a group and rebuilds a key's dims as
 * min + code * step (one FMA a dim, shared by the G heads); no barrier inside the loop. Values: code - 8 (or the
 * Lloyd-Max level from shared memory), their block scale folded into the softmax weight; summed in the rotated domain.
 * Parts: [KVH][NB][G][2 + HD] (max, sum, acc). */
template <int G, int HD>
__global__ static void __launch_bounds__(128) kv4_attn_k(const float *__restrict__ q, const unsigned char *__restrict__ kc,
        const __half *__restrict__ kp, const unsigned char *__restrict__ vc, const __half *__restrict__ vs,
        const __half *__restrict__ kr, const __half *__restrict__ vr, float *__restrict__ part, Kv4P p) {
    constexpr int DPS = 16, NBY = 8, LPR = HD / DPS, RPW = 32 / LPR;   /* dims a lane, their bytes; lanes a row, rows a warp */
    constexpr bool QREG = G * DPS <= 64;         /* the query's dims in registers; a wider head reads them from shared memory */
    constexpr int QG = QREG ? G : 1, QD = QREG ? DPS : 1;
    __shared__ __align__(16) float shm_[4 * G * HD];   /* qf while reading; then the 4 warps' sums (wa) */
    float (*qf)[HD] = reinterpret_cast<float (*)[HD]>(shm_);            /* the queries times the softmax scale */
    float (*wa)[G][HD] = reinterpret_cast<float (*)[G][HD]>(shm_);
    __shared__ float wm[4][G], wl[4][G];
    const int h = blockIdx.x, b = blockIdx.y, NB = gridDim.y, tid = threadIdx.x;
    const int lane = tid & 31, warp = tid >> 5, grp = lane / LPR, sub = lane % LPR;
    for (int i = tid; i < G * HD; i += blockDim.x) {
        const int g = i / HD, d = i % HD;
        qf[g][d] = q[p.q_off + (h * G + g) * p.q_seg + d] * p.scale;
    }
    float m[G], l[G], acc[G][DPS];
#pragma unroll
    for (int g = 0; g < G; g++) {
        m[g] = -3.0e38f; l[g] = 0.f;
#pragma unroll
        for (int k = 0; k < DPS; k++) acc[g][k] = 0.f;
    }
    __shared__ float slut[16];   /* the values' levels (Lloyd-Max; the linear q4_0 codes need none) */
    if (tid < 16) slut[tid] = kv4_lut[p.vlut][tid];
    __syncthreads();   /* qf and slut are read-only from here */
    const int ng = p.nq / KV4_GRP, per = (ng + NB - 1) / NB, gb0 = b * per, gb1 = min(ng, gb0 + per);
    const int ncg = p.cap / KV4_GRP;
    const bool lm = p.vlut != 0;
    constexpr int NP = KV4_GRP / (4 * RPW);         /* the rows a lane takes in a group */
    constexpr int CH = (G <= 4 && NP >= 2) ? 2 : 1;  /* rows taken together: one softmax rescale for them */
    for (int gi = gb0; gi < gb1; gi++) {
        /* the lane's channels' min and step for this group (the key = min + code * step, rebuilt in registers) */
        float mn[DPS], st[DPS];
        {
            const uint4 *pa = reinterpret_cast<const uint4 *>(kp + ((size_t)h * ncg + gi) * 2 * HD + sub * DPS);
            const uint4 *pb = reinterpret_cast<const uint4 *>(kp + ((size_t)h * ncg + gi) * 2 * HD + HD + sub * DPS);
            uint4 w[4] = {pa[0], pa[1], pb[0], pb[1]};
            const __half2 *hh = reinterpret_cast<const __half2 *>(w);
#pragma unroll
            for (int k = 0; k < DPS / 2; k++) {
                const float2 a = __half22float2(hh[k]), c = __half22float2(hh[DPS / 2 + k]);
                mn[2 * k] = a.x; mn[2 * k + 1] = a.y; st[2 * k] = c.x; st[2 * k + 1] = c.y;
            }
        }
#pragma unroll 1
        for (int pp = 0; pp < NP; pp += CH) {
            uint2 kw[CH], vw[CH];
            float vsc[CH];
#pragma unroll
            for (int r = 0; r < CH; r++) {
                const int t = gi * KV4_GRP + (pp + r) * 4 * RPW + warp * RPW + grp;
                const size_t row = (size_t)h * p.cap + t;
                kw[r] = *reinterpret_cast<const uint2 *>(kc + row * (HD / 2) + sub * NBY);
                vw[r] = *reinterpret_cast<const uint2 *>(vc + row * (HD / 2) + sub * NBY);
                vsc[r] = __half2float(vs[row * (HD / 32) + (sub * DPS) / 32]);
            }
            float s[CH][G];
#pragma unroll
            for (int r = 0; r < CH; r++) {
                float kf[DPS];
#pragma unroll
                for (int k = 0; k < DPS; k++) kf[k] = fmaf(kv4_nibf(kw[r], k), st[k], mn[k]);
#pragma unroll
                for (int g = 0; g < G; g++) {
                    const float4 *q4 = reinterpret_cast<const float4 *>(&qf[g][sub * DPS]);
                    float a = 0.f;
#pragma unroll
                    for (int k4 = 0; k4 < DPS / 4; k4++) {
                        const float4 qq = q4[k4];
                        a = fmaf(qq.x, kf[4 * k4], a); a = fmaf(qq.y, kf[4 * k4 + 1], a);
                        a = fmaf(qq.z, kf[4 * k4 + 2], a); a = fmaf(qq.w, kf[4 * k4 + 3], a);
                    }
                    s[r][g] = a;
                }
            }
#pragma unroll
            for (int off = 1; off < LPR; off <<= 1)
#pragma unroll
                for (int r = 0; r < CH; r++)
#pragma unroll
                    for (int g = 0; g < G; g++) s[r][g] += __shfl_xor_sync(0xffffffffu, s[r][g], off);
            float vf[CH][DPS];   /* the values' codes as levels; their scale goes into the softmax weight */
#pragma unroll
            for (int r = 0; r < CH; r++) {
                if (lm) {
#pragma unroll
                    for (int k = 0; k < DPS; k++) vf[r][k] = slut[kv4_nibu(vw[r], k)];
                } else {
#pragma unroll
                    for (int k = 0; k < DPS; k++) vf[r][k] = kv4_nibf(vw[r], k) - 8.f;
                }
            }
#pragma unroll
            for (int g = 0; g < G; g++) {
                float mx = m[g];
#pragma unroll
                for (int r = 0; r < CH; r++) mx = fmaxf(mx, s[r][g]);
                const float corr = __expf(m[g] - mx);
                float e[CH], lsum = 0.f;
#pragma unroll
                for (int r = 0; r < CH; r++) { const float x = __expf(s[r][g] - mx); lsum += x; e[r] = x * vsc[r]; }
                l[g] = l[g] * corr + lsum;
#pragma unroll
                for (int k = 0; k < DPS; k++) {
                    float a = acc[g][k] * corr;
#pragma unroll
                    for (int r = 0; r < CH; r++) a = fmaf(e[r], vf[r][k], a);
                    acc[g][k] = a;
                }
                m[g] = mx;
            }
        }
    }
    __syncthreads();   /* qf is read below even when this block had no group (its writes above, unsynced then) */
    if (b == NB - 1) {   /* the ring's positions: keys and (rotated) values in float16 */
        float qr[QG][QD];
        if constexpr (QREG) {
#pragma unroll
            for (int g = 0; g < G; g++)
#pragma unroll
                for (int k = 0; k < DPS; k++) qr[g][k] = qf[g][sub * DPS + k];
        }
        for (int w = p.nq + warp * RPW + grp; w - grp < p.n; w += 4 * RPW) {
            const bool ok = w < p.n;
            const int t = ok ? w : p.nq;
            const __half *kq = kr + ((size_t)h * p.R + t % p.R) * HD + sub * DPS, *vq = vr + ((size_t)h * p.R + t % p.R) * HD + sub * DPS;
            float kv[DPS], vv[DPS];
#pragma unroll
            for (int k = 0; k < DPS; k++) { kv[k] = __half2float(kq[k]); vv[k] = __half2float(vq[k]); }
            float s[G];
#pragma unroll
            for (int g = 0; g < G; g++) {
                float a = 0.f;
#pragma unroll
                for (int k = 0; k < DPS; k++) a += (QREG ? qr[QREG ? g : 0][QREG ? k : 0] : qf[g][sub * DPS + k]) * kv[k];
                s[g] = a;
            }
#pragma unroll
            for (int off = 1; off < LPR; off <<= 1)
#pragma unroll
                for (int g = 0; g < G; g++) s[g] += __shfl_xor_sync(0xffffffffu, s[g], off);
            if (ok) {
#pragma unroll
                for (int g = 0; g < G; g++) {
                    const float x = s[g], mn = fmaxf(m[g], x), corr = __expf(m[g] - mn), e = __expf(x - mn);
                    l[g] = l[g] * corr + e;
#pragma unroll
                    for (int k = 0; k < DPS; k++) acc[g][k] = acc[g][k] * corr + e * vv[k];
                    m[g] = mn;
                }
            }
        }
    }
#pragma unroll
    for (int off = LPR; off < 32; off <<= 1)   /* the RPW row slots of a warp joined (lanes sub + LPR k hold the same dims) */
#pragma unroll
        for (int g = 0; g < G; g++) {
            const float m2 = __shfl_xor_sync(0xffffffffu, m[g], off), l2 = __shfl_xor_sync(0xffffffffu, l[g], off);
            const float mn = fmaxf(m[g], m2);
            const float f1 = m[g] > -1.0e38f ? __expf(m[g] - mn) : 0.f, f2 = m2 > -1.0e38f ? __expf(m2 - mn) : 0.f;
#pragma unroll
            for (int k = 0; k < DPS; k++) { const float a2 = __shfl_xor_sync(0xffffffffu, acc[g][k], off); acc[g][k] = acc[g][k] * f1 + a2 * f2; }
            l[g] = l[g] * f1 + l2 * f2; m[g] = mn;
        }
    __syncthreads();   /* wa takes qf / qs's place */
    if (lane == 0)
#pragma unroll
        for (int g = 0; g < G; g++) { wm[warp][g] = m[g]; wl[warp][g] = l[g]; }
    if (grp == 0)
#pragma unroll
        for (int g = 0; g < G; g++)
#pragma unroll
            for (int k = 0; k < DPS; k++) wa[warp][g][sub * DPS + k] = acc[g][k];
    __syncthreads();
    float *pb = part + ((size_t)h * NB + b) * G * (2 + HD);
    for (int i = tid; i < G * HD; i += blockDim.x) {
        const int g = i / HD, d = i % HD;
        float M = -3.0e38f;
        for (int k = 0; k < 4; k++) M = fmaxf(M, wm[k][g]);
        float L = 0.f, A = 0.f;
        for (int k = 0; k < 4; k++) {
            const float f = wm[k][g] > -1.0e38f ? __expf(wm[k][g] - M) : 0.f;
            L += wl[k][g] * f; A += wa[k][g][d] * f;
        }
        pb[(size_t)g * (2 + HD) + 2 + d] = A;
        if (d == 0) { pb[(size_t)g * (2 + HD)] = M; pb[(size_t)g * (2 + HD) + 1] = L; }
    }
}

/* ATTN part 2: grid (H), block 128: the NB parts of query head hq joined, rotated back, gated, written */
__global__ static void kv4_merge_k(const float *__restrict__ part, float *__restrict__ o, const float *__restrict__ gt, Kv4P p, int NB) {
    __shared__ float x[256];
    const int hq = blockIdx.x, G = p.H / p.KVH, h = hq / G, g = hq % G, hd = p.hd;
    float M = -3.0e38f;
    for (int b = 0; b < NB; b++) M = fmaxf(M, part[(((size_t)h * NB + b) * G + g) * (2 + hd)]);
    float L = 0.f;
    for (int b = 0; b < NB; b++) {
        const float *pb = part + (((size_t)h * NB + b) * G + g) * (2 + hd);
        if (pb[0] > -1.0e38f) L += pb[1] * __expf(pb[0] - M);
    }
    const float inv = L > 0.f ? 1.f / L : 0.f;
    for (int d = threadIdx.x; d < hd; d += blockDim.x) {
        float A = 0.f;
        for (int b = 0; b < NB; b++) {
            const float *pb = part + (((size_t)h * NB + b) * G + g) * (2 + hd);
            if (pb[0] > -1.0e38f) A += pb[2 + d] * __expf(pb[0] - M);
        }
        x[d] = A * inv;
    }
    kv4_fwht(x, hd);
    const int ob = p.o_off + hq * hd, gb = p.g_off + hq * p.g_seg;
    for (int d = threadIdx.x; d < hd; d += blockDim.x) {
        float v = x[d] * kv4_sign(d);
        if (p.has_gate) v *= 1.f / (1.f + __expf(-gt[gb + d]));
        o[ob + d] = v;
    }
}
#endif
