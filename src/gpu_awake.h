/* gpu_awake.h -- keep the GPU's clocks up while tokens are generated (MINE_GPU_AWAKE=1; off by default).
 * With the experts on the CPU each token sends ~97 short frames and leaves the card idle between them, and the
 * driver answers with idle clocks (memory at 405-810 MHz of 6000). Clocks can't be locked without admin rights,
 * so a helper thread keeps ONE spinning GPU thread (no memory traffic, one warp of one SM) on a low-priority
 * stream of the engine's own context: the driver sees a busy card and the frames run beside it.
 * It computes nothing and touches no buffer. Every kernel ends by itself after MINE_GPU_AWAKE_US, the thread stops
 * launching AWAKE_GRACE_MS after the last decode step, and any CUDA error ends it for good.
 * MINE_GPU_AWAKE_US: a kernel's length; MINE_GPU_AWAKE_GAP_US: the timer's period; MINE_GPU_AWAKE_DEPTH: kernels queued at most. */
#ifndef GPU_AWAKE_H
#define GPU_AWAKE_H
#ifdef _WIN32
#define AWAKE_GRACE_MS 700
static struct {
    int on, us, gap, depth, dev; volatile LONG stop; volatile LONG64 last;   /* on: -1 until the first decode step */
    HANDLE th, wake; unsigned long long launched, naps;
} g_awake = { .on = -1 };
static const char awake_ptx[] =
    ".version 6.0\n.target sm_50\n.address_size 64\n"
    ".visible .entry spin(.param .u64 ns, .param .u32 cap) {\n"
    ".reg .u64 %n,%a,%b,%d;\n.reg .u32 %i,%c;\n.reg .pred %p,%q;\n"
    "ld.param.u64 %n,[ns];\nld.param.u32 %c,[cap];\nmov.u32 %i,0;\nmov.u64 %a,%globaltimer;\n"
    "L:\nmov.u64 %b,%globaltimer;\nsub.u64 %d,%b,%a;\nadd.u32 %i,%i,1;\n"
    "setp.lt.u64 %p,%d,%n;\nsetp.lt.u32 %q,%i,%c;\nand.pred %p,%p,%q;\n@%p bra L;\nret;\n}\n";
static DWORD WINAPI awake_main(void *arg) {
    (void)arg;
    HMODULE h = LoadLibraryExA("nvcuda.dll", NULL, LOAD_LIBRARY_SEARCH_SYSTEM32);
    int r = -1; const char *at = "nvcuda.dll";
    typedef void *P;
#define AWAKE_FN(ret, var, name, ...) ret (WINAPI *var)(__VA_ARGS__) = h ? (ret (WINAPI *)(__VA_ARGS__))(void *)GetProcAddress(h, name) : NULL
    AWAKE_FN(int, dget, "cuDeviceGet", int *, int);
    AWAKE_FN(int, retain, "cuDevicePrimaryCtxRetain", P *, int);
    AWAKE_FN(int, setcur, "cuCtxSetCurrent", P);
    AWAKE_FN(int, range, "cuCtxGetStreamPriorityRange", int *, int *);
    AWAKE_FN(int, mkstream, "cuStreamCreateWithPriority", P *, unsigned, int);
    AWAKE_FN(int, load, "cuModuleLoadData", P *, const void *);
    AWAKE_FN(int, getfn, "cuModuleGetFunction", P *, P, const char *);
    AWAKE_FN(int, mkev, "cuEventCreate", P *, unsigned);
    AWAKE_FN(int, rec, "cuEventRecord", P, P);
    AWAKE_FN(int, query, "cuEventQuery", P);
    AWAKE_FN(int, launch, "cuLaunchKernel", P, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, P, P *, P *);
#undef AWAKE_FN
    if (!dget || !retain || !setcur || !range || !mkstream || !load || !getfn || !mkev || !rec || !query || !launch) goto out;
    P ctx, st, mod, fn, ev[8]; int dv, lo = 0, hi = 0, head = 0, n = 0;
    at = "setup";
    if ((r = dget(&dv, g_awake.dev)) || (r = retain(&ctx, dv)) || (r = setcur(ctx)) || (r = range(&lo, &hi)) ||
        (r = mkstream(&st, 0, lo)) || (r = load(&mod, awake_ptx)) || (r = getfn(&fn, mod, "spin"))) goto out;
    for (int i = 0; i < g_awake.depth; i++) if ((r = mkev(&ev[i], 2))) goto out;   /* 2: no timing */
    /* a plain Sleep is as coarse as 15.6 ms, and timeBeginPeriod would change the whole process */
    HANDLE tm = CreateWaitableTimerExW(NULL, NULL, 2 /* HIGH_RESOLUTION */, TIMER_ALL_ACCESS);
    at = "timer"; r = -1; if (!tm) goto out;
    at = "launch";
    unsigned long long ns = (unsigned long long)g_awake.us * 1000; unsigned cap = (unsigned)g_awake.us * 2000u;   /* the cap only matters if the timer stood still */
    while (!g_awake.stop) {
        if ((LONG64)GetTickCount64() - g_awake.last > AWAKE_GRACE_MS) { g_awake.naps++; WaitForSingleObject(g_awake.wake, INFINITE); continue; }
        while (n > 0 && (r = query(ev[head])) != 600) { if (r) goto out; head = (head + 1) % g_awake.depth; n--; }   /* 600: not ready */
        while (n < g_awake.depth) {
            P a[2] = { &ns, &cap }; int k = (head + n) % g_awake.depth;
            if ((r = launch(fn, 1, 1, 1, 1, 1, 1, 0, st, a, NULL)) || (r = rec(ev[k], st))) goto out;
            n++; g_awake.launched++; query(ev[k]);   /* the query makes the driver submit it now */
        }
        LARGE_INTEGER due; due.QuadPart = -(LONGLONG)g_awake.gap * 10;
        SetWaitableTimer(tm, &due, 0, NULL, NULL, FALSE); WaitForSingleObject(tm, 100);
    }
    return 0;
out:
    fprintf(stderr, "[awake] off: %s failed (%d); the GPU's clocks are the driver's again\n", at, r);
    return 1;
}
static void awake_stop(void) {   /* at exit, before the chain and the tier free the device */
    if (!g_awake.th) return;
    InterlockedExchange(&g_awake.stop, 1); SetEvent(g_awake.wake); WaitForSingleObject(g_awake.th, 2000);
    fprintf(stderr, "[awake] %llu kernels of %d us, slept %llu times\n", g_awake.launched, g_awake.us, g_awake.naps);
    g_awake.th = NULL;
}
static int awake_env(const char *k, int d, int lo, int hi) { const char *e = getenv(k); int v = e && *e ? atoi(e) : d; return v < lo ? lo : v > hi ? hi : v; }
/* every decode step calls this */
static void awake_touch(int dev) {
    if (g_awake.on < 0) {
        g_awake.on = awake_env("MINE_GPU_AWAKE", 0, 0, 1);
        if (g_awake.on) {
            g_awake.dev = dev; g_awake.us = awake_env("MINE_GPU_AWAKE_US", 4000, 20, 20000);
            g_awake.gap = awake_env("MINE_GPU_AWAKE_GAP_US", 3000, 100, 100000); g_awake.depth = awake_env("MINE_GPU_AWAKE_DEPTH", 2, 1, 8);
            g_awake.last = (LONG64)GetTickCount64(); g_awake.wake = CreateEventA(NULL, FALSE, FALSE, NULL);
            g_awake.th = CreateThread(NULL, 0, awake_main, NULL, 0, NULL);
            if (g_awake.th) atexit(awake_stop);
        }
    }
    if (!g_awake.on) return;
    InterlockedExchange64(&g_awake.last, (LONG64)GetTickCount64()); SetEvent(g_awake.wake);
}
#else
static void awake_touch(int dev) { (void)dev; }
#endif
#endif
