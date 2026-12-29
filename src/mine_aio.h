/* mine_aio.h: expert reads that bypass the OS file cache, with many reads in flight.
 *
 * Why: on Windows, colibri's GGUF reader (gguf.h) goes through the file cache and makes each
 * read synchronous (one ReadFile, then GetOverlappedResult(..., TRUE) on an event made for that
 * read). The drive only sees a deep queue when many threads read at once, and every expert
 * that streams in from the disk also lands in the cache, where on a 6 GB machine it pushes out
 * memory the engine wanted for its own warm tier.
 *
 * What: the file is opened once with FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED and bound
 * to an I/O completion port. mine_aio_submit() issues the ReadFile and returns at once, so a
 * single thread can put dozens of reads in flight. One completion thread reaps them with
 * GetQueuedCompletionStatusEx and marks each request done. Waiters block on a condition
 * variable, so no event is created per read.
 *
 * Unbuffered I/O needs the file offset, the length and the buffer address to be multiples of
 * the volume's sector size. MINE_AIO_ALIGN (4096) covers 512-byte and 4Kn drives;
 * mine_aio_open() checks the volume's logical sector size divides it. mine_aio_span() rounds
 * a byte range out to aligned bounds and says how far into the buffer the wanted bytes start.
 *
 * Elsewhere (Linux/macOS) the same API runs on a pool of reader threads (MINE_AIO_THREADS, default 16)
 * doing pread, so many reads are in flight as on Windows. The file cache is bypassed with O_DIRECT on
 * Linux and F_NOCACHE on macOS; a file system that refuses O_DIRECT (tmpfs, 9p, some FUSE) falls back
 * to cached reads, reported once.
 *
 * Header-only: define MINE_AIO_IMPLEMENTATION in exactly one translation unit.
 */
#ifndef MINE_AIO_H
#define MINE_AIO_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define MINE_AIO_ALIGN 4096u

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <pthread.h>
#endif

enum { MINE_AIO_IDLE = 0, MINE_AIO_PENDING = 1, MINE_AIO_DONE = 2, MINE_AIO_ERROR = 3 };

typedef struct MineAioReq {
#ifdef _WIN32
    OVERLAPPED ov;            /* first member: the completion's OVERLAPPED* is the request */
#else
    struct MineAioReq *next;  /* reader-pool queue link */
#endif
    uint64_t off;             /* file offset, MINE_AIO_ALIGN-aligned */
    uint32_t len;             /* bytes, MINE_AIO_ALIGN-aligned */
    void    *dst;             /* MINE_AIO_ALIGN-aligned buffer of at least len bytes */
    uint32_t got;             /* bytes transferred (may be < len only at the end of the file) */
    uint32_t err;             /* OS error code when state is MINE_AIO_ERROR */
    volatile long state;      /* MINE_AIO_* */
    void    *user;            /* free for the caller */
} MineAioReq;

typedef struct MineAio {
    int      unbuffered;      /* 1 when the handle bypasses the file cache */
    uint64_t file_size;
    volatile long inflight;   /* submitted and not yet completed */
    uint64_t n_reads, n_bytes, n_errors;   /* totals, updated by the completion side */
    /* Device-busy accounting (Windows path, under lock): busy_ns is the time with at least one
     * read in flight, depth_ns the integral of the number in flight over time, so
     * depth_ns / busy_ns is the mean queue depth while busy. t_last: last change, in ns. */
    uint64_t busy_ns, depth_ns, t_last;
#ifdef _WIN32
    HANDLE   h, iocp, thread;
    SRWLOCK  lock;
    CONDITION_VARIABLE cv;
#else
    int      fd;
    int      nthreads, stop;
    MineAioReq *qhead, *qtail;           /* submitted, not yet picked up by a reader */
    void    *threads;                    /* pthread_t[nthreads] */
    pthread_mutex_t mu;
    pthread_cond_t  cv_work, cv_done;
#endif
} MineAio;

/* Round [off, off+n) out to aligned bounds. *skip = where the wanted bytes start in the buffer. */
static inline void mine_aio_span(uint64_t off, uint64_t n, uint64_t *aoff, uint32_t *alen, uint32_t *skip) {
    const uint64_t a0 = off & ~(uint64_t)(MINE_AIO_ALIGN - 1);
    const uint64_t a1 = (off + n + MINE_AIO_ALIGN - 1) & ~(uint64_t)(MINE_AIO_ALIGN - 1);
    *aoff = a0; *alen = (uint32_t)(a1 - a0); *skip = (uint32_t)(off - a0);
}

void *mine_aio_alloc(size_t n);          /* aligned, zero-filled; NULL on failure */
void  mine_aio_free(void *p);

/* 0 on success. Falls back to a cached handle (unbuffered = 0) if the volume refuses
 * unbuffered I/O; that is reported, never silent. */
int   mine_aio_open(MineAio *a, const char *path);
void  mine_aio_close(MineAio *a);

/* Queue one read. Returns 0 if it was issued (it may already be complete), -1 on a bad
 * request (misaligned, or past the end of the file); the request is then MINE_AIO_ERROR. */
int   mine_aio_submit(MineAio *a, MineAioReq *r);

/* Block until r completes. 0 when it completed with all r->len bytes (or every byte up to the
 * end of the file), -1 otherwise. */
int   mine_aio_wait(MineAio *a, MineAioReq *r);

static inline int mine_aio_ready(const MineAioReq *r) { return r->state >= MINE_AIO_DONE; }

#ifdef __cplusplus
}
#endif

/* ======================================================================== implementation */
#ifdef MINE_AIO_IMPLEMENTATION

#include <stdio.h>
#include <string.h>

#ifdef _WIN32

void *mine_aio_alloc(size_t n) {
    /* VirtualAlloc is page-aligned (4096) and zero-filled: what unbuffered reads need. */
    return n ? VirtualAlloc(NULL, n, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE) : NULL;
}
void mine_aio_free(void *p) { if (p) VirtualFree(p, 0, MEM_RELEASE); }

static uint64_t mine_aio__ns(void) {
    static LARGE_INTEGER f;
    LARGE_INTEGER c;
    if (!f.QuadPart) QueryPerformanceFrequency(&f);
    QueryPerformanceCounter(&c);
    return (uint64_t)((double)c.QuadPart * 1e9 / (double)f.QuadPart);
}

/* Lock held: account the time since the last change at the current depth, before it changes. */
static void mine_aio__tick_locked(MineAio *a) {
    const uint64_t now = mine_aio__ns();
    if (a->inflight > 0 && a->t_last) {
        a->busy_ns += now - a->t_last;
        a->depth_ns += (now - a->t_last) * (uint64_t)a->inflight;
    }
    a->t_last = now;
}

static void mine_aio__finish(MineAio *a, MineAioReq *r, DWORD got, DWORD err) {
    r->got = got;
    r->err = err;
    /* State and inflight change under the lock that waiters check them under, so a waiter
     * cannot test, miss this wake, and then sleep with nothing left to wake it. */
    AcquireSRWLockExclusive(&a->lock);
    mine_aio__tick_locked(a);
    r->state = err ? MINE_AIO_ERROR : MINE_AIO_DONE;
    a->n_reads++; a->n_bytes += got; if (err) a->n_errors++;
    InterlockedDecrement(&a->inflight);
    ReleaseSRWLockExclusive(&a->lock);
    WakeAllConditionVariable(&a->cv);
}

#define MINE_AIO_STOP_KEY ((ULONG_PTR)1)

static DWORD WINAPI mine_aio__reaper(LPVOID arg) {
    MineAio *a = (MineAio *)arg;
    OVERLAPPED_ENTRY ents[64];
    for (;;) {
        ULONG n = 0;
        if (!GetQueuedCompletionStatusEx(a->iocp, ents, 64, &n, INFINITE, FALSE)) continue;
        for (ULONG i = 0; i < n; i++) {
            if (ents[i].lpCompletionKey == MINE_AIO_STOP_KEY) return 0;
            MineAioReq *r = (MineAioReq *)ents[i].lpOverlapped;   /* ov is the first member */
            /* Internal holds the NTSTATUS; a failed read reports a nonzero status. */
            DWORD err = 0;
            if (r->ov.Internal != 0) {
                DWORD got = 0;
                if (!GetOverlappedResult(a->h, &r->ov, &got, FALSE)) err = GetLastError();
                if (err == ERROR_HANDLE_EOF) err = 0;
            }
            mine_aio__finish(a, r, ents[i].dwNumberOfBytesTransferred, err);
        }
    }
}

int mine_aio_open(MineAio *a, const char *path) {
    memset(a, 0, sizeof *a);
    InitializeSRWLock(&a->lock);
    InitializeConditionVariable(&a->cv);
    const DWORD share = FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE;
    a->h = CreateFileA(path, GENERIC_READ, share, NULL, OPEN_EXISTING,
                       FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED, NULL);
    a->unbuffered = a->h != INVALID_HANDLE_VALUE;
    if (!a->unbuffered) {
        fprintf(stderr, "[mine_aio] %s: unbuffered open refused (error %lu); using the file cache\n",
                path, (unsigned long)GetLastError());
        a->h = CreateFileA(path, GENERIC_READ, share, NULL, OPEN_EXISTING, FILE_FLAG_OVERLAPPED, NULL);
        if (a->h == INVALID_HANDLE_VALUE) return -1;
    } else {
        /* The volume's logical sector size. FILE_STORAGE_INFO would give it per handle, but
         * mingw-w64 hides it below _WIN32_WINNT 0x0602 and defaults to 0x0601, and windows.h
         * is already in by the time this header is read; GetDiskFreeSpace works everywhere. */
        char vol[MAX_PATH];
        DWORD spc, bps = 0, nfree, ntotal;
        if (GetVolumePathNameA(path, vol, sizeof vol) &&
            GetDiskFreeSpaceA(vol, &spc, &bps, &nfree, &ntotal) &&
            bps && MINE_AIO_ALIGN % bps) {
            fprintf(stderr, "[mine_aio] %s: sector size %lu does not divide %u\n", path,
                    (unsigned long)bps, MINE_AIO_ALIGN);
            CloseHandle(a->h); return -1;
        }
    }
    LARGE_INTEGER sz;
    if (!GetFileSizeEx(a->h, &sz)) { CloseHandle(a->h); return -1; }
    a->file_size = (uint64_t)sz.QuadPart;
    /* A completed read whose ReadFile returned TRUE still posts to the port: keep it that way,
     * so the reaper is the one place that finishes requests. */
    a->iocp = CreateIoCompletionPort(a->h, NULL, 0, 1);
    if (!a->iocp) { CloseHandle(a->h); return -1; }
    a->thread = CreateThread(NULL, 0, mine_aio__reaper, a, 0, NULL);
    if (!a->thread) { CloseHandle(a->iocp); CloseHandle(a->h); return -1; }
    SetThreadPriority(a->thread, THREAD_PRIORITY_ABOVE_NORMAL);
    return 0;
}

void mine_aio_close(MineAio *a) {
    if (!a->thread) return;
    /* Drain what is in flight: the buffers belong to the callers. */
    AcquireSRWLockExclusive(&a->lock);
    while (a->inflight > 0) SleepConditionVariableSRW(&a->cv, &a->lock, INFINITE, 0);
    ReleaseSRWLockExclusive(&a->lock);
    PostQueuedCompletionStatus(a->iocp, 0, MINE_AIO_STOP_KEY, NULL);
    WaitForSingleObject(a->thread, INFINITE);
    CloseHandle(a->thread); CloseHandle(a->iocp); CloseHandle(a->h);
    a->thread = a->iocp = a->h = NULL;
}

int mine_aio_submit(MineAio *a, MineAioReq *r) {
    const int misaligned = a->unbuffered &&
        ((r->off | r->len | (uint64_t)(uintptr_t)r->dst) & (MINE_AIO_ALIGN - 1));
    if (misaligned || r->len == 0 || r->off >= a->file_size) {
        r->got = 0; r->err = ERROR_INVALID_PARAMETER; r->state = MINE_AIO_ERROR;
        return -1;
    }
    memset(&r->ov, 0, sizeof r->ov);
    r->ov.Offset = (DWORD)(r->off & 0xFFFFFFFFu);
    r->ov.OffsetHigh = (DWORD)(r->off >> 32);
    r->got = 0; r->err = 0;
    r->state = MINE_AIO_PENDING;
    AcquireSRWLockExclusive(&a->lock);
    mine_aio__tick_locked(a);
    InterlockedIncrement(&a->inflight);
    ReleaseSRWLockExclusive(&a->lock);
    if (!ReadFile(a->h, r->dst, r->len, NULL, &r->ov)) {
        DWORD e = GetLastError();
        if (e != ERROR_IO_PENDING) {          /* failed synchronously: nothing is posted */
            mine_aio__finish(a, r, 0, e == ERROR_HANDLE_EOF ? 0 : e);
            return r->state == MINE_AIO_ERROR ? -1 : 0;
        }
    }
    return 0;
}

int mine_aio_wait(MineAio *a, MineAioReq *r) {
    if (r->state == MINE_AIO_PENDING) {
        AcquireSRWLockExclusive(&a->lock);
        while (r->state == MINE_AIO_PENDING) SleepConditionVariableSRW(&a->cv, &a->lock, INFINITE, 0);
        ReleaseSRWLockExclusive(&a->lock);
    }
    if (r->state != MINE_AIO_DONE) return -1;
    const uint64_t want = r->off + r->len <= a->file_size ? r->len : a->file_size - r->off;
    return r->got >= want ? 0 : -1;
}

#else /* ------------------------------------------------------- POSIX: reader-thread pool */

#include <errno.h>
#include <fcntl.h>
#include <stdlib.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>
#if defined(__linux__) && !defined(O_DIRECT)
#error "define _GNU_SOURCE before the first include: without it O_DIRECT is missing and every read is cached"
#endif

void *mine_aio_alloc(size_t n) {
    void *p = NULL;
    if (!n || posix_memalign(&p, MINE_AIO_ALIGN, n)) return NULL;
    memset(p, 0, n);
    return p;
}
void mine_aio_free(void *p) { free(p); }

static uint64_t mine_aio__ns(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (uint64_t)t.tv_sec * 1000000000ull + (uint64_t)t.tv_nsec;
}

/* Lock held: account the time since the last change at the current depth, before it changes. */
static void mine_aio__tick_locked(MineAio *a) {
    const uint64_t now = mine_aio__ns();
    if (a->inflight > 0 && a->t_last) {
        a->busy_ns += now - a->t_last;
        a->depth_ns += (now - a->t_last) * (uint64_t)a->inflight;
    }
    a->t_last = now;
}

/* Read r fully (or up to the end of the file). Returns 0 or an errno. */
static int mine_aio__read(MineAio *a, MineAioReq *r) {
    uint32_t got = 0;
    while (got < r->len) {
        ssize_t n = pread(a->fd, (char *)r->dst + got, r->len - got, (off_t)(r->off + got));
        if (n < 0 && errno == EINTR) continue;
        if (n < 0) { r->got = got; return errno ? errno : EIO; }
        if (n == 0) break;                         /* end of file */
        got += (uint32_t)n;
        /* the file ends inside a block: asking again from there is an unaligned O_DIRECT read, which some
         * file systems refuse (EINVAL) instead of answering 0 */
        if (r->off + got >= a->file_size) break;
    }
    r->got = got;
    return 0;
}

static void *mine_aio__reader(void *arg) {
    MineAio *a = (MineAio *)arg;
    pthread_mutex_lock(&a->mu);
    for (;;) {
        while (!a->qhead && !a->stop) pthread_cond_wait(&a->cv_work, &a->mu);
        if (!a->qhead) break;                      /* stop, and nothing left to read */
        MineAioReq *r = a->qhead;
        a->qhead = r->next;
        if (!a->qhead) a->qtail = NULL;
        pthread_mutex_unlock(&a->mu);
        const int e = mine_aio__read(a, r);
        pthread_mutex_lock(&a->mu);
        /* State and inflight change under the lock waiters test them under (no lost wake-up). */
        mine_aio__tick_locked(a);
        r->err = (uint32_t)e;
        r->state = e ? MINE_AIO_ERROR : MINE_AIO_DONE;
        a->n_reads++; a->n_bytes += r->got; if (e) a->n_errors++;
        a->inflight--;
        pthread_cond_broadcast(&a->cv_done);
    }
    pthread_mutex_unlock(&a->mu);
    return NULL;
}

int mine_aio_open(MineAio *a, const char *path) {
    memset(a, 0, sizeof *a);
    a->fd = -1;
#ifdef O_DIRECT
    a->fd = open(path, O_RDONLY | O_DIRECT);
    a->unbuffered = a->fd >= 0;
    if (a->fd < 0 && errno == EINVAL)
        fprintf(stderr, "[mine_aio] %s: O_DIRECT refused by the file system; using the file cache\n", path);
#endif
    if (a->fd < 0) a->fd = open(path, O_RDONLY);
    if (a->fd < 0) return -1;
#if defined(__APPLE__)
    /* macOS has no O_DIRECT: F_NOCACHE keeps reads out of the unified buffer cache, F_RDAHEAD 0 stops the
     * kernel reading ahead of expert-sized random reads. Neither needs alignment, so unbuffered stays 0
     * and submit does not insist on it. */
    fcntl(a->fd, F_NOCACHE, 1);
    fcntl(a->fd, F_RDAHEAD, 0);
#endif
    struct stat st;
    if (fstat(a->fd, &st)) { close(a->fd); a->fd = -1; return -1; }
    a->file_size = (uint64_t)st.st_size;
    const char *e = getenv("MINE_AIO_THREADS");
    a->nthreads = e && atoi(e) > 0 ? atoi(e) : 16;
    if (a->nthreads > 256) a->nthreads = 256;
    pthread_mutex_init(&a->mu, NULL);
    pthread_cond_init(&a->cv_work, NULL);
    pthread_cond_init(&a->cv_done, NULL);
    pthread_t *th = (pthread_t *)calloc((size_t)a->nthreads, sizeof *th);
    if (!th) { close(a->fd); a->fd = -1; return -1; }
    int n = 0;
    for (; n < a->nthreads; n++)
        if (pthread_create(&th[n], NULL, mine_aio__reader, a)) break;
    if (n == 0) { free(th); close(a->fd); a->fd = -1; return -1; }
    a->nthreads = n;
    a->threads = th;
    return 0;
}

void mine_aio_close(MineAio *a) {
    if (a->fd < 0) return;
    pthread_mutex_lock(&a->mu);
    while (a->inflight > 0) pthread_cond_wait(&a->cv_done, &a->mu);   /* the buffers belong to callers */
    a->stop = 1;
    pthread_cond_broadcast(&a->cv_work);
    pthread_mutex_unlock(&a->mu);
    pthread_t *th = (pthread_t *)a->threads;
    for (int i = 0; i < a->nthreads; i++) pthread_join(th[i], NULL);
    free(th);
    a->threads = NULL;
    pthread_cond_destroy(&a->cv_work);
    pthread_cond_destroy(&a->cv_done);
    pthread_mutex_destroy(&a->mu);
    close(a->fd);
    a->fd = -1;
}

int mine_aio_submit(MineAio *a, MineAioReq *r) {
    const int misaligned = a->unbuffered &&
        ((r->off | r->len | (uint64_t)(uintptr_t)r->dst) & (MINE_AIO_ALIGN - 1));
    if (misaligned || r->len == 0 || r->off >= a->file_size) {
        r->got = 0; r->err = EINVAL; r->state = MINE_AIO_ERROR;
        return -1;
    }
    r->got = 0; r->err = 0; r->next = NULL;
    r->state = MINE_AIO_PENDING;
    pthread_mutex_lock(&a->mu);
    mine_aio__tick_locked(a);
    a->inflight++;
    if (a->qtail) a->qtail->next = r; else a->qhead = r;
    a->qtail = r;
    pthread_cond_signal(&a->cv_work);
    pthread_mutex_unlock(&a->mu);
    return 0;
}

int mine_aio_wait(MineAio *a, MineAioReq *r) {
    if (r->state == MINE_AIO_PENDING) {
        pthread_mutex_lock(&a->mu);
        while (r->state == MINE_AIO_PENDING) pthread_cond_wait(&a->cv_done, &a->mu);
        pthread_mutex_unlock(&a->mu);
    }
    if (r->state != MINE_AIO_DONE) return -1;
    const uint64_t want = r->off + r->len <= a->file_size ? r->len : a->file_size - r->off;
    return r->got >= want ? 0 : -1;
}

#endif /* _WIN32 */
#endif /* MINE_AIO_IMPLEMENTATION */
#endif /* MINE_AIO_H */
