/* test_aio_posix.c: checks the POSIX reader pool in mine_aio.h.
 * Build and run (Linux/macOS):  cc -O2 -pthread test_aio_posix.c -o t && ./t /path/on/real/disk/aio_test.bin
 * Writes a 64 MB file of known bytes (and a partial last block), issues 2048 random aligned reads with up to 64 in flight
 * from 4 submitting threads, and checks every byte. Deletes the file at the end. */
#ifndef _GNU_SOURCE
#define _GNU_SOURCE   /* O_DIRECT, as qwen36.c has it */
#endif
#define MINE_AIO_IMPLEMENTATION
#include "../src/mine_aio.h"
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define FILE_MB 64
#define TAIL 1234            /* the file ends inside a block, as a GGUF does */
#define READS_PER_THREAD 512
#define INFLIGHT 16
#define NSUB 4

static MineAio A;
static const char *PATH;
static int failures;
static pthread_mutex_t fmu = PTHREAD_MUTEX_INITIALIZER;

static unsigned char byte_at(uint64_t off) { return (unsigned char)((off * 2654435761u) >> 13); }

static void *submitter(void *arg) {
    unsigned seed = (unsigned)(uintptr_t)arg * 7919u + 1;
    MineAioReq req[INFLIGHT];
    void *buf[INFLIGHT];
    const uint32_t maxlen = 1u << 20;
    for (int i = 0; i < INFLIGHT; i++) { buf[i] = mine_aio_alloc(maxlen); memset(&req[i], 0, sizeof req[i]); }
    int bad = 0;
    for (int done = 0; done < READS_PER_THREAD; done += INFLIGHT) {
        for (int i = 0; i < INFLIGHT; i++) {
            seed = seed * 1103515245u + 12345u;
            uint64_t blocks = (uint64_t)FILE_MB * 1048576 / MINE_AIO_ALIGN + 1;
            uint64_t b = i == 0 ? blocks - 1 - (seed >> 4) % 8 : (seed >> 4) % blocks;   /* one of 16 meets the end */
            uint32_t nb = 1 + (seed >> 20) % (maxlen / MINE_AIO_ALIGN);
            req[i].off = b * MINE_AIO_ALIGN;
            req[i].len = nb * MINE_AIO_ALIGN;     /* may run past the end: tests the short read */
            req[i].dst = buf[i];
            if (mine_aio_submit(&A, &req[i])) bad++;
        }
        for (int i = 0; i < INFLIGHT; i++) {
            if (mine_aio_wait(&A, &req[i])) { bad++; continue; }
            const unsigned char *p = (const unsigned char *)buf[i];
            for (uint32_t k = 0; k < req[i].got; k++)
                if (p[k] != byte_at(req[i].off + k)) { bad++; break; }
        }
    }
    for (int i = 0; i < INFLIGHT; i++) mine_aio_free(buf[i]);
    pthread_mutex_lock(&fmu); failures += bad; pthread_mutex_unlock(&fmu);
    return NULL;
}

int main(int argc, char **argv) {
    PATH = argc > 1 ? argv[1] : "aio_test.bin";
    FILE *f = fopen(PATH, "wb");
    if (!f) { perror("create"); return 2; }
    unsigned char *chunk = malloc(1 << 20);
    for (uint64_t mb = 0; mb < FILE_MB; mb++) {
        for (uint32_t k = 0; k < (1u << 20); k++) chunk[k] = byte_at(mb * 1048576 + k);
        fwrite(chunk, 1, 1 << 20, f);
    }
    for (uint32_t k = 0; k < TAIL; k++) chunk[k] = byte_at((uint64_t)FILE_MB * 1048576 + k);
    fwrite(chunk, 1, TAIL, f);
    fclose(f); free(chunk);

    if (mine_aio_open(&A, PATH)) { fprintf(stderr, "open failed\n"); remove(PATH); return 2; }
    printf("unbuffered=%d threads=%d size=%llu\n", A.unbuffered, A.nthreads, (unsigned long long)A.file_size);
    MineAioReq bad = { .off = 1, .len = MINE_AIO_ALIGN, .dst = NULL };
    int misaligned_rejected = !A.unbuffered || mine_aio_submit(&A, &bad) == -1;
    pthread_t th[NSUB];
    for (int i = 0; i < NSUB; i++) pthread_create(&th[i], NULL, submitter, (void *)(uintptr_t)i);
    for (int i = 0; i < NSUB; i++) pthread_join(th[i], NULL);
    printf("reads=%llu bytes=%llu errors=%llu mean_depth=%.2f\n", (unsigned long long)A.n_reads,
           (unsigned long long)A.n_bytes, (unsigned long long)A.n_errors,
           A.busy_ns ? (double)A.depth_ns / (double)A.busy_ns : 0.0);
    mine_aio_close(&A);
    remove(PATH);
    const int ok = failures == 0 && misaligned_rejected && A.n_reads == (uint64_t)NSUB * READS_PER_THREAD;
    printf("%s (failures=%d, misaligned_rejected=%d)\n", ok ? "PASS" : "FAIL", failures, misaligned_rejected);
    return ok ? 0 : 1;
}
