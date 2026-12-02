/* disk_bw: multi-threaded O_DIRECT bandwidth benchmark (first prototype of the restore engine's I/O path).
 *
 *   disk_bw <file> <seqread|randread|seqwrite> <block_bytes> <threads> <file_bytes> <seconds>
 *
 * Each thread owns a contiguous region of the file. Reads run for <seconds> (sequential within the region, or
 * random aligned blocks within it); the write mode fills the whole file once and includes the final fsync.
 * Prints one CSV line: mode,block,threads,bytes,seconds,MB_per_s,errors
 * Build: gcc -O2 -Wall -pthread -o disk_bw disk_bw.c
 */
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

enum { SEQREAD, RANDREAD, SEQWRITE };

typedef struct {
    int fd, mode, tid, err;
    size_t block, region_off, region_len;
    double seconds, elapsed;
    uint64_t bytes;
} targ_t;

static pthread_barrier_t barrier;

static double now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec + 1e-9 * (double)t.tv_nsec;
}

static uint64_t xorshift(uint64_t *s) {
    uint64_t x = *s;
    x ^= x << 13; x ^= x >> 7; x ^= x << 17;
    return *s = x;
}

static void *worker(void *p) {
    targ_t *a = (targ_t *)p;
    void *buf;
    if (posix_memalign(&buf, 4096, a->block)) { a->err = ENOMEM; pthread_barrier_wait(&barrier); return NULL; }
    memset(buf, 0xA5, a->block);
    uint64_t seed = 88172645463325252ULL + 7919ULL * (uint64_t)(a->tid + 1);
    size_t nblk = a->region_len / a->block, i = 0;
    pthread_barrier_wait(&barrier);
    double t0 = now(), tend = t0 + a->seconds;
    for (;;) {
        off_t off;
        ssize_t r;
        if (a->mode == SEQWRITE) {
            if (i >= nblk) break;
            off = (off_t)(a->region_off + i * a->block);
            r = pwrite(a->fd, buf, a->block, off);
        } else {
            if (now() >= tend) break;
            size_t idx = (a->mode == SEQREAD) ? (i % nblk) : (size_t)(xorshift(&seed) % nblk);
            off = (off_t)(a->region_off + idx * a->block);
            r = pread(a->fd, buf, a->block, off);
        }
        if (r != (ssize_t)a->block) { a->err = errno ? errno : -1; break; }
        a->bytes += a->block;
        i++;
    }
    a->elapsed = now() - t0;
    free(buf);
    return NULL;
}

int main(int argc, char **argv) {
    if (argc != 7) { fprintf(stderr, "usage: %s file seqread|randread|seqwrite block threads file_bytes seconds\n", argv[0]); return 2; }
    const char *path = argv[1], *ms = argv[2];
    int mode = !strcmp(ms, "seqread") ? SEQREAD : !strcmp(ms, "randread") ? RANDREAD : !strcmp(ms, "seqwrite") ? SEQWRITE : -1;
    size_t block = strtoull(argv[3], NULL, 10), file_bytes = strtoull(argv[5], NULL, 10);
    int nthreads = atoi(argv[4]);
    double seconds = atof(argv[6]);
    if (mode < 0 || block % 4096 || nthreads < 1 || file_bytes < block * (size_t)nthreads) { fprintf(stderr, "bad arguments\n"); return 2; }
    size_t region = (file_bytes / nthreads / block) * block;  /* aligned, equal regions */
    int flags = (mode == SEQWRITE) ? (O_WRONLY | O_CREAT | O_DIRECT) : (O_RDONLY | O_DIRECT);
    int fd = open(path, flags, 0644);
    if (fd < 0) { perror("open"); return 1; }
    if (mode == SEQWRITE && ftruncate(fd, (off_t)(region * nthreads)) != 0) { perror("ftruncate"); return 1; }
    targ_t *args = calloc((size_t)nthreads, sizeof(targ_t));
    pthread_t *th = calloc((size_t)nthreads, sizeof(pthread_t));
    pthread_barrier_init(&barrier, NULL, (unsigned)nthreads);
    for (int t = 0; t < nthreads; t++) {
        args[t] = (targ_t){.fd = fd, .mode = mode, .tid = t, .block = block, .region_off = region * (size_t)t,
                           .region_len = region, .seconds = seconds};
        pthread_create(&th[t], NULL, worker, &args[t]);
    }
    uint64_t bytes = 0; double elapsed = 0; int errs = 0;
    for (int t = 0; t < nthreads; t++) {
        pthread_join(th[t], NULL);
        bytes += args[t].bytes; errs += args[t].err != 0;
        if (args[t].elapsed > elapsed) elapsed = args[t].elapsed;
    }
    if (mode == SEQWRITE) { double f0 = now(); fsync(fd); elapsed += now() - f0; }
    close(fd);
    printf("%s,%zu,%d,%llu,%.4f,%.1f,%d\n", ms, block, nthreads, (unsigned long long)bytes, elapsed,
           elapsed > 0 ? (double)bytes / elapsed / 1e6 : 0.0, errs);
    free(args); free(th);
    return errs ? 1 : 0;
}
