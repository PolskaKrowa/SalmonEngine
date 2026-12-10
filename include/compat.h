/*
 * compat.h — thin portability layer for threads, timing, sleeping and
 *            aligned allocation.
 *
 * The engine only needs a handful of OS services, so rather than pulling
 * in a POSIX-threads emulation library on Windows (pthreads4w, winpthreads)
 * we wrap the few calls we use:
 *
 *   POSIX (Linux, macOS, BSD)  → pthreads, clock_gettime, nanosleep,
 *                                posix_memalign
 *   Windows (MinGW-w64)        → _beginthreadex, QueryPerformanceCounter,
 *                                Sleep, _aligned_malloc
 *
 * Native Win32 threads mean a Windows binary needs no extra DLL, and the
 * release build needs no third-party library at all.
 */
#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef _WIN32
#  include <string.h>
#  define strncasecmp _strnicmp
#  define strcasecmp  _stricmp
#else
#  include <pthread.h>
#  include <strings.h>   /* strncasecmp, strcasecmp */
#endif

/* ── Threads ─────────────────────────────────────────────── */

typedef void *(*salmon_thread_fn)(void *);

typedef struct {
#ifdef _WIN32
    void      *handle;   /* HANDLE returned by _beginthreadex */
#else
    pthread_t  handle;
#endif
} salmon_thread_t;

/* Start a thread running fn(arg) with a stack of `stack_bytes` bytes
 * (0 = platform default).  An explicit stack size matters: Windows gives
 * threads 1 MB by default and macOS gives secondary threads only 512 KB,
 * both far too small for deep alpha-beta recursion.
 * Returns 0 on success, non-zero on failure. */
int  salmon_thread_create(salmon_thread_t *t, size_t stack_bytes,
                          salmon_thread_fn fn, void *arg);

/* Wait for the thread to finish and release its resources.
 * Must be called exactly once for every successful create.
 * Returns 0 on success. */
int  salmon_thread_join(salmon_thread_t *t);

/* Stack size used for engine search threads. */
#define SALMON_SEARCH_STACK_BYTES ((size_t)16 * 1024 * 1024)

/* ── Time ────────────────────────────────────────────────── */

/* Monotonic milliseconds.  The epoch is arbitrary (process start on
 * Windows, system-defined on POSIX); only differences are meaningful. */
int64_t salmon_now_ms(void);

void    salmon_sleep_ms(unsigned ms);

/* ── Files ───────────────────────────────────────────────── */

/* Rename `from` to `to`, replacing `to` if it exists.  POSIX rename()
 * already does this atomically; Windows' rename() fails when the
 * destination exists, so there it uses MoveFileEx(MOVEFILE_REPLACE_EXISTING).
 * Returns 0 on success, non-zero on failure (errno / GetLastError set). */
int salmon_rename_replace(const char *from, const char *to);

/* ── Memory ──────────────────────────────────────────────── */

/* Allocate `size` bytes aligned to `align` (a power of two).  The memory
 * is NOT zeroed.  Returns NULL on failure.  Free with salmon_aligned_free. */
void *salmon_aligned_alloc(size_t align, size_t size);
void  salmon_aligned_free(void *p);
