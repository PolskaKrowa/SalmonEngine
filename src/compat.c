/*
 * compat.c — see include/compat.h.
 */

#ifndef _WIN32
#  define _POSIX_C_SOURCE 200112L   /* clock_gettime, nanosleep, posix_memalign */
#endif

#include "compat.h"
#include <stdio.h>    /* rename */
#include <stdlib.h>

#ifdef _WIN32
/* ══════════════════════════════════════════════════════════════
 *  Windows
 * ══════════════════════════════════════════════════════════════ */
#  ifndef _WIN32_WINNT
#    define _WIN32_WINNT 0x0601        /* Windows 7 */
#  endif
#  define WIN32_LEAN_AND_MEAN
#  include <windows.h>
#  include <process.h>
#  include <malloc.h>

/* _beginthreadex wants `unsigned (__stdcall *)(void *)`, whereas our
 * thread functions return `void *`.  A small heap-allocated trampoline
 * bridges the two and is freed by the new thread. */
typedef struct {
    salmon_thread_fn fn;
    void            *arg;
} Trampoline;

static unsigned __stdcall thread_trampoline(void *p) {
    Trampoline tr = *(Trampoline *)p;
    free(p);
    tr.fn(tr.arg);
    return 0;
}

int salmon_thread_create(salmon_thread_t *t, size_t stack_bytes,
                         salmon_thread_fn fn, void *arg) {
    Trampoline *tr = (Trampoline *)malloc(sizeof *tr);
    if (!tr) return -1;
    tr->fn  = fn;
    tr->arg = arg;

    /* With STACK_SIZE_PARAM_IS_A_RESERVATION the size argument is the
     * stack *reservation* in bytes (address space only; pages are committed
     * on demand).  A size of 0 means "use the default". */
    uintptr_t h = _beginthreadex(NULL, (unsigned)stack_bytes,
                                 thread_trampoline, tr,
                                 stack_bytes ? STACK_SIZE_PARAM_IS_A_RESERVATION : 0,
                                 NULL);
    if (h == 0) {
        free(tr);
        t->handle = NULL;
        return -1;
    }
    t->handle = (void *)h;
    return 0;
}

int salmon_thread_join(salmon_thread_t *t) {
    if (!t->handle) return -1;
    DWORD rc = WaitForSingleObject((HANDLE)t->handle, INFINITE);
    CloseHandle((HANDLE)t->handle);
    t->handle = NULL;
    return rc == WAIT_OBJECT_0 ? 0 : -1;
}

/* QueryPerformanceCounter is monotonic.  The counter is rebased to
 * process start so the millisecond value stays small: code elsewhere
 * stores it in 32-bit `long` on LLP64 targets in places, and an
 * uptime-based value would overflow that after ~25 days. */
static LARGE_INTEGER g_qpc_freq;
static LARGE_INTEGER g_qpc_base;

__attribute__((constructor))
static void time_init(void) {
    QueryPerformanceFrequency(&g_qpc_freq);
    QueryPerformanceCounter(&g_qpc_base);
}

int64_t salmon_now_ms(void) {
    LARGE_INTEGER now;
    QueryPerformanceCounter(&now);
    int64_t ticks = (int64_t)(now.QuadPart - g_qpc_base.QuadPart);
    int64_t freq  = (int64_t)g_qpc_freq.QuadPart;
    /* Split to avoid overflowing ticks * 1000. */
    return (ticks / freq) * 1000 + (ticks % freq) * 1000 / freq;
}

void salmon_sleep_ms(unsigned ms) { Sleep(ms); }

int salmon_rename_replace(const char *from, const char *to) {
    return MoveFileExA(from, to,
                       MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH) ? 0 : -1;
}

void *salmon_aligned_alloc(size_t align, size_t size) {
    return _aligned_malloc(size, align);
}

void salmon_aligned_free(void *p) { _aligned_free(p); }

#else
/* ══════════════════════════════════════════════════════════════
 *  POSIX
 * ══════════════════════════════════════════════════════════════ */
#  include <time.h>
#  include <errno.h>

int salmon_thread_create(salmon_thread_t *t, size_t stack_bytes,
                         salmon_thread_fn fn, void *arg) {
    pthread_attr_t  attr;
    pthread_attr_t *pattr = NULL;

    if (stack_bytes && pthread_attr_init(&attr) == 0) {
        /* If the size is rejected we fall back to the default stack. */
        if (pthread_attr_setstacksize(&attr, stack_bytes) == 0)
            pattr = &attr;
    }
    int rc = pthread_create(&t->handle, pattr, fn, arg);
    if (pattr) pthread_attr_destroy(pattr);
    return rc;
}

int salmon_thread_join(salmon_thread_t *t) {
    return pthread_join(t->handle, NULL);
}

int64_t salmon_now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (int64_t)ts.tv_sec * 1000 + ts.tv_nsec / 1000000;
}

int salmon_rename_replace(const char *from, const char *to) {
    return rename(from, to);
}

void salmon_sleep_ms(unsigned ms) {
    struct timespec req;
    req.tv_sec  = (time_t)(ms / 1000);
    req.tv_nsec = (long)(ms % 1000) * 1000000L;
    while (nanosleep(&req, &req) == -1 && errno == EINTR) { /* resume */ }
}

void *salmon_aligned_alloc(size_t align, size_t size) {
    void *p = NULL;
    if (posix_memalign(&p, align, size) != 0) return NULL;
    return p;
}

void salmon_aligned_free(void *p) { free(p); }

#endif
