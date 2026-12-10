/*
 * numa_utils.c — NUMA topology detection and thread pinning (Linux, Windows)
 *
 * OPT-SMP-3: NUMA-aware thread pinning + multi-threaded TT first-touch.
 *
 * On multi-socket systems, the OS scheduler may migrate search threads
 * across sockets, causing cross-socket TT probes (high latency) and
 * cache locality loss.  This module:
 *   1. Detects NUMA topology (/sys/devices/system/node/ on Linux,
 *      GetNumaHighestNodeNumber on Windows)
 *   2. Provides a function to bind the calling thread to a specific NUMA node
 *   3. Distributes threads across NUMA nodes proportionally
 *
 * On single-socket systems (the common case for consumer hardware),
 * all functions are no-ops — the OS scheduler does fine.
 *
 * Source: Stockfish `numa.h` (Daniel Infuehr); anemato.de/blog/nuca.
 */

#if defined(__linux__)
#  define _GNU_SOURCE
#endif
#include "numa_utils.h"
#include <stdio.h>
#include <string.h>
#include <stdlib.h>

#if defined(__linux__)
#  include <sched.h>
#elif defined(_WIN32)
#  ifndef _WIN32_WINNT
#    define _WIN32_WINNT 0x0601   /* GetNumaNodeProcessorMaskEx: Windows 7+ */
#  endif
#  define WIN32_LEAN_AND_MEAN
#  include <windows.h>
#endif

#if defined(__linux__)
/* ══════════════════════════════════════════════════════════════
 *  Linux: topology from /sys, binding with sched_setaffinity
 * ══════════════════════════════════════════════════════════════ */

/* Count the number of NUMA nodes by reading /sys/devices/system/node/online.
 * Returns 1 if NUMA is not available (single-socket).
 * The format is "0-3" or "0,2,4" etc. */
int numa_num_nodes(void) {
    FILE *f = fopen("/sys/devices/system/node/online", "r");
    if (!f) return 1;
    char buf[256];
    if (!fgets(buf, sizeof(buf), f)) { fclose(f); return 1; }
    fclose(f);

    /* Parse ranges like "0-3" or "0,2,4" or "0-1,3" */
    int max_node = 0;
    char *p = buf;
    while (*p) {
        if (*p >= '0' && *p <= '9') {
            long n = strtol(p, &p, 10);
            if (n > max_node) max_node = (int)n;
            if (*p == '-') {
                long end = strtol(p + 1, &p, 10);
                if (end > max_node) max_node = (int)end;
            }
        } else {
            p++;
        }
    }
    return max_node + 1;
}

/* Read the CPU list for a NUMA node from
 * /sys/devices/system/node/nodeN/cpulist into `mask`.
 * Returns the number of CPUs in the set, or 0 on failure. */
static int numa_node_cpus(int node, cpu_set_t *mask) {
    CPU_ZERO(mask);
    char path[128];
    snprintf(path, sizeof(path), "/sys/devices/system/node/node%d/cpulist", node);
    FILE *f = fopen(path, "r");
    if (!f) return 0;
    char buf[512];
    if (!fgets(buf, sizeof(buf), f)) { fclose(f); return 0; }
    fclose(f);

    int count = 0;
    char *p = buf;
    while (*p) {
        if (*p < '0' || *p > '9') { p++; continue; }
        long a = strtol(p, &p, 10);
        long b = a;
        if (*p == '-') b = strtol(p + 1, &p, 10);
        for (long c = a; c <= b; c++) {
            if (c >= 0 && c < CPU_SETSIZE) {
                CPU_SET((int)c, mask);
                count++;
            }
        }
        if (*p == ',') p++;
    }
    return count;
}

/* Bind the calling thread to NUMA node `node`.
 * Returns 0 on success, -1 on failure. */
int numa_bind_to_node(int node) {
    cpu_set_t mask;
    if (numa_node_cpus(node, &mask) <= 0) return -1;
    return sched_setaffinity(0, sizeof(mask), &mask) == 0 ? 0 : -1;
}

#elif defined(_WIN32)
/* ══════════════════════════════════════════════════════════════
 *  Windows: topology and binding via the NUMA / processor-group API
 * ══════════════════════════════════════════════════════════════ */

int numa_num_nodes(void) {
    ULONG highest = 0;
    if (!GetNumaHighestNodeNumber(&highest)) return 1;
    return (int)highest + 1;
}

/* Bind the calling thread to every logical processor of NUMA node `node`.
 * A node's processors always live inside a single processor group, so a
 * GROUP_AFFINITY is sufficient (and, unlike SetThreadAffinityMask, it also
 * works on machines with more than 64 logical processors).
 * Returns 0 on success, -1 on failure. */
int numa_bind_to_node(int node) {
    GROUP_AFFINITY ga;
    memset(&ga, 0, sizeof(ga));
    if (!GetNumaNodeProcessorMaskEx((USHORT)node, &ga) || ga.Mask == 0)
        return -1;
    return SetThreadGroupAffinity(GetCurrentThread(), &ga, NULL) ? 0 : -1;
}

#else
/* ══════════════════════════════════════════════════════════════
 *  Other platforms (macOS, BSD, …): no NUMA support — single node,
 *  binding is a no-op that reports failure.
 * ══════════════════════════════════════════════════════════════ */

int numa_num_nodes(void) { return 1; }
int numa_bind_to_node(int node) { (void)node; return -1; }

#endif

/* ──────────────────────────────────────────────
 *  Thread distribution
 * ────────────────────────────────────────────── */

/* Distribute `nthreads` threads across `nnodes` NUMA nodes.
 * Returns the NUMA node index for thread `thread_idx`.
 *
 * Simple round-robin distribution.  A more sophisticated version
 * would read node sizes (cores per node) and distribute proportionally,
 * but round-robin works well for the common case of equal-size nodes.
 *
 * Source: SF `distribute_threads_among_numa_nodes` (numa.h:793-830)
 * uses a greedy fill-ratio approach; this is a simplified version. */
int numa_distribute_thread(int thread_idx, int nthreads, int nnodes) {
    if (nnodes <= 1) return 0;
    return thread_idx % nnodes;
}

/* ──────────────────────────────────────────────
 *  First-touch TT initialization
 * ────────────────────────────────────────────── */

/* OPT-SMP-3b: Multi-threaded TT first-touch.
 *
 * On NUMA systems, the Linux default memory policy is "first-touch":
 * a page is allocated on the NUMA node of the CPU that first writes
 * to it.  If the main thread does calloc()/memset() of the TT, ALL
 * pages land on socket 0 — every probe from socket 1 crosses the
 * interconnect (high latency).
 *
 * The fix: each worker thread touches (writes to) its own slice of
 * the TT, so pages are distributed across nodes.
 *
 * This function is called by each worker thread at search startup.
 * `thread_idx` is the thread's index (0..nthreads-1).
 * `nthreads` is the total number of threads.
 * `tt_base` is the base pointer of the TT array.
 * `tt_entries` is the total number of TT entries.
 * `entry_size` is sizeof(TTEntry).
 *
 * Each thread touches one byte per cache line (64 bytes) in its slice.
 * The writes force page faults on the thread's local NUMA node.
 */
void numa_first_touch_tt(int thread_idx, int nthreads,
                          void *tt_base, size_t tt_entries,
                          size_t entry_size) {
    if (nthreads <= 1 || !tt_base || tt_entries == 0) return;

    /* Each thread touches a contiguous slice.
     * Thread 0 touches [0, stride), thread 1 touches [stride, 2*stride), etc. */
    size_t stride = tt_entries / nthreads;
    size_t start  = stride * thread_idx;
    size_t end    = (thread_idx + 1 == nthreads) ? tt_entries : start + stride;

    /* Touch one byte per cache line (64 bytes) to fault in every page.
     * We write 0 to the flag byte (offset 0 in TTEntry for simplicity —
     * the actual flag field doesn't matter, we just need to write). */
    char *base = (char *)tt_base;
    size_t cache_line_entries = 64 / entry_size;
    if (cache_line_entries < 1) cache_line_entries = 1;

    for (size_t i = start; i < end; i += cache_line_entries) {
        /* Write to the first byte of this entry to force a page fault. */
        base[i * entry_size] = 0;
    }
}
