/* zmqdecl.h — minimal declarations for the libzmq 4.x C ABI.
 *
 * The sandbox/user machines have libzmq's runtime (libzmq.so.5) but not
 * its dev headers, so we declare just the surface SalmonBot needs.
 * Constant values cross-checked against libzmq's include/zmq.h (stable
 * since 4.0): ROUTER=6, DEALER=5, DONTWAIT=1, SNDMORE=2, ROUTING_ID=5
 * (a.k.a. ZMQ_IDENTITY), RCVMORE=13, EVENTS=15, LINGER=17, ...
 *
 * If your machine has zmq.h, defining SALMONBOT_USE_SYSTEM_ZMQ_H makes
 * this file include it instead.
 */
#ifndef SALMONBOT_ZMQDECL_H
#define SALMONBOT_ZMQDECL_H

#ifdef SALMONBOT_USE_SYSTEM_ZMQ_H
#  include <zmq.h>
#else

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/* socket types */
#define ZMQ_PAIR   0
#define ZMQ_PUB    1
#define ZMQ_SUB    2
#define ZMQ_REQ    3
#define ZMQ_REP    4
#define ZMQ_DEALER 5
#define ZMQ_ROUTER 6
#define ZMQ_PULL   7
#define ZMQ_PUSH   8
#define ZMQ_XPUB   9
#define ZMQ_XSUB   10

/* send/recv flags */
#define ZMQ_DONTWAIT 1
#define ZMQ_SNDMORE  2

/* socket options */
#define ZMQ_ROUTING_ID      5   /* ZMQ_IDENTITY in libzmq 4.x */
#define ZMQ_RCVMORE         13
#define ZMQ_EVENTS          15
#define ZMQ_LINGER          17
#define ZMQ_RECONNECT_IVL   18
#define ZMQ_RECONNECT_IVL_MAX 21
#define ZMQ_MAXMSGSIZE      22
#define ZMQ_SNDHWM          23
#define ZMQ_RCVHWM          24

/* poll flags */
#define ZMQ_POLLIN  1
#define ZMQ_POLLOUT 2
#define ZMQ_POLLERR 4

typedef struct zmq_pollitem_t {
    void *socket;
    int   fd;
    short events;
    short revents;
} zmq_pollitem_t;

void *zmq_ctx_new (void);
int   zmq_ctx_destroy (void *context_);
void *zmq_socket (void *context_, int type_);
int   zmq_close (void *s_);
int   zmq_bind (void *s_, const char *addr_);
int   zmq_connect (void *s_, const char *addr_);
int   zmq_send (void *s_, const void *buf_, size_t len_, int flags_);
int   zmq_recv (void *s_, void *buf_, size_t len_, int flags_);
int   zmq_setsockopt (void *s_, int option_, const void *optval_, size_t optvallen_);
int   zmq_getsockopt (void *s_, int option_, void *optval_, size_t *optvallen_);
int   zmq_poll (zmq_pollitem_t *items_, int nitems_, long timeout_);
int   zmq_errno (void);
const char *zmq_strerror (int errnum_);

#ifdef __cplusplus
}
#endif

#endif /* !SALMONBOT_USE_SYSTEM_ZMQ_H */
#endif /* SALMONBOT_ZMQDECL_H */
