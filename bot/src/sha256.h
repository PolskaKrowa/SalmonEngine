/* sha256.h — minimal self-contained SHA-256 (FIPS 180-4).
 *
 * Used only for the SalmonNet shared-key proofs: both sides hash
 * key|node_id|nonce, so the key itself never crosses the wire.  No
 * external dependency, no streaming API — one buffer in, one digest out.
 */
#ifndef SALMONBOT_SHA256_H
#define SALMONBOT_SHA256_H

#include <stddef.h>
#include <stdint.h>

void sha256(const void *data, size_t len, uint8_t out[32]);
/* lowercase hex digest of s (NUL-terminated input) into out (>=65 bytes) */
void sha256_hex(const char *s, char *out, size_t cap);

#endif /* SALMONBOT_SHA256_H */
