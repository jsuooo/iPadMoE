#pragma once
#include <stddef.h>
#include <stdbool.h>
#ifdef __cplusplus
extern "C" {
#endif
typedef struct moe_engine moe_engine;
// Pieces are raw UTF-8 bytes, not necessarily complete code points. Return false to stop.
typedef bool (*moe_piece_callback)(const char *, size_t, void *);
moe_engine * moe_create(void);
void moe_destroy(moe_engine *);
void moe_unload(moe_engine *);
// cache_mib == 0 selects CPU-only diagnostic mode.
bool moe_load(moe_engine *, const char * path, int cache_mib, int context_tokens);
typedef enum {
    MOE_STOP_NONE, MOE_STOP_EOS, MOE_STOP_LIMIT, MOE_STOP_CANCELLED,
    MOE_STOP_CALLBACK, MOE_STOP_ERROR
} moe_stop_reason;
moe_stop_reason moe_last_stop_reason(moe_engine *);
int moe_context_rollovers(moe_engine *);
// max_tokens == 0 removes the output cap. Old generated context is replayed in a rolling window.
bool moe_generate(moe_engine *, const char * user, int max_tokens, moe_piece_callback, void *);
// Thread-safe; all other calls must be serialized per engine.
void moe_cancel(moe_engine *);
// Configured backend of the loaded context; not a live utilization measurement.
const char * moe_execution_backend(moe_engine *);
const char * moe_error(moe_engine *);
#ifdef __cplusplus
}
#endif
