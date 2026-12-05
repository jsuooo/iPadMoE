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
bool moe_generate(moe_engine *, const char * user, int max_tokens, moe_piece_callback, void *);
// Thread-safe; all other calls must be serialized per engine.
void moe_cancel(moe_engine *);
const char * moe_error(moe_engine *);
#ifdef __cplusplus
}
#endif
