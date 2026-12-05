#include "MoEEngine.h"
#include "llama.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "gguf.h"
#include <algorithm>
#include <atomic>
#include <climits>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

struct moe_engine {
    llama_model * model = nullptr;
    llama_context * ctx = nullptr;
    std::atomic<bool> cancel{false};
    std::string error;
    void unload() {
        if (ctx) llama_free(ctx);
        if (model) llama_model_free(model);
        ctx = nullptr; model = nullptr;
    }
    ~moe_engine() { unload(); }
};
static bool aborted(void * p) { return static_cast<moe_engine *>(p)->cancel.load(); }
static bool loading(float, void * p) { return !aborted(p); }
extern "C" {
moe_engine * moe_create() {
    static std::once_flag init;
    std::call_once(init, [] { llama_backend_init(); });
    return new moe_engine;
}
void moe_destroy(moe_engine * e) { delete e; }
void moe_unload(moe_engine * e) { e->unload(); }
void moe_cancel(moe_engine * e) { e->cancel.store(true); }
const char * moe_error(moe_engine * e) { return e->error.c_str(); }
bool moe_load(moe_engine * e, const char * path, int cache_mib, int context_tokens) {
    e->error.clear(); e->cancel.store(false); e->unload();
    try {
        if (!path || cache_mib < 0 || cache_mib > 2048 || context_tokens < 256 || context_tokens > 4096)
            throw std::runtime_error("Invalid memory/context settings");
        // Only one-file GGUF is accepted, so Files permissions cover all weights.
        gguf_init_params gp{}; gp.no_alloc = true;
        auto * meta = gguf_init_from_file(path, gp);
        if (!meta) throw std::runtime_error("Invalid or unreadable GGUF");
        auto split = gguf_find_key(meta, "split.count");
        bool invalid_split = split >= 0 && gguf_get_kv_type(meta, split) != GGUF_TYPE_UINT16;
        bool multipart = !invalid_split && split >= 0 && gguf_get_val_u16(meta, split) > 1;
        gguf_free(meta);
        if (invalid_split) throw std::runtime_error("Invalid GGUF split metadata");
        if (multipart) throw std::runtime_error("Merge split GGUF shards on a computer before opening");
        if (cache_mib && !ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU) &&
            !ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_IGPU))
            throw std::runtime_error("Expert cache needs Metal GPU; use CPU diagnostic mode");
        // Keep ALL source weights file-backed. Assign layers to Metal for its expert cache.
        static llama_model_tensor_buft_override overrides[] = {
            {".*", ggml_backend_cpu_buffer_type()}, {nullptr, nullptr}
        };
        auto mp = llama_model_default_params();
        mp.load_mode = LLAMA_LOAD_MODE_MMAP;
        mp.lazy_mode = LLAMA_LAZY_MODE_ON; // n-gram lookup rows stay on demand
        mp.n_gpu_layers = cache_mib ? -1 : 0;
        mp.use_extra_bufts = false; // no full-model repacking
        mp.tensor_buft_overrides = overrides;
        mp.progress_callback = loading; mp.progress_callback_user_data = e;
        e->model = llama_model_load_from_file(path, mp);
        if (!e->model) throw std::runtime_error("Model load failed (unsupported GGUF, memory, or cancelled); see device log");
        auto cp = llama_context_default_params();
        cp.n_ctx = context_tokens;
        cp.n_batch = 32; cp.n_ubatch = 32;
        cp.n_threads = std::max(1u, std::min(4u, std::thread::hardware_concurrency()));
        cp.n_threads_batch = cp.n_threads;
        cp.moe_cache_size = size_t(cache_mib) * 1024 * 1024;
        cp.moe_cache_cpu_share = 0;
        cp.offload_kqv = cache_mib > 0; cp.op_offload = cache_mib > 0;
        cp.abort_callback = aborted; cp.abort_callback_data = e;
        e->ctx = llama_init_from_model(e->model, cp);
        if (!e->ctx) throw std::runtime_error("Context/cache allocation failed; reduce cache or context");
        return true;
    } catch (const std::exception & x) { e->error = x.what(); e->unload(); return false; }
}
bool moe_generate(moe_engine * e, const char * user, int max_tokens, moe_piece_callback cb, void * opaque) {
    e->error.clear(); e->cancel.store(false);
    try {
        if (!e->ctx || !user || !cb || max_tokens < 1 || max_tokens > 2048)
            throw std::runtime_error("Load a model and supply a valid prompt/token limit");
        // Independent turns avoid stale hybrid/recurrent state and unbounded KV growth.
        llama_memory_clear(llama_get_memory(e->ctx), true);
        auto * vocab = llama_model_get_vocab(e->model);
        llama_chat_message msg{"user", user};
        const char * tmpl = llama_model_chat_template(e->model, nullptr);
        if (!tmpl) tmpl = "chatml";
        int n = llama_chat_apply_template(tmpl, &msg, 1, true, nullptr, 0);
        if (n <= 0) throw std::runtime_error("Unsupported chat template");
        std::vector<char> formatted(n + 1);
        llama_chat_apply_template(tmpl, &msg, 1, true, formatted.data(), int(formatted.size()));
        int nt = llama_tokenize(vocab, formatted.data(), n, nullptr, 0, true, true);
        if (nt >= 0 || nt == INT_MIN) throw std::runtime_error("Tokenization failed");
        std::vector<llama_token> tokens(-nt);
        nt = llama_tokenize(vocab, formatted.data(), n, tokens.data(), int(tokens.size()), true, true);
        if (nt < 1 || nt + max_tokens > int(llama_n_ctx(e->ctx)))
            throw std::runtime_error("Prompt plus output exceeds context; shorten prompt/output");
        for (int i = 0; i < nt; i += 32) {
            if (aborted(e)) return true;
            auto batch = llama_batch_get_one(tokens.data() + i, std::min(32, nt - i));
            int code = llama_decode(e->ctx, batch);
            if (code) { if (aborted(e)) return true; throw std::runtime_error("Prompt decode failed"); }
        }
        auto * sampler = llama_sampler_init_greedy();
        struct Cleanup { llama_sampler * s; ~Cleanup(){ llama_sampler_free(s); } } cleanup{sampler};
        for (int i = 0; i < max_tokens && !aborted(e); ++i) {
            auto token = llama_sampler_sample(sampler, e->ctx, -1);
            if (llama_vocab_is_eog(vocab, token)) break;
            char local[512];
            int len = llama_token_to_piece(vocab, token, local, sizeof(local), 0, false);
            std::vector<char> large;
            const char * ptr = local;
            if (len < 0) {
                large.resize(-len); ptr = large.data();
                len = llama_token_to_piece(vocab, token, large.data(), int(large.size()), 0, false);
            }
            if (len < 0) throw std::runtime_error("Token decode failed");
            if (!cb(ptr, size_t(len), opaque)) break;
            if (i + 1 < max_tokens) {
                auto batch = llama_batch_get_one(&token, 1);
                if (llama_decode(e->ctx, batch)) {
                    if (aborted(e)) return true;
                    throw std::runtime_error("Generation decode failed");
                }
            }
        }
        return true;
    } catch (const std::exception & x) { e->error = x.what(); return false; }
}
}
