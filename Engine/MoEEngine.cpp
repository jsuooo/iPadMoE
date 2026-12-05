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
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

struct moe_engine {
    llama_model * model = nullptr;
    llama_context * ctx = nullptr;
    std::atomic<bool> cancel{false};
    std::string error;
    std::string execution_backend = "No model loaded";
    moe_stop_reason stop_reason = MOE_STOP_NONE;
    int rollovers = 0;
    void unload() {
        if (ctx) llama_free(ctx);
        if (model) llama_model_free(model);
        ctx = nullptr; model = nullptr;
        execution_backend = "No model loaded";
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
const char * moe_execution_backend(moe_engine * e) { return e->execution_backend.c_str(); }
const char * moe_error(moe_engine * e) { return e->error.c_str(); }
moe_stop_reason moe_last_stop_reason(moe_engine * e) { return e->stop_reason; }
int moe_context_rollovers(moe_engine * e) { return e->rollovers; }
bool moe_load(moe_engine * e, const char * path, int cache_mib, int context_tokens) {
    e->error.clear(); e->cancel.store(false); e->unload();
    try {
        if (!path || cache_mib < 0 || cache_mib > 2048 || context_tokens < 256 || context_tokens > 4096)
            throw std::runtime_error("Invalid memory/context settings");
        // Validate every sibling before allocating a model or a GPU cache.
        // iOS callers must keep a security-scoped URL for the containing folder alive.
        gguf_init_params gp{}; gp.no_alloc = true;
        using metadata_ptr = std::unique_ptr<gguf_context, decltype(&gguf_free)>;
        metadata_ptr meta(gguf_init_from_file(path, gp), gguf_free);
        if (!meta) throw std::runtime_error("Invalid or unreadable GGUF");
        auto read_u16 = [](const gguf_context * m, const char * key) -> uint16_t {
            auto id = gguf_find_key(m, key);
            if (id < 0 || gguf_get_kv_type(m, id) != GGUF_TYPE_UINT16)
                throw std::runtime_error(std::string("Invalid GGUF split metadata: ") + key);
            return gguf_get_val_u16(m, id);
        };
        auto split = gguf_find_key(meta.get(), "split.count");
        if (split >= 0) {
            auto count = read_u16(meta.get(), "split.count");
            // The standard merge tool leaves split.count = 0 on a single-file GGUF.
            if (count > 1) {
                auto index = read_u16(meta.get(), "split.no");
                if (index != 0)
                    throw std::runtime_error("Select the model folder or the first shard (-00001-of-XXXXX.gguf)");
                std::vector<char> prefix(std::strlen(path) + 1);
                if (!llama_split_prefix(prefix.data(), prefix.size(), path, 0, count))
                    throw std::runtime_error("Split GGUF must keep its original name: model-00001-of-XXXXX.gguf");
                for (uint16_t i = 1; i < count; ++i) {
                    if (aborted(e)) throw std::runtime_error("Model load cancelled");
                    std::vector<char> sibling(std::strlen(path) + 1);
                    if (!llama_split_path(sibling.data(), sibling.size(), prefix.data(), i, count))
                        throw std::runtime_error("Invalid split GGUF path");
                    metadata_ptr shard(gguf_init_from_file(sibling.data(), gp), gguf_free);
                    if (!shard)
                        throw std::runtime_error(std::string("Missing or unreadable shard: ") + sibling.data() +
                            ". Select the containing folder and download all shards first.");
                    if (read_u16(shard.get(), "split.count") != count || read_u16(shard.get(), "split.no") != i)
                        throw std::runtime_error(std::string("Mismatched GGUF shard: ") + sibling.data());
                }
            }
        }
        meta.reset();
        auto * gpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
        if (!gpu) gpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_IGPU);
        if (cache_mib && !gpu)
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
        e->execution_backend = cache_mib ? std::string(ggml_backend_dev_name(gpu)) + " + CPU" : "CPU";
        return true;
    } catch (const std::exception & x) { e->error = x.what(); e->unload(); return false; }
}
bool moe_generate(moe_engine * e, const char * user, int max_tokens, moe_piece_callback cb, void * opaque) {
    e->error.clear(); e->cancel.store(false);
    e->stop_reason = MOE_STOP_NONE; e->rollovers = 0;
    try {
        if (!e->ctx || !user || !cb || max_tokens < 0)
            throw std::runtime_error("Load a model and supply a valid prompt/token limit");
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
        std::vector<llama_token> prompt(-nt);
        nt = llama_tokenize(vocab, formatted.data(), n, prompt.data(), int(prompt.size()), true, true);
        const size_t capacity = llama_n_ctx(e->ctx);
        if (nt < 1 || size_t(nt) >= capacity)
            throw std::runtime_error("Prompt exceeds context; shorten prompt or increase context");
        prompt.resize(nt);
        auto decode = [&](std::vector<llama_token> & input) {
            for (size_t i = 0; i < input.size(); i += 32) {
                if (aborted(e)) { e->stop_reason = MOE_STOP_CANCELLED; return false; }
                auto batch = llama_batch_get_one(input.data() + i, int32_t(std::min(size_t(32), input.size() - i)));
                if (llama_decode(e->ctx, batch)) {
                    if (aborted(e)) { e->stop_reason = MOE_STOP_CANCELLED; return false; }
                    throw std::runtime_error("Token decode failed");
                }
            }
            return true;
        };
        if (!decode(prompt)) return true;
        auto history = prompt;
        auto * sampler = llama_sampler_init_greedy();
        struct Cleanup { llama_sampler * s; ~Cleanup(){ llama_sampler_free(s); } } cleanup{sampler};
        uint64_t emitted = 0;
        while (!aborted(e) && (max_tokens == 0 || emitted < uint64_t(max_tokens))) {
            auto token = llama_sampler_sample(sampler, e->ctx, -1);
            if (llama_vocab_is_eog(vocab, token)) { e->stop_reason = MOE_STOP_EOS; return true; }
            char local[512];
            int len = llama_token_to_piece(vocab, token, local, sizeof(local), 0, false);
            std::vector<char> large;
            const char * ptr = local;
            if (len < 0) {
                large.resize(-len); ptr = large.data();
                len = llama_token_to_piece(vocab, token, large.data(), int(large.size()), 0, false);
            }
            if (len < 0) throw std::runtime_error("Token decode failed");
            ++emitted;
            if (!cb(ptr, size_t(len), opaque)) { e->stop_reason = MOE_STOP_CALLBACK; return true; }
            if (aborted(e)) { e->stop_reason = MOE_STOP_CANCELLED; return true; }
            if (max_tokens > 0 && emitted == uint64_t(max_tokens)) break;
            history.push_back(token);
            if (history.size() > capacity) {
                // Hybrid/recurrent Qwen models cannot reliably shift KV positions. Replay
                // the original prompt plus recent output into a fresh, bounded context.
                size_t keep = std::max(size_t(1), (capacity - prompt.size()) / 2);
                auto window = prompt;
                window.insert(window.end(), history.end() - keep, history.end());
                history.swap(window);
                llama_memory_clear(llama_get_memory(e->ctx), true);
                ++e->rollovers;
                if (!decode(history)) return true;
            } else {
                std::vector<llama_token> next{token};
                if (!decode(next)) return true;
            }
        }
        e->stop_reason = aborted(e) ? MOE_STOP_CANCELLED : MOE_STOP_LIMIT;
        return true;
    } catch (const std::exception & x) {
        e->error = x.what(); e->stop_reason = MOE_STOP_ERROR; return false;
    }
}
}
