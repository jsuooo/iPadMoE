#include "MoEEngine.h"
#include "gguf.h"
#include <chrono>
#include <filesystem>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
static void require(bool condition, const std::string & error) {
    if (!condition) throw std::runtime_error(error);
}
static bool piece(const char * p, size_t n, void * context) {
    static_cast<std::string *>(context)->append(p, n); return true;
}
static std::string generate(moe_engine * e, const std::string & path) {
    bool ok = moe_load(e, path.c_str(), 0, 512);
    require(ok, moe_error(e));
    std::string text;
    ok = moe_generate(e, "Say hello.", 16, piece, &text);
    require(ok, moe_error(e)); require(!text.empty(), "must emit real tokens");
    return text;
}
static void split_checks(moe_engine * e, const char * model, const std::string & expected) {
    namespace fs = std::filesystem;
    auto dir = fs::temp_directory_path() / ("ipadmoe-split-" + std::to_string(
        std::chrono::steady_clock::now().time_since_epoch().count()));
    fs::create_directories(dir);
    struct Cleanup { fs::path dir; ~Cleanup() { fs::remove_all(dir); } } cleanup{dir};
    ggml_context * tensors = nullptr;
    auto * original = gguf_init_from_file(model, {false, &tensors});
    require(original && tensors, "fixture model must load");
    std::unique_ptr<gguf_context, decltype(&gguf_free)> original_owner(original, gguf_free);
    std::unique_ptr<ggml_context, decltype(&ggml_free)> tensor_owner(tensors, ggml_free);
    auto first = dir / "test-00001-of-00002.gguf";
    auto second = dir / "test-00002-of-00002.gguf";
    auto write_shard = [&](int index, const fs::path & path, bool bad_count = false) {
        std::unique_ptr<gguf_context, decltype(&gguf_free)> shard(gguf_init_empty(), gguf_free);
        gguf_set_kv(shard.get(), original);
        if (bad_count) gguf_set_val_str(shard.get(), "split.count", "bad");
        else gguf_set_val_u16(shard.get(), "split.count", 2);
        gguf_set_val_u16(shard.get(), "split.no", index);
        gguf_set_val_i32(shard.get(), "split.tensors.count", int32_t(gguf_get_n_tensors(original)));
        auto midpoint = gguf_get_n_tensors(original) / 2;
        for (int64_t i = 0; i < gguf_get_n_tensors(original); ++i) {
            if ((i < midpoint ? 0 : 1) == index)
                gguf_add_tensor(shard.get(), ggml_get_tensor(tensors, gguf_get_tensor_name(original, i)));
        }
        require(gguf_write_to_file(shard.get(), path.string().c_str(), false), "write fixture shard");
    };
    // llama-gguf-split --merge leaves split.count=0; preserve single-file compatibility.
    auto merged = dir / "merged.gguf";
    {
        std::unique_ptr<gguf_context, decltype(&gguf_free)> m(gguf_init_empty(), gguf_free);
        gguf_set_kv(m.get(), original);
        gguf_set_val_u16(m.get(), "split.count", 0);
        for (int64_t i = 0; i < gguf_get_n_tensors(original); ++i)
            gguf_add_tensor(m.get(), ggml_get_tensor(tensors, gguf_get_tensor_name(original, i)));
        require(gguf_write_to_file(m.get(), merged.string().c_str(), false), "write merged fixture");
    }
    require(generate(e, merged.string()) == expected, "merged GGUF with count=0 must still work");
    write_shard(0, first); write_shard(1, second);
    require(generate(e, first.string()) == expected, "split and single GGUF output must match");
    require(!moe_load(e, second.string().c_str(), 0, 512), "must reject non-first shard");
    require(std::string(moe_error(e)).find("first shard") != std::string::npos, "must explain first shard selection");
    fs::remove(second);
    require(!moe_load(e, first.string().c_str(), 0, 512), "must reject missing shard");
    require(std::string(moe_error(e)).find("00002-of-00002.gguf") != std::string::npos, "must identify missing shard");
    fs::copy_file(first, second);
    require(!moe_load(e, first.string().c_str(), 0, 512), "must reject wrong shard metadata");
    require(std::string(moe_error(e)).find("Mismatched") != std::string::npos, "must identify mismatched shard");
    write_shard(0, first, true);
    require(!moe_load(e, first.string().c_str(), 0, 512), "must reject wrong split.count type without aborting");
    std::cout << "Split GGUF parity, missing/wrong shards, and invalid metadata passed\n";
}
int main(int argc, char ** argv) {
    auto * e = moe_create();
    std::unique_ptr<moe_engine, decltype(&moe_destroy)> owner(e, moe_destroy);
    std::string output;
    require(!moe_generate(e, "hello", 1, piece, &output), "must reject unloaded generation");
    require(std::string(moe_error(e)).size() > 0, "must report errors");
    require(!moe_load(e, "/nonexistent.gguf", 0, 512), "must reject missing GGUF");
    require(!moe_load(e, "/nonexistent.gguf", 9999, 512), "must reject invalid budget");
    moe_cancel(e); moe_unload(e);
    if (argc > 1) {
        output = generate(e, argv[1]);
        require(!moe_generate(e, std::string(10000, 'x').c_str(), 512, piece, &output), "must reject context overflow");
        std::cout << "Generated: " << output << '\n';
        split_checks(e, argv[1], output);
    }
    std::cout << "Engine checks passed\n";
}
