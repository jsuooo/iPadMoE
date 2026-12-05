#include "MoEEngine.h"
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string>
static void require(bool condition, const char * error) {
    if (!condition) throw std::runtime_error(error);
}
static bool piece(const char * p, size_t n, void * context) {
    static_cast<std::string *>(context)->append(p, n); return true;
}
int main(int argc, char ** argv) {
    auto * e = moe_create();
    std::string output;
    require(!moe_generate(e, "hello", 1, piece, &output), "must reject unloaded generation");
    require(std::string(moe_error(e)).size() > 0, "must report errors");
    require(!moe_load(e, "/nonexistent.gguf", 0, 512), "must reject missing GGUF");
    require(!moe_load(e, "/nonexistent.gguf", 9999, 512), "must reject invalid budget");
    moe_cancel(e); moe_unload(e);
    if (argc > 1) {
        require(moe_load(e, argv[1], 0, 512), moe_error(e));
        require(moe_generate(e, "Say hello.", 16, piece, &output), moe_error(e));
        require(!output.empty(), "must emit real tokens");
        require(!moe_generate(e, std::string(10000, 'x').c_str(), 512, piece, &output), "must reject context overflow");
        std::cout << "Generated: " << output << '\n';
    }
    moe_destroy(e);
    std::cout << "Engine checks passed\n";
}
