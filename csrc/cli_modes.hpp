#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <string>
#include <string_view>
#include <vector>

namespace q4_cli {

// CUDA IQ and Metal share the Q4IQ CLI, Blackwell uses Q4B.
enum class Backend { IQ, Blackwell };

inline bool parse_kv(std::string_view value, Backend backend, int& kv) {
    const char* eight_bit = backend == Backend::Blackwell ? "fp8" : "int8";
    if (value == "auto") kv = -1;
    else if (value == "bf16") kv = 0;
    else if (value == eight_bit) kv = 1;
    else if (value == "int4") kv = 2;
    else {
        std::fprintf(stderr, "ERROR: --kv expects auto|bf16|%s|int4 (got '%s')\n", eight_bit, std::string(value).c_str());
        return false;
    }
    return true;
}

inline bool single_mode(std::string_view mode) {
    return mode == "nospec" || mode == "dflash2" || mode == "hybrid";
}

inline bool parse_mode(const std::string& value, Backend backend, std::string& mode) {
    const char* extra = backend == Backend::Blackwell ? "all" : "hybrid-both";
    if (!single_mode(value) && value != "both" && value != extra) {
        std::fprintf(stderr, "ERROR: --mode expects nospec|dflash2|hybrid|both|%s (got '%s')\n", extra, value.c_str());
        return false;
    }
    mode = value;
    return true;
}

inline bool resolve_mode(std::string& mode, Backend backend, const std::string& draft) {
    if (mode.empty()) mode = draft.empty() ? "nospec" : "both";
    // Blackwell binds the draft bundle unconditionally during initialization.
    if (draft.empty()) {
        if (backend == Backend::IQ && mode == "nospec") return true;
        std::fprintf(stderr, "ERROR: --mode %s requires --dflash on this backend\n", mode.c_str());
        return false;
    }
    std::ifstream file(draft, std::ios::binary);
    if (file.peek() == std::char_traits<char>::eof()) {
        std::fprintf(stderr, "ERROR: cannot read --dflash file '%s'\n", draft.c_str());
        return false;
    }
    return true;
}

inline const char* request_mode_error(std::string_view mode, bool has_dflash) {
    if (!single_mode(mode)) return "invalid_mode";
    if (mode != "nospec" && !has_dflash) return "missing_dflash";
    return nullptr;
}

inline bool check_output(const std::string& mode, const std::vector<int64_t>& nospec,
                         const std::vector<int64_t>& spec, const std::vector<int64_t>& hybrid = {}) {
    if (single_mode(mode)) {
        const auto& output = mode == "nospec" ? nospec : spec;
        if (!output.empty()) return true;
        std::fprintf(stderr, "ERROR: --mode %s produced no tokens\n", mode.c_str());
        return false;
    }
    // eval_engine.py expects one PARITY line per prompt, including three-way comparisons.
    const bool all = mode == "all";
    size_t n = std::max(nospec.size(), spec.size());
    if (all) n = std::max(n, hybrid.size());
    size_t match = 0;
    while (match < nospec.size() && match < spec.size() && nospec[match] == spec[match] &&
           (!all || (match < hybrid.size() && nospec[match] == hybrid[match]))) ++match;
    const bool ok = n > 0 && match == n;
    std::printf("[PARITY]  %zu/%zu exact match (%s)\n", match, n, ok ? "0-DIFF PASS" : "DIFF");
    return ok;
}

} // namespace q4_cli
