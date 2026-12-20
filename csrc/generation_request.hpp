#pragma once

#include <array>
#include <charconv>
#include <cmath>
#include <cstdlib>
#include <string>
#include <string_view>
#include <vector>
#include "cli_modes.hpp"
#include "sampling_host.hpp"
#include "model_format_iq.hpp"

namespace q4_ipc {

// Scan fields in place so a long prompt's CSV never needs to be copied.
struct Fields {
    std::string_view rest;

    std::string_view next() {
        const auto start = rest.find_first_not_of(" \t");
        if (start == std::string_view::npos) return {};
        rest.remove_prefix(start);
        const auto field = rest.substr(0, rest.find_first_of(" \t"));
        rest.remove_prefix(field.size());
        return field;
    }

    template<typename T>
    bool integer(T& out, int base = 10) {
        const auto field = next();
        if (field.empty()) return false;
        const auto end = field.data() + field.size();
        const auto r = std::from_chars(field.data(), end, out, base);
        return r.ec == std::errc{} && r.ptr == end;
    }

    bool real(float& out) {
        const std::string field(next());
        if (field.empty()) return false;
        char* end = nullptr;
        out = std::strtof(field.c_str(), &end);
        return end == field.c_str() + field.size() && std::isfinite(out);
    }
};

// Empty CSV items are ignored, as in the direct CLI. The caller supplies any delta prefix.
inline bool append_ids(std::string_view csv, std::vector<int64_t>& ids) {
    while (!csv.empty()) {
        const auto item = csv.substr(0, csv.find(','));
        if (!item.empty()) {
            int64_t id = 0;
            const auto end = item.data() + item.size();
            const auto r = std::from_chars(item.data(), end, id);
            if (r.ec != std::errc{} || r.ptr != end || id < 0 || id >= q4iq::VOCAB_SIZE) return false;
            ids.push_back(id);
        }
        if (item.size() == csv.size()) break;
        csv.remove_prefix(item.size() + 1);
    }
    return true;
}

// Standard IEEE 802.3 CRC32 over little-endian int64_t token bytes (Python zlib.crc32).
inline uint32_t crc32_i64_prefix(const int64_t* ids, size_t n) {
    static const auto table = [] {
        std::array<uint32_t, 256> values{};
        for (uint32_t i = 0; i < values.size(); ++i) {
            uint32_t c = i;
            for (int k = 0; k < 8; ++k) c = (c & 1u) ? (0xEDB88320u ^ (c >> 1)) : (c >> 1);
            values[i] = c;
        }
        return values;
    }();
    uint32_t crc = 0xFFFFFFFFu;
    const uint8_t* bytes = reinterpret_cast<const uint8_t*>(ids);
    for (size_t i = 0; i < n * sizeof(int64_t); ++i) {
        crc = table[(crc ^ bytes[i]) & 0xFFu] ^ (crc >> 8);
    }
    return crc ^ 0xFFFFFFFFu;
}

struct GenRequest {
    std::string mode;
    int max_new = 0;
    q4_sample::SampleConfig sample;
    bool default_stops = false;
    std::vector<int64_t> stops, prompt;

    // GEN_SPC/GEN_DSPC add a decimal generated_suffix after min_p and before stops.
    // It counts all prior output IDs, including a forced close note, across delta boundaries.
    const char* parse(std::string_view cmd, Fields fields, const q4_sample::SampleConfig& defaults,
                      const std::vector<int64_t>& previous, bool has_dflash, bool sampling_enabled,
                      const char* bad_id = "invalid_token_id") {
        const bool resume = cmd == "GEN_SPCR" || cmd == "GEN_DSPCR";
        const bool history = resume || cmd == "GEN_SPC" || cmd == "GEN_DSPC";
        const bool penalties = history || cmd == "GEN_SP" || cmd == "GEN_DSP";
        const bool sampled = penalties || cmd == "GEN_S" || cmd == "GEN_DS";
        const bool delta = cmd == "GEN_D" || cmd == "GEN_DS" || cmd == "GEN_DSP" || cmd == "GEN_DSPC" || cmd == "GEN_DSPCR";
        if (!sampled && cmd != "GEN" && cmd != "GEN_D") return "bad_request";
        if (history && !sampling_enabled) return "sampling_disabled";

        mode = fields.next();
        if (mode.empty() || !fields.integer(max_new)) return "bad_request";
        if (const char* err = q4_cli::request_mode_error(mode, has_dflash)) return err;
        sample = sampled ? q4_sample::SampleConfig{} : defaults;
        sample.generated_suffix = 0;
        sample.report_draws = resume;
        sample.rng_offset = 0;
        if (sampled && (!fields.real(sample.temp) || !fields.real(sample.top_p) ||
                        !fields.integer(sample.top_k) || !fields.integer(sample.seed))) return "bad_request";
        if (penalties && (!fields.real(sample.presence_penalty) || !fields.real(sample.frequency_penalty) ||
                          !fields.real(sample.repetition_penalty) || !fields.real(sample.min_p))) return "bad_request";
        if (history && !fields.integer(sample.generated_suffix)) return "bad_request";
        // At most one target draw per output token, bounded by the 1M context ceiling.
        if (resume && (!fields.integer(sample.rng_offset) || sample.rng_offset > sample.generated_suffix ||
                       sample.rng_offset > 1048576)) return "bad_request";
        const auto stop_csv = fields.next();
        if (stop_csv.empty()) return "bad_request";
        default_stops = stop_csv == "-";
        stops.clear();
        if (!default_stops && !append_ids(stop_csv, stops)) return bad_id;

        size_t prefix = 0;
        uint32_t crc = 0;
        if (delta && (!fields.integer(prefix) || !fields.integer(crc, 16))) return "bad_request";
        const auto ids = fields.next();
        if (ids.empty() || !fields.next().empty()) return "bad_request";
        if (delta && (prefix > previous.size() || crc32_i64_prefix(previous.data(), prefix) != crc))
            return "prefix_mismatch";
        prompt.reserve(prefix + ids.size() / 5 + 8);
        prompt.assign(previous.begin(), previous.begin() + prefix);
        if (!(delta && ids == "-") && !append_ids(ids, prompt)) return bad_id;
        if (prompt.empty()) return "empty_prompt";
        if (sample.generated_suffix > prompt.size()) return "bad_request";
        return nullptr;
    }
};

} // namespace q4_ipc
