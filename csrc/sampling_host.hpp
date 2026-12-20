#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace q4_sample {

struct SampleConfig {
    float    temp               = 0.0f;  // <= 0.0f means bit-exact greedy argmax
    float    top_p              = 1.0f;
    int      top_k              = 0;     // 0 keeps all 64 raw candidates. The host caps larger requests at 64.
    uint64_t seed               = 42ULL; // Each native generation restarts its RNG, including continuations.
    float    presence_penalty   = 0.0f;  // OpenAI / Qwen4 [-2, 2]: subtract from logit if token appeared in output
    float    frequency_penalty  = 0.0f;  // OpenAI [-2, 2]: subtract freq * count if token appeared in output
    float    repetition_penalty = 1.0f;  // HF / vLLM (>0, 1.0=off): divide(+) or multiply(-) if token appeared in prompt+output
    float    min_p              = 0.0f;  // [0, 1): drop tokens with p < min_p * p_max (always keeping top-1)
    size_t   generated_suffix   = 0;     // Prior output at the end of the reconstructed prompt.

    inline bool has_penalties() const {
        return presence_penalty != 0.0f || frequency_penalty != 0.0f || repetition_penalty != 1.0f;
    }
    inline bool needs_topk() const {
        return temp > 0.0f || has_penalties();
    }
};

// Lightweight per-request token occurrence tracker for exact penalty sampling.
// Allocates zero memory when !cfg.has_penalties().
struct TokenTracker {
    bool track_gen = false;
    bool track_all = false;
    std::unordered_map<int, int> gen_counts;
    std::unordered_set<int>      seen_all;

    inline void init(const std::vector<int64_t>& prompt_ids, const SampleConfig& cfg) {
        gen_counts.clear();
        seen_all.clear();
        track_gen = (cfg.presence_penalty != 0.0f || cfg.frequency_penalty != 0.0f);
        track_all = (cfg.repetition_penalty != 1.0f);
        if (track_gen) {
            gen_counts.reserve(256);
            for (size_t i = prompt_ids.size() - cfg.generated_suffix; i < prompt_ids.size(); ++i)
                ++gen_counts[(int)prompt_ids[i]];
        }
        if (track_all) {
            seen_all.reserve(std::min<size_t>(prompt_ids.size() + 256, 65536));
            for (int64_t t : prompt_ids) seen_all.insert((int)t);
        }
    }

    inline void on_emit(int64_t tok) {
        if (track_gen) gen_counts[(int)tok] += 1;
        if (track_all) seen_all.insert((int)tok);
    }

    inline int gen_count(int tok) const {
        if (!track_gen) return 0;
        auto it = gen_counts.find(tok);
        return (it != gen_counts.end()) ? it->second : 0;
    }

    inline bool seen_in_all(int tok) const {
        return track_all && (seen_all.find(tok) != seen_all.end());
    }
};

} // namespace q4_sample
