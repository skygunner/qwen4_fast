#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdio>
#include <random>
#include <string>
#include <cstdint>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace q4_sample {

struct SampleConfig {
    float    temp               = 0.0f;  // <= 0.0f means bit-exact greedy argmax
    float    top_p              = 1.0f;
    int      top_k              = 0;     // 0 keeps all 64 raw candidates. The host caps larger requests at 64.
    uint64_t seed               = 42ULL;
    float    presence_penalty   = 0.0f;  // OpenAI / Qwen4 [-2, 2]: subtract from logit if token appeared in output
    float    frequency_penalty  = 0.0f;  // OpenAI [-2, 2]: subtract freq * count if token appeared in output
    float    repetition_penalty = 1.0f;  // HF / vLLM (>0, 1.0=off): divide(+) or multiply(-) if token appeared in prompt+output
    float    min_p              = 0.0f;  // [0, 1): drop tokens with p < min_p * p_max (always keeping top-1)
    size_t   generated_suffix   = 0;     // Prior output at the end of the reconstructed prompt.

    size_t   rng_offset         = 0;
    bool     report_draws       = false;

    inline bool has_penalties() const {
        return presence_penalty != 0.0f || frequency_penalty != 0.0f || repetition_penalty != 1.0f;
    }
    inline bool needs_topk() const {
        return temp > 0.0f || has_penalties();
    }
};

static constexpr int SAMPLE_TOPK       = 64;
struct SampleDist {
    int   n = 0;
    int   ids[SAMPLE_TOPK];
    float probs[SAMPLE_TOPK];
};

inline double rand_u01(std::mt19937_64& rng) {
    // Canonical 53-bit uniform in [0, 1)
    return (double)(rng() >> 11) * (1.0 / 9007199254740992.0);
}

inline int64_t sample_from_dist(const SampleDist& dist, std::mt19937_64& rng, std::string* draws = nullptr) {
    if (dist.n <= 1) {
        if (draws) draws->push_back('0');
        return (int64_t)dist.ids[0];
    }
    if (draws) draws->push_back('1');
    double u = rand_u01(rng);
    double cum = 0.0;
    for (int i = 0; i < dist.n; ++i) {
        cum += (double)dist.probs[i];
        if (u < cum) return (int64_t)dist.ids[i];
    }
    return (int64_t)dist.ids[dist.n - 1];
}

// A speculative step can sample beyond the emitted prefix. Report one draw bit
// per returned token so the receiver can commit a shorter prefix independently.
struct SamplingRng {
    std::mt19937_64 engine;
    bool report;
    std::string bits;

    explicit SamplingRng(const SampleConfig& cfg) : engine(cfg.seed), report(cfg.report_draws) {
        engine.discard(cfg.rng_offset);
    }

    void emit(const int64_t* ids, size_t n) {
        if (report) {
            bits.resize(n, '0');  // Greedy without penalties bypasses sample_from_dist.
            std::printf("TR %s ", bits.c_str());
            bits.clear();
        } else {
            std::printf("T ");
        }
        for (size_t i = 0; i < n; ++i) std::printf("%s%lld", i ? "," : "", (long long)ids[i]);
        std::printf("\n");
        std::fflush(stdout);
    }
};

inline int64_t sample_from_dist(const SampleDist& dist, SamplingRng& rng) {
    return sample_from_dist(dist, rng.engine, rng.report ? &rng.bits : nullptr);
}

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
