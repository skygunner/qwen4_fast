// CPU harness for native CLI validation, generation commands and penalty history.
// Build in a private temp dir, e.g.:
//   g++ -std=c++17 -Icsrc tests/test_cli_prompts_harness.cpp -o "$TMPDIR/harness"
// Run with a caller-supplied fixture path inside a private temp folder:
//   "$TMPDIR/harness" "$TMPDIR/cli_prompts_harness_ids.txt"
// Exits non-zero on any failure. No GPU / weights needed.
#include <cstdio>
#include <fstream>
#include <string>
#include <vector>
#include "cli_prompts.hpp"
#include "generation_request.hpp"
static int fails = 0;
#define CHECK(cond, msg) do { if (!(cond)) { std::printf("FAIL %s\n", msg); ++fails; } else std::printf("ok %s\n", msg); } while (0)
static bool parse_ok(const std::string& s, std::vector<int64_t> want) {
    std::vector<int64_t> out;
    return parse_i64_csv_strict(s, out) && out == want;
}
static void check_generation() {
    using q4_cli::Backend;
    int kv = -2;
    for (auto backend : {Backend::IQ, Backend::Blackwell}) {
        CHECK(q4_cli::parse_kv("auto", backend, kv) && kv == -1, "auto KV");
        CHECK(q4_cli::parse_kv("bf16", backend, kv) && kv == 0, "BF16 KV");
        CHECK(q4_cli::parse_kv("int4", backend, kv) && kv == 2, "INT4 KV");
        CHECK(!q4_cli::parse_kv("", backend, kv) && !q4_cli::parse_kv("typo", backend, kv), "invalid KV");
        std::string mode;
        CHECK(!q4_cli::parse_mode("", backend, mode) && !q4_cli::parse_mode("typo", backend, mode), "invalid mode");
        CHECK(q4_cli::parse_mode("all", backend, mode) == (backend == Backend::Blackwell), "Blackwell all");
        CHECK(q4_cli::parse_mode("hybrid-both", backend, mode) == (backend == Backend::IQ), "IQ/Metal hybrid-both");
        for (const char* spec : {"both", "dflash2", "hybrid"}) {
            CHECK(q4_cli::parse_mode(spec, backend, mode) && !q4_cli::resolve_mode(mode, backend, ""), "draft required");
        }
    }
    std::string mode;
    CHECK(q4_cli::resolve_mode(mode, Backend::IQ, "") && mode == "nospec", "no draft default");
    mode = "hybrid-both";
    CHECK(!q4_cli::resolve_mode(mode, Backend::IQ, ""), "explicit hybrid-both needs draft");
    CHECK(q4_cli::parse_kv("int8", Backend::IQ, kv) && kv == 1 && !q4_cli::parse_kv("fp8", Backend::IQ, kv), "IQ KV");
    CHECK(q4_cli::parse_kv("fp8", Backend::Blackwell, kv) && kv == 1 && !q4_cli::parse_kv("int8", Backend::Blackwell, kv), "Blackwell KV");
    CHECK(q4_cli::check_output("both", {1,2}, {1,2}), "matching arms");
    CHECK(q4_cli::check_output("all", {1,2}, {1,2}, {1,2}), "three matching arms");
    CHECK(!q4_cli::check_output("all", {1,2}, {1,2}, {1,3}) &&
          !q4_cli::check_output("all", {1,2}, {1,3}, {1,2}) &&
          !q4_cli::check_output("all", {1,2}, {1,2}), "three-way comparison needs both speculative arms");
    CHECK(!q4_cli::check_output("both", {}, {}) && !q4_cli::check_output("all", {1}, {}) &&
          !q4_cli::check_output("hybrid-both", {1,2}, {1}) && !q4_cli::check_output("both", {1,2}, {1,3}),
          "missing, short and divergent arms");
    CHECK(q4_cli::check_output("nospec", {1}, {}) && q4_cli::check_output("hybrid", {}, {1}) &&
          !q4_cli::check_output("dflash2", {}, {}), "single required arm");

    q4_sample::SampleConfig defaults;
    defaults.temp = 0.25f;
    q4_ipc::GenRequest req;
    const std::vector<int64_t> previous{7,8,7,42};
    auto parse = [&](std::string_view line, bool draft = true, bool sampling = true) -> std::string {
        q4_ipc::Fields fields{line};
        const auto cmd = fields.next();
        const char* error = req.parse(cmd, fields, defaults, previous, draft, sampling);
        return error ? error : "";
    };
    const std::string args = " hybrid 4 0.5 0.9 32 123 1 0.5 1.1 0.01 ";
    CHECK(parse("GEN_SPCR" + args + "0 0 - 7").empty(), "initial RNG request");
    q4_sample::SamplingRng rng(req.sample);
    q4_sample::SampleDist pair{2, {1, 2}, {0.5f, 0.5f}}, single{1, {3}, {1.0f}};
    q4_sample::sample_from_dist(pair, rng);
    q4_sample::sample_from_dist(single, rng);
    q4_sample::sample_from_dist(pair, rng);
    CHECK(rng.bits == "101", "single candidate skips draw");
    CHECK(parse("GEN_DSPCR" + args + "3 2 - 3 eb0f6b01 -").empty(), "delta RNG continuation");
    q4_sample::SamplingRng resumed(req.sample);
    CHECK(resumed.engine == rng.engine, "resumed exact MT state");
    for (int i = 0; i < 1000; ++i) {
        if (q4_sample::sample_from_dist(pair, rng) != q4_sample::sample_from_dist(pair, resumed)) ++fails;
    }
    CHECK(rng.engine == resumed.engine, "continued draws across MT blocks");
    for (std::string offset : {"-1", "2", "1x", "18446744073709551616"})
        CHECK(parse("GEN_SPCR" + args + "1 " + offset + " - 7") == "bad_request", "invalid RNG offset");
    CHECK(parse("GEN_SPCR" + args + "0 0 - 7", true, false) == "sampling_disabled", "disabled RNG");
    CHECK(parse("GEN_SPC" + args + "3 12,13 7,8,7,7,11").empty(), "full continuation");
    CHECK(!req.sample.report_draws && !req.sample.rng_offset, "legacy RNG reset");
    CHECK(req.max_new == 4 && req.mode == "hybrid" && req.sample.seed == 123 && req.sample.top_k == 32 &&
          req.sample.temp == 0.5f && req.sample.top_p == 0.9f && req.sample.presence_penalty == 1.0f &&
          req.sample.frequency_penalty == 0.5f && req.sample.repetition_penalty == 1.1f && req.sample.min_p == 0.01f &&
          req.sample.generated_suffix == 3 && !req.default_stops && req.stops == std::vector<int64_t>({12,13}), "history field order");
    q4_sample::TokenTracker tracker, emitted;
    tracker.init(req.prompt, req.sample);
    auto original = req.sample;
    original.generated_suffix = 0;
    emitted.init({7,8}, original);
    for (int tok : {7,7,11}) emitted.on_emit(tok); // 11 represents an injected closing token.
    CHECK(tracker.gen_counts == emitted.gen_counts && tracker.seen_all == emitted.seen_all &&
          tracker.gen_count(7) == 2 && tracker.gen_count(8) == 0 && tracker.gen_count(11) == 1, "same as sequential output");
    CHECK(parse("GEN_DSPC" + args + "3 - 3 eb0f6b01 7,11").empty() && req.default_stops &&
          req.prompt == std::vector<int64_t>({7,8,7,7,11}), "history spans prefix and suffix");
    tracker.init(req.prompt, req.sample);
    tracker.on_emit(7);
    CHECK(tracker.gen_count(7) == 3 && tracker.seen_in_all(8) && !tracker.seen_in_all(42), "delta history and repetition");
    CHECK(parse("GEN_DSPC" + args + "3 - 3 eb0f6b01 -").empty(), "all history in reused prefix");
    CHECK(parse("GEN_DSPC" + args + "4 - 3 eb0f6b01 -") == "bad_request", "history exceeds reconstructed prompt");
    CHECK(parse("GEN_DSPC" + args + "3 - 3 0 7,11") == "prefix_mismatch", "retry delta CRC mismatch");
    for (const char* count : {"-1", "2x", "4", "18446744073709551616", ""}) {
        CHECK(parse("GEN_SPC" + args + count + " - 7,8,7") == "bad_request", "invalid history count");
    }
    CHECK(parse("GEN_SPC" + args + "0 - 7,8,7").empty() && !req.sample.generated_suffix, "zero history");
    CHECK(parse("GEN_SPC" + args + "1 - 7", true, false) == "sampling_disabled", "history requires enabled sampler");
    CHECK(parse("GEN_SPC nospec 1 0 1 0 42 0 0 1.1 0 1 - 7,8").empty(), "repetition only");
    tracker.init(req.prompt, req.sample);
    CHECK(tracker.gen_counts.empty() && tracker.seen_in_all(7) && tracker.seen_in_all(8), "repetition uses full prompt");
    for (const char* line : {"GEN nospec 4 - 7,8,7", "GEN_D nospec 4 - 3 eb0f6b01 -",
                             "GEN_S dflash2 4 0 1 0 123 - 7,8,7", "GEN_DS hybrid 4 0 1 0 123 - 3 eb0f6b01 -",
                             "GEN_SP hybrid 4 0 1 0 123 1 1 1 0 - 7,8,7", "GEN_DSP hybrid 4 0 1 0 123 1 1 1 0 - 3 eb0f6b01 -"}) {
        CHECK(parse(line).empty() && req.prompt == std::vector<int64_t>({7,8,7}) && !req.sample.generated_suffix, "legacy GEN");
        tracker.init(req.prompt, req.sample);
        CHECK(tracker.gen_count(7) == 0, "legacy history reset");
    }
    CHECK(parse("GEN nospec 4 - 1", false).empty() && req.sample.temp == defaults.temp, "GEN preserves defaults");
    CHECK(parse("GEN both 4 - 1") == "invalid_mode" && parse("GEN typo 4 - 1") == "invalid_mode", "stdin single mode only");
    CHECK(parse("GEN hybrid 4 - 1", false) == "missing_dflash", "no silent fallback");
    CHECK(parse("GEN nospec 4 - 248320") == "invalid_token_id" && parse("GEN nospec 4 -1 7") == "invalid_token_id", "stdin bounds");
}

int main(int argc, char** argv) {
    check_generation();
    CHECK(parse_ok("1,2,3", {1,2,3}), "plain csv");
    CHECK(parse_ok("1, 2, 3", {1,2,3}), "comma-space accepted");
    CHECK(parse_ok(" 1 ,2\t,3\r", {1,2,3}), "trim space/tab/CR");
    CHECK(parse_ok("1,,3", {1,3}), "empty items skipped");
    CHECK(parse_ok("", {}), "empty -> empty (caller rejects)");
    CHECK(!parse_ok("1,x,3", {}), "garbage rejected");
    CHECK(!parse_ok("12x,3", {}), "garbage suffix rejected");
    CHECK(!parse_ok("99999999999999999999", {}), "overflow rejected");
    CHECK(!parse_ok("1,2;3", {}), "semicolon in single list rejected");
    CHECK(parse_ok("-1,2", {-1,2}), "negative parses (validate rejects range)");
    std::vector<int64_t> ids;
    CHECK(parse_token_ids("0,248319", ids) && ids.size() == 2, "vocabulary endpoints");
    CHECK(!parse_token_ids("-1", ids) && !parse_token_ids("248320", ids), "stdin bounds");
    int vocab = 0;
    CHECK(parse_df_vocab("248320", vocab) && vocab == 248320, "full draft vocabulary");
    CHECK(!parse_df_vocab("1x", vocab) && !parse_df_vocab("0", vocab) &&
          !parse_df_vocab("248321", vocab), "draft vocabulary bounds");
    // ids-file: CRLF + comma-space + blank lines.
    // The fixture path is caller-supplied via argv[1] (a private temp
    // folder); without it this subsection is skipped but the strict
    // parser tests above and the ids-list test below still run.
    if (argc == 2) {
        const char* f = argv[1];
        std::vector<std::vector<int64_t>> prompts; std::string src;
        { std::ofstream o(f, std::ios::binary); o << "1, 2\r\n\r\n4,5\r\n"; }
        std::string mode;
        CHECK(q4_cli::resolve_mode(mode, q4_cli::Backend::IQ, f) && mode == "both", "default with readable draft path");
        CHECK(!q4_cli::resolve_mode(mode, q4_cli::Backend::IQ, std::string(f) + ".missing"), "unreadable draft rejected");
        CHECK(load_cli_prompts(f, "", "", false, false, false, prompts, src)
              && prompts == std::vector<std::vector<int64_t>>({{1,2},{4,5}}), "CRLF ids-file");
        CHECK(validate_cli_prompts(prompts, 10, src), "validate ok");
        CHECK(!validate_cli_prompts(prompts, 1, src), "prompt>max_seq rejected");
        prompts = {{-1}}; CHECK(!validate_cli_prompts(prompts, 10, src), "negative id rejected");
        prompts = {{q4iq::VOCAB_SIZE}}; CHECK(!validate_cli_prompts(prompts, 10, src), "VOCAB id rejected");
    }
    std::vector<std::vector<int64_t>> prompts; std::string src;
    // ids-list with comma-space members
    prompts.clear();
    CHECK(load_cli_prompts("", "1, 2; 3,4", "", true, true, false, prompts, src)
          && prompts == std::vector<std::vector<int64_t>>({{1,2},{3,4}}), "ids-list comma-space");
    std::printf(fails ? "FAILURES %d\n" : "ALL PASS\n", fails);
    return fails ? 1 : 0;
}
