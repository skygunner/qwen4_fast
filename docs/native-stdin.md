# Native generation and continuation commands

With `--serve-stdin`, CUDA IQ and Blackwell workers advertise `sample_history` in `CAPS` when sampling is enabled, for example with `--allow-sampling`. Wait for `READY` before sending a request. Metal supports greedy `GEN` only.

Each command selects one mode from `nospec`, `dflash2`, or `hybrid`. An unsupported mode returns `ERR invalid_mode`. Requesting speculative decoding without a loaded draft model returns `ERR missing_dflash`.

## Continuing an output

Use the following commands only when the worker advertises `sample_history`.

```text
GEN_SPC  mode max_new temp top_p top_k seed presence frequency repetition min_p count stops ids
GEN_DSPC mode max_new temp top_p top_k seed presence frequency repetition min_p count stops prefix_len crc_hex suffix_ids
```

`count` is the number of tokens at the end of the full prompt that belong to the current output. Include all earlier generated tokens in this output and any injected closing note emitted as part of it. Exclude the original prompt and earlier turns. The engine seeds presence and frequency penalties from these last `count` IDs. Repetition still considers the entire prompt and newly emitted tokens.

For example, if the original prompt is `7,8` and the prior output is `7,7,11`, send `count` equal to `3`.

```text
GEN_SPC nospec 32 0.7 0.9 32 123 1 0.5 1.1 0 3 - 7,8,7,7,11
```

`stops` is a CSV list of token IDs or `-` for the worker defaults. A delta reuses the first `prefix_len` tokens of the previous accepted prompt, verifies their CRC32 as hexadecimal over little-endian int64 IDs, and appends `suffix_ids` (CSV or `-` for an empty suffix). The count can span both parts. On `ERR prefix_mismatch`, retry with `GEN_SPC`, the same count and the full prompt. Counts outside `0..len(full_prompt)` or malformed counts return `ERR bad_request`. A worker with sampling disabled rejects the new commands with `ERR sampling_disabled`.

## Random stream position

With `sample_rng_resume`, append `R` to either history command and insert the decimal draw offset after `count`. The first phase uses count and offset zero. Keep the same unsigned seed across all phases of one reply.

    GEN_SPCR nospec 32 0.7 0.9 32 123 1 0.5 1.1 0 3 2 - 7,8,7,7,11

For these commands the token record is `TR 101 7,7,11`. Each digit marks whether the corresponding token consumed a draw. Count only the ones in the accepted prefix of each record. Single-candidate choices and injected text consume no draws. The engine discards exactly the prior draw count from a freshly seeded MT19937-64 generator. Offsets above count or 1,048,576 are invalid. Delta retries use `GEN_DSPCR` followed by `GEN_SPCR` with the same count and offset.

Commands without the R suffix still emit `T` records and restart from the seed.

The legacy commands `GEN`, `GEN_D`, `GEN_S`, `GEN_DS`, `GEN_SP`, and `GEN_DSP` keep their original field order and start with zero prior output counts.

## Linux cancellation

A Linux CUDA launcher can pass the read end of a nonblocking pipe in `QWEN4_CANCEL_FD`. Wait for `CAPS cancel_id` before using it. Prefix each generation command with `REQ <id> ` and use a unique positive decimal uint64 ID per attempt, including full retries. Keep IMG lines untagged. Only one generation may be in flight.

Write the current ID and a newline to the pipe to request cancellation. The worker discards stale IDs, checks between prefill chunks and during decode, waits for in-flight work and resets request and cache state. A matching `CANCELLED <id>` replaces DONE. After decode has started, the engine may send `CANCEL_STATS <id> <native_token_count> <prefill_tps> <decode_tps> <avg_accept> reused=... prefilled=... prefill_ms=... decode_ms=...` immediately before the matching confirmation. The count describes native generation, including a committed speculative batch that may never have been emitted or exposed to the client. This record is diagnostic and never a terminal acknowledgment. A prefill cancellation can have no such record. Drain the stream through the confirmation or a racing DONE or ERR before reusing the worker. Forget the delta baseline after cancellation. The next prompt can require a cold prefill.

The HTTP server checks the peer while waiting for the first token at roughly 100 ms intervals. This interval does not bound cancellation latency. A running chunk, outstanding PLE work and reset must finish. Tagged chunked prefill synchronizes the compute stream between chunks to bound queued work. Measure the throughput impact before release. Workers without the capability keep the legacy protocol and may finish prefill before stopping.

## Direct CLI

IQ and Metal default to `nospec` without `--dflash` and `both` with it. Explicit speculative modes and comparisons require a drafter. Blackwell always loads a draft bundle, including in `nospec` mode.

`both` compares `dflash2` to `nospec`. IQ and Metal also support `hybrid-both`, which compares `hybrid` to `nospec`. Blackwell supports `all`, which compares both speculative outputs to `nospec`. A mismatch or missing output for any prompt gives a nonzero exit status.

All engines accept `--kv auto`, `bf16`, and `int4`. The 8-bit option is `int8` on IQ and Metal and `fp8` on Blackwell. Only CUDA IQ supports `--kv-resident`.
