# RFC — Configuration and launch design for qwen4_fast

**Status — open for discussion.** This document proposes a direction for the fork and upstream. No implementation has started. Please agree on the public behavior and migration constraints with upstream before changing the launch path. All new command examples, filenames and option names below are illustrative.

**中文摘要**　用户只需说明加载哪些文件、怎样运行和怎样提供服务。同一设置只配置一次，启动前能预览，启动后能核对。现有目录、Q4IQ、启动脚本和原生引擎入口继续可用。当前先讨论参数语义、默认值和兼容边界。等上游与使用者形成共识后，再决定具体实现及分阶段迁移计划。

## Why discuss this now?

A user wants to change the PLE table and prefill chunk while keeping the same model, tokenizer, draft and server. Today that can mean copying a complete engine command. A script named for an 8192-token chunk and a GGUF trunk can still run a 4096-token chunk and a Q4IQ trunk. Both commands are valid, so the mismatch can survive an entire benchmark.

At upstream [647a9a6](https://github.com/chenwainuo/qwen4_fast/tree/647a9a616fe119fe7f925e8bbd88ac7c405d5cf4), the [launcher](https://github.com/chenwainuo/qwen4_fast/blob/647a9a616fe119fe7f925e8bbd88ac7c405d5cf4/tools/scaffold.py#L836-L883) passes a directory and track to the server. The [server](https://github.com/chenwainuo/qwen4_fast/blob/647a9a616fe119fe7f925e8bbd88ac7c405d5cf4/tools/serve.py#L2817-L2845) locates the tokenizer separately. It either constructs the native command from defaults or splits a complete `--engine-cmd`. In the latter case, `--track` does not choose the native model file.

[PR #36](https://github.com/chenwainuo/qwen4_fast/pull/36) illustrates the value of reusing an external GGUF. A user may keep the trunk on one drive, a BF16 PLE on another and the existing Q4IQ draft in the original installation. A directory called `iq3_xxs` cannot describe that entire combination. This proposal can be evaluated independently of that PR.

The project is young. It is easier to agree on meanings and compatibility now, while fewer scripts and integrations depend on incidental behavior. A fork-only rewrite would make every future backend, installer and serving change more expensive to share. Early agreement lets us deliver small, reviewable changes without forcing users to migrate all at once.

## Proposed user experience

Use one public vocabulary for the CLI, server and benchmarks. Keep the native executables available for direct use.

```sh
# Use installed defaults, or select an external trunk and reuse compatible assets
qwen4 serve
qwen4 serve --model /models/qwen4.gguf

# A machine-specific configuration and a one-off experiment
qwen4 serve --config ~/qwen4.toml --profile long-context --pf-chunk 8192 --dry-run

# Compare two formats with the same settings
qwen4 serve --profile coding --model /models/qwen4.gguf
qwen4 serve --profile coding --model /models/qwen4.q4iq
```

A single model argument is sufficient only when required companion resources can be resolved unambiguously. No promise that a GGUF is self-contained. No implicit downloads, conversions or file moves when specifying a local file.

### Three independent groups of settings

| Group | What the user chooses | Examples |
|---|---|---|
| Model assets | Files and directories | trunk, tokenizer, PLE, draft, vision projector, optional control vector, expert profile |
| Runtime | How to run the model | backend, context, KV, prefill chunk, VRAM reserve, prefix slots, speculation, PLE I/O and vision device |
| Service | How clients connect | host, port, public model ID, authentication and logging |

Keep backend, container, quantization and API model ID distinct. Inspect the file header and tensor metadata where possible. A mixed-quantization model may need a summary. Keep explicit backend selection available. Only the native engine can confirm final hardware feasibility and memory placement.

## One configuration, one optional profile

A proposed default file is `~/.qwen4_fast/config.toml`. An explicit `--config` selects a replacement base file. A profile is a small overlay containing only changed keys. A proposed lookup is `profiles/<name>.toml` next to the base file. No nested inheritance, shell evaluation or mandatory configuration file.

```toml
[model]
path = "/models/qwen4.gguf"
tokenizer = "~/.qwen4_fast/models/tokenizer-compat"
ple = "/data/ngram-BF16.gguf"
draft = "~/.qwen4_fast/models/iq3_xxs/dflash2_q4.q4iq"
mmproj = "/models/mmproj-F16.gguf"

[engine]
backend = "auto"
ctx_size = 131072
kv = "int8"
pf_chunk = 4096
vram_reserve_mb = 192
prefix_cache_slots = 4

[speculation]
mode = "hybrid"

[ple]
io = "direct"
cache_rows = 524288
prefetch = true

[vision]
device = "cpu"

[server]
host = "127.0.0.1"
port = 8080
model_id = "qwen4-35b-a3b"
```

Example `profiles/long-context.toml` overlay:

```toml
[engine]
pf_chunk = 8192
```

- Highest priority first — explicit CLI values, selected profile, selected base file, built-in defaults and discovery. Merge by individual key. Preserve explicit false and zero values. Resolve aliases before merging and report conflicting values at the same level.
- Expand `~`. Resolve relative file values against the file that supplied them and relative CLI paths against the invoking directory. Explicit paths win over discovery. Never silently substitute a different file for a missing explicit path.
- Keep existing environment variables working and document their precedence before migration. Keep secrets out of shared profiles, generated commands, diagnostics and logs. Preserve loopback defaults and authentication for non-loopback binds.
- TOML is a candidate. Python 3.11+ has `tomllib`. Confirm the supported Python floor and upstream preference before choosing a format. JSON is an alternative if older interpreters must work without new dependencies.

## Resolution and validation

1. Normalize names and merge explicit settings once. Keep the source of each value for diagnostics. Report unknown keys and incompatible combinations with the responsible option and a suggested correction.
2. Resolve assets from explicit paths or compatible installed defaults. Keep legacy layouts working. A family-based layout with shared tokenizer, PLE, draft and vision files could be an optional convention. Do not require a directory rename or duplicate files.
3. Validate requested capabilities. For current CUDA IQ, serving needs a tokenizer and compatible PLE table. Hybrid and DFlash2 need a compatible draft. CVEC is opt-in even if a file exists. Vision needs a compatible projector. Do not assume optional MTP tensors can replace a DFlash2 draft.
4. Allow a documented fallback for `auto` and report the choice. An explicit hybrid request with no draft should explain how to supply one or choose nospec. Skip loading the draft for a nospec-only service. If per-request mode switching is enabled, validate against the modes the service advertises.
5. Build native arguments as an argument list, preserving path boundaries on Linux, macOS and Windows. Leave final tensor, device and allocation checks in the native engine. Keep direct native invocations independently valid.

For example, the public model option can map directly to native `--model`, the PLE path to `--ple-gguf`, the draft to `--dflash` and context to `--max-seq`. Tokenizer and bind options stay with the server. Prefer existing names when they already convey the intended meaning.

## Launch and observability

A small shared Python module could handle configuration resolution, asset validation and native argument construction. CLI commands, server startup and benchmarks would use the same functions. Preserve the service/engine process boundary and avoid a new daemon or a second implementation of native memory heuristics.

| Operation | Proposed behavior |
|---|---|
| `--dry-run` | Show resolved assets, selected options, value sources and unresolved hardware choices without loading weights or initializing CUDA. |
| `--dry-run --json` | Provide the same redacted plan for scripts and support reports. |
| `--print-engine-cmd` | Render a copyable, platform-appropriate command from the actual argument list. Never use this string as the normal launch path. |
| `status` / `doctor` | Distinguish requested and active settings, including actual backend, loaded assets and enabled modes. Keep detailed diagnostics local or authenticated. |

Before reusing a daemon, compare the requested model and launch-critical settings with the active service. If they differ, explain the mismatch and offer an explicit restart or a separate port. Never silently benchmark a previous model or terminate an unrelated process.

## Compatibility and rollout

- Preserve existing no-argument behavior, Q4IQ packs, `--models-dir`, `--track`, original native flags and existing shell scripts. Keep the fork's `--iq-model` compatible if a general `--model` is adopted.
- Keep `--engine-cmd` as a complete expert override. Document which server options still apply. Avoid partially rewriting a user's custom command. Agree on warnings and migration before tightening legacy behavior.
- No changes to kernels, model math or quantization are needed for the configuration work. Embedded tokenizers, new draft formats, new backends and multi-session scheduling are separate decisions.

**Only after agreement**, review these as independent milestones:

1. Inventory current defaults and capture representative existing commands as regression cases. Agree on field ownership, precedence and compatibility.
2. Share resolution and argument generation. Expose common advanced options directly and add a redacted dry run. This first useful change need not introduce a configuration file.
3. Add optional configuration and profile support if maintainers want it. Reuse the same settings in CLI tools, benchmarks and daemon checks.
4. Adapt installer discovery, examples and documentation incrementally. Keep old scripts working throughout.

Acceptance should cover equivalent old/new invocations, paths with spaces, ambiguous or missing assets, explicit false and zero, redaction, daemon mismatches and backend-specific options. Compare resolved arguments and generated tokens on matching models. Test both GGUF and Q4IQ where supported. Report platform gaps and measure startup and steady-state performance separately.

## Decisions requested from maintainers

1. Which defaults and existing script behaviors must remain stable? Where should backend-specific defaults live?
2. Should the first change focus on shared argument resolution and dry-run output, leaving profiles for later?
3. Is a small optional TOML file useful, or would CLI flags and another existing format better fit the supported Python versions?
4. Which cases should permit automatic selection, and which should require an explicit path or capability?
