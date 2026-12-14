# RFC — Configuration and launch design for qwen4_fast

[Join the upstream discussion in #37](https://github.com/chenwainuo/qwen4_fast/issues/37)

## Phase 1 review

Following [the maintainer's feedback](https://github.com/chenwainuo/qwen4_fast/issues/37#issuecomment-7686637856), Phase 1 is split into three independent PRs against upstream `main`. Please start with the resolver. Each PR can be tested on its own branch. For the CUDA IQ examples, set `TRUNK` to a local GGUF or Q4IQ path.

| PR | What to check on that branch |
|---|---|
| [#40 · Shared resolver and preview](https://github.com/chenwainuo/qwen4_fast/pull/40) | Run `python3 tools/serve.py --dry-run --json` and compare the built-in worker's `argv` with your usual launch. |
| [#41 · CUDA IQ prefill size](https://github.com/chenwainuo/qwen4_fast/pull/41) | Launch with `python3 tools/serve.py --iq-model "$TRUNK" --max-seq 16384 --pf-chunk 8192` and check the engine log for `pf_chunk=8192`. |
| [#42 · Foreground CLI](https://github.com/chenwainuo/qwen4_fast/pull/42) | Compare `qwen4 serve --help` with `python3 tools/serve.py --help` using a CLI installed from this branch. |

The following preview requires all three changes together.

```sh
qwen4 serve --iq-model "$TRUNK" --max-seq 16384 --pf-chunk 8192 --dry-run --json
```

Check that `model` points to your file and `pf_chunk` is `8192`. Omit the override to leave the size on `auto` until the engine starts. Please report any mismatch with a redacted command and the expected settings.

**Scope of the RFC.** The design below goes beyond Phase 1. The server currently uses `--iq-model` and `--max-seq`. General `--model`, `--ctx-size`, TOML profiles, richer status and daemon reuse checks are proposals. Native worker flags have their own spelling.

**中文摘要**　第一阶段已拆成三个独立 PR，分别提供启动预览、CUDA IQ 预填充分块设置和前台服务入口。上面的组合命令需要同时包含三项改动。下文保留完整设计，配置文件、图形界面和守护进程复用检查仍待讨论。

## Why now, and why upstream first?

We caught a real configuration mismatch while testing. A script named for a GGUF trunk and an 8192-token prefill chunk still launched Q4IQ with a 4096-token chunk. Both values were valid. The service could answer requests and a benchmark could finish without anyone noticing that it measured the wrong setup.

The project is young enough to agree on these conventions while relatively few scripts and integrations depend on them. Each additional backend, model format, installer and user workflow makes a later transition harder. A fork-only rewrite would also give us two implementations to reconcile every time upstream changes hardware defaults or asset discovery. We would rather settle the behavior together now and implement small, compatible pieces later.

[Direct GGUF loading in PR #36](https://github.com/chenwainuo/qwen4_fast/pull/36) motivates the example. The launch design can be reviewed independently. A Q4IQ-only user benefits from seeing the actual PLE, context size and prefill chunk just as much.

| For a quick review | Sections |
|---|---|
| What changes for someone running an existing model? | 1–3 and 12 |
| Which flags, paths and defaults apply? | 4–8 |
| What exactly would the server execute? | 9–11 |
| What should ship first, and how do we know it works? | 13–15 |

<details>
<summary>Jump to any of the 15 sections</summary>

1. [Which files do I actually need?](#1-which-files-do-i-actually-need)
2. [Where ambiguity enters today](#2-where-ambiguity-enters-today)
3. [Proposed user experience](#3-proposed-user-experience)
4. [Separate assets, runtime and service settings](#4-separate-assets-runtime-and-service-settings)
5. [A directory convention users can ignore](#5-a-directory-convention-users-can-ignore)
6. [A complete example with one base file](#6-a-complete-example-with-one-base-file)
7. [Deterministic precedence, including how to turn something off](#7-deterministic-precedence-including-how-to-turn-something-off)
8. [Replace copied scripts with small, independent experiments](#8-replace-copied-scripts-with-small-independent-experiments)
9. [What exactly runs behind the CLI?](#9-what-exactly-runs-behind-the-cli)
10. [Selection, capability checks and failure behavior](#10-selection-capability-checks-and-failure-behavior)
11. [Preview, actual status and daemon reuse](#11-preview-actual-status-and-daemon-reuse)
12. [Migration without breaking existing users](#12-migration-without-breaking-existing-users)
13. [Future model resources and backends](#13-future-model-resources-and-backends)
14. [Suggested implementation sequence and acceptance tests](#14-suggested-implementation-sequence-and-acceptance-tests)
15. [Decisions for upstream](#15-decisions-for-upstream)

</details>

## 1. Which files do I actually need?

**Today.** The CUDA IQ backend can load a GGUF trunk directly through the loader merged in [#36](https://github.com/chenwainuo/qwen4_fast/pull/36). The table distinguishes assets needed by a capability from paths chosen by the default server command.

| Asset | Used by | When needed | Proposed handling |
|---|---|---|---|
| GGUF or `qwen4_iq.q4iq` | Native target model | One trunk per instance | Use the supplied file in place. Detect the container from its header. |
| `tokenizer-compat/` | Python text service | Text to token IDs and back | Allow an explicit directory. A native IDs-only run does not need the Python tokenizer. |
| N-gram GGUF | PLE lookup | Required by this CUDA IQ path | Choose one compatible table, e.g. IQ4_NL, Q8_0 or BF16. Its precision is independent of the trunk. |
| `dflash2_q4.q4iq` | DFlash2 and hybrid | Required for these modes | Load when the service offers those modes. Omit for a strictly nospec-only launch. |
| `cvec.q4iq` | Control vector | Only on explicit opt-in | Never enable because a file happens to exist. |
| `expert_profile_q4ep.bin` | Expert placement | Optional, particularly useful on smaller cards | Preserve compatible defaults and allow an explicit file. |
| `mmproj-F16.gguf` | Vision | Image or video input | Choose the projector and the encoder device separately. |

For the [tested IQ3_XXS export](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/blob/5ad37d0645bfce69cab202c1077fad1243e25bed/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf), shard 1 contains the 40-layer trunk and the external table supplies PLE. Other exports may spread required tensors across shards. A working GGUF deployment can still use a Q4IQ draft. Keep those companion files until their replacements have been verified.

The fork's [current builder](https://github.com/skygunner/qwen4_fast/blob/d5270f2552b4351096101f257c5989eef6e373b9/tools/serve.py#L565-L590) still supplies a draft and a PLE path under `iq3_xxs/`. An explicit native command can point to files elsewhere. The [engine loads CVEC conditionally and reads PLE separately](https://github.com/skygunner/qwen4_fast/blob/d5270f2552b4351096101f257c5989eef6e373b9/csrc/engine_iq.cu#L1335-L1359). A model directory is a useful lookup convention, never a reliable description of every asset.

## 2. Where ambiguity enters today

**Original RFC baseline** — [scaffold.py](https://github.com/chenwainuo/qwen4_fast/blob/647a9a616fe119fe7f925e8bbd88ac7c405d5cf4/tools/scaffold.py#L836-L883) and [serve.py](https://github.com/chenwainuo/qwen4_fast/blob/647a9a616fe119fe7f925e8bbd88ac7c405d5cf4/tools/serve.py#L2817-L2845).

```mermaid
flowchart TD
    S["Shell script with paths and flags"] --> P["serve.py"]
    C["qwen4 CLI / scaffold.py"] --> R{"Warm server found?"}
    R -->|Yes| W["Reuse running service"]
    R -->|No| P
    P --> T["Resolve tokenizer separately"]
    T --> Q{"Custom engine command?"}
    Q -->|No| A["Build arguments from track, files and GPU"]
    Q -->|Yes| B["Split the supplied command string"]
    A --> E["Native engine parses arguments"]
    B --> E
    E --> L["Load weights and select device layout"]
```

| Setting in a custom script | Actual owner | What can go wrong |
|---|---|---|
| `iq="$models/iq3_xxs"` | Shell | A directory variable says nothing about the trunk selected later. |
| `--models-dir` | Server | Still locates the tokenizer even when the engine gets an absolute model path. |
| `--track iq3_xxs` | Normal server builder and status metadata | A custom command bypasses model selection. A reported track can disagree with the file. |
| `--model` inside `--engine-cmd` | Native engine | This is the operative trunk path. Deleting it may expose an unrelated native default. |
| `--mode hybrid` | Server request default | The [IQ worker can fall back to ordinary decoding](https://github.com/skygunner/qwen4_fast/blob/d5270f2552b4351096101f257c5989eef6e373b9/csrc/engine_iq.cu#L4577-L4582) when no draft was loaded. |
| Script name | Human convention | Does not set or validate any of these options. |

A track currently helps bundle discovery, backend choice and resource defaults. A model can have IQ3_XXS experts, a BF16 table, a Q4 draft and an FP16 projector. No single track can describe that combination accurately.

Even a modest test matrix of 5 trunk variants × 3 PLE precisions × 2 I/O modes × 3 context sizes × 2 chunk sizes × 3 decode modes × 2 vision settings has 1,080 possible combinations before compatibility filtering. Each experiment should change one setting without copying the rest of the command.

## 3. Proposed user experience

**One place to specify each choice.** Let the user name files, select a runtime policy and decide how to expose the service. CLI, server and benchmarks share the same resolution rules. Native executables remain independently usable.

```sh
# Use a configured default
qwen4 serve

# Reuse a local file with previously configured companion assets
qwen4 serve --model /models/qwen4.gguf

# Choose a base file explicitly
qwen4 serve --config ~/qwen4.toml

# Change just one variable and inspect the launch
qwen4 serve --profile coding --pf-chunk 8192 --dry-run

# Fully explicit inputs can come from different drives
qwen4 serve --model /models/qwen4.gguf --tokenizer /assets/tokenizer \
  --ple /data/ngram-BF16.gguf --draft /assets/dflash2_q4.q4iq \
  --ctx-size 128k --pf-chunk 8192 --ple-io direct --mode hybrid
```

A one-file invocation succeeds only if companion assets can be found unambiguously. If an asset is missing, name it and show the exact option that supplies it. Selecting a local model never triggers an implicit download, copy, conversion or directory migration.

```mermaid
flowchart TD
    A["CLI, server, chat or benchmark"] --> B["Resolve settings once"]
    B --> D["Check files and requested capabilities"]
    D --> E{"Valid plan?"}
    E -->|No| F["Explain conflict and correction"]
    E -->|Yes| G{"Preview only?"}
    G -->|Yes| H["Redacted plan with value sources"]
    G -->|No| I["Server settings and native argument list"]
    I --> J["Launch or verify a matching service"]
    J --> K["Report actual loaded assets and capabilities"]
```

## 4. Separate assets, runtime and service settings

The table proposes field ownership. Spelling is open for review. Reuse familiar flags where possible. The last column describes the CUDA IQ example, so other backends need only advertise options they support.

### Asset selection

| Public option | Config key | Consumer or native argument |
|---|---|---|
| `--model` | `model.path` | `--model`. Treat an explicitly selected model as authoritative. |
| `--tokenizer` | `model.tokenizer` | Python tokenizer only |
| `--ple` | `model.ple` | `--ple-gguf` |
| `--draft` | `model.draft` | `--dflash` for a supported DFlash2 pack |
| `--mmproj` | `model.mmproj` | `--mmproj` |
| `--cvec` | `model.cvec` | `--cvec`, opt-in |
| `--expert-profile` | `model.expert_profile` | `--expert-profile`, distinct from a launch profile |

### Runtime policy

| Public option | Config key | Proposed meaning |
|---|---|---|
| `--backend` | `engine.backend` | `auto`, `cuda-iq`, `cuda-nvfp4` or `metal`. Select a compatible executable. |
| `--ctx-size` | `engine.ctx_size` | Positive token count. CLI `128k` means 131072. Emit `--max-seq 131072`. |
| `--kv` | `engine.kv` | `auto` or a supported type. Validate on the selected backend. |
| `--pf-chunk` | `engine.pf_chunk` | IQ example accepts 4096 or 8192. Do not silently round. |
| `--vram-reserve-mb` | `engine.vram_reserve_mb` | Forward the native memory budget option. |
| `--prefix-cache-slots` | `engine.prefix_cache_slots` | Zero disables the cache. Preserve explicit zero. |
| `--mode` | `speculation.mode` | `auto`, `nospec`, `dflash2` or `hybrid`. Sets the request default in server mode. |
| `--ple-io` | `ple.io` | `auto`, `ram` or `direct`. Direct requires backend and OS support. |
| `--ple-cache-rows` | `ple.cache_rows` | `--ple-direct-cache` for direct I/O |
| `--ple-prefetch` / `--no-ple-prefetch` | `ple.prefetch` | Forward a real Boolean, including false. |
| `--vision-device` | `vision.device` | `auto`, `cpu` or `gpu` with compatible projector. IQ uses `--vision-cpu` for CPU encoding. |

### Service and launch controls

| Public option | Config key or scope | Responsibility |
|---|---|---|
| `--host`, `--port` | `server.host`, `server.port` | Bind the HTTP listener. Keep loopback as the default. |
| `--model-id` | `server.model_id` | Public API name. Never use it as a weight path or identity check. |
| `--api-key` / `QWEN4_API_KEY` | Existing secret input | Preserve authentication rules. Prefer the environment. Exclude secrets from profiles and diagnostics. |
| `--log-level` | `server.log_level` | Service logging verbosity |
| `--config`, `--profile` | Invocation only | Select the base and optional overlay. Do not recursively select more files. |
| Existing sampling and thinking flags | Existing service defaults | Retain request-level behavior and capability checks. Do not pass prompts or request settings through model discovery. |

## 5. A directory convention users can ignore

Proposed optional layout for a fresh installation:

```text
~/.qwen4_fast/
├── config.toml
├── profiles/
│   ├── coding.toml
│   └── long-context.toml
├── models/Qwen4-35B-A3B/
│   ├── tokenizer/
│   ├── weights/      qwen4-IQ3_XXS.gguf, qwen4-IQ4_XS.gguf, qwen4_iq.q4iq
│   ├── ple/          ngram-IQ4_NL.gguf, ngram-Q8_0.gguf, ngram-BF16.gguf
│   ├── draft/        dflash2_q4.q4iq
│   ├── vision/       mmproj-F16.gguf
│   └── auxiliary/    cvec.q4iq, expert_profile_q4ep.bin
└── logs/
```

Group compatible assets by model family so variants can share them. Existing `models/iq3_xxs/`, `models/ud_iq4_xs/` and `tokenizer-compat/` remain valid. Mixed layouts work. For instance, keep weights on NVMe, PLE on another SSD and draft and tokenizer under the current installation. No symlinks required.

Discovery should be bounded to configured roots and known layouts. Never search an entire home directory or choose the first arbitrary GGUF. A PLE table, a vision projector and a trunk can all end in `.gguf`. Changing the trunk triggers a compatibility check for retained companions.

## 6. A complete example with one base file

We propose TOML for comments and typed values. Python 3.11+ provides `tomllib`. Confirm the project's supported Python floor first. JSON would work with older Python versions without adding a runtime dependency. Choose one format. The resolver can ship before a file format is chosen.

The following example assumes Linux CUDA IQ with compatible files. It demonstrates the original BF16 direct-I/O and CPU vision use case. Hardware capacity still needs verification at launch.

```toml
# ~/.qwen4_fast/config.toml
[model]
path = "/models/qwen4-IQ3_XXS.gguf"
tokenizer = "~/.qwen4_fast/models/tokenizer-compat"
ple = "/data/ngram-BF16.gguf"
draft = "~/.qwen4_fast/models/iq3_xxs/dflash2_q4.q4iq"
mmproj = "/assets/mmproj-F16.gguf"
expert_profile = "/assets/expert_profile_q4ep.bin"
# cvec = "/assets/cvec.q4iq"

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

An explicit `--config ~/qwen4.toml` replaces the base file for that invocation. A missing explicitly named file is an error. Preserve existing initial behavior when no new configuration was supplied. Keep legacy entry points on their existing defaults unless the user opts into this resolver. Never auto-load an arbitrary configuration from a project's working directory.

## 7. Deterministic precedence, including how to turn something off

**Proposed rule** — resolve each key independently. The first explicit value in the following order wins. A parser default must never overwrite a user-supplied value.

```mermaid
flowchart TD
    CLI["1. Explicit CLI value"] -->|Absent| Profile["2. Selected profile"]
    Profile -->|Absent| Base["3. Selected base file"]
    Base -->|Absent| Env["4. Supported legacy environment fallback"]
    Env -->|Absent| Auto["5. Existing defaults or discovery"]
    CLI -->|Set| Winner["Value plus source"]
    Profile -->|Set| Winner
    Base -->|Set| Winner
    Env -->|Set| Winner
    Auto --> Winner
    Winner --> Validate["Validate the combined choices"]
```

- Normalize aliases and units before comparison. Different spellings of the same value agree. Conflicting values at the same level produce an error listing both options. Across levels, the higher priority wins.
- Omitted, false and zero are different. An explicit `auto` asks the resolver to choose again. For optional inherited resources, propose `--no-vision` and `--no-cvec` to disable those features and their dependent settings together. Required assets cannot be cleared.
- Only honor environment inputs already supported by the invoked entry point. Keep credential handling separate. A CLI key or `QWEN4_API_KEY` must never appear in a plan. Preserve existing precedence for legacy-only invocations.
- Expand a leading `~`. Resolve relative CLI paths from the original invocation directory, and file values from the directory of the file that supplied each value. Resolve paths before launching a daemon with a different working directory. Never run shell substitutions from a profile.
- Reject unknown fields with their file location and a suggested valid name. An invalid explicit choice must not fall through to a different model, precision or backend.

**Worked example.** Assume the base in Section 6 and this overlay.

```toml
# ~/.qwen4_fast/profiles/coding.toml
[engine]
pf_chunk = 8192
prefix_cache_slots = 2

[ple]
prefetch = false
```

```sh
qwen4 serve --profile coding --pf-chunk 4096 --prefix-cache-slots 0 --dry-run
```

| Key | Base | Profile | CLI | Effective result |
|---|---:|---:|---:|---|
| `engine.pf_chunk` | 4096 | 8192 | 4096 | 4096 from CLI |
| `engine.prefix_cache_slots` | 4 | 2 | 0 | 0 from CLI, disabled |
| `ple.prefetch` | true | false | omitted | false from profile |
| `ple.cache_rows` | 524288 | omitted | omitted | 524288 from base |
| `model.ple` | BF16 file | omitted | omitted | BF16 file from base |

## 8. Replace copied scripts with small, independent experiments

A profile is a named overlay, separate from the binary `--expert-profile`. Resolve `--profile coding` to `profiles/coding.toml` next to the selected base. Load at most one overlay. No profile chains, environment templates or additional profile database.

Three alternative examples follow. Each applies to the base in Section 6 independently.

```toml
# profiles/fast.toml
[model]
ple = "/data/ngram-IQ4_NL.gguf"

[engine]
ctx_size = 65536

[ple]
io = "ram"
```

```toml
# profiles/quality.toml
[model]
ple = "/data/ngram-BF16.gguf"

[ple]
io = "direct"
cache_rows = 524288
prefetch = true
```

```toml
# profiles/long-context.toml
[engine]
ctx_size = 131072
pf_chunk = 8192
kv = "int8"
```

A switch to RAM makes inherited direct-only settings inactive. The plan should say why it omitted them. If **the same invocation explicitly requests both** RAM and direct-only tuning, report the conflict instead of discarding a newly supplied option. An explicit `--ple-io ram --ple-prefetch` is one such error. Apply the same principle to disabled vision and inherited projector settings. A profile name such as `quality` is a user label, not a claim about measured accuracy.

| Experiment | Proposed command |
|---|---|
| Run the original BF16 direct case at 8192 | `qwen4 serve --profile quality --pf-chunk 8192` |
| Swap only the table | `qwen4 serve --ple /data/ngram-Q8_0.gguf` |
| Run without the draft | `qwen4 serve --mode nospec` for a nospec-only service |
| Reuse a Q4IQ pack | `qwen4 serve --model /models/qwen4_iq.q4iq` |
| Compare chunk sizes | `qwen4 bench --profile quality --pf-chunk 4096` then the same command with `8192` |

The benchmark should record the resolved plan and the active settings alongside results. A comparison labeled “chunk size only” should flag any other changed launch-critical inputs.

## 9. What exactly runs behind the CLI?

A small shared module such as `tools/launch_config.py` could replace duplicate decisions in launcher scripts. Keep Python in charge of configuration and HTTP, and native engines in charge of loading, allocation and computation. No new long-running process is needed.

```mermaid
flowchart TD
    CLI["qwen4 CLI"] --> Input["Shared resolver"]
    Serve["Direct serve.py invocation"] --> Input
    Bench["Benchmark harness"] --> Input
    Input --> Plan["Effective settings and value sources"]
    Plan --> Server["Python service and tokenizer"]
    Plan --> Args["Build native argv for selected backend"]
    Args --> IQ["CUDA IQ"]
    Args --> BW["Blackwell"]
    Args --> Metal["Metal"]
    Server --> Worker["Existing worker protocol"]
    Worker --> Engine["One selected native process"]
    IQ --> Engine
    BW --> Engine
    Metal --> Engine
```

| Proposed step | Input | Output and responsibility |
|---|---|---|
| `load_config()` | Explicit options, selected files, supported environment | Normalized keys, values and sources. No model loading. |
| `resolve_assets()` | Paths and known installation roots | Concrete asset paths, missing or ambiguous candidates, available header metadata. |
| `validate_config()` | Combined settings and backend capabilities | Errors, documented automatic choices and deferred hardware checks. |
| `build_engine_args()` | Validated plan for one backend | Executable and argument list, separate from server-only settings. |

Possible data shapes for discussion, with other fields omitted for readability:

```python
@dataclass
class ModelAssets:
    model: Path
    tokenizer: Optional[Path]
    ple: Optional[Path]
    draft: Optional[Path] = None
    mmproj: Optional[Path] = None
    cvec: Optional[Path] = None
    expert_profile: Optional[Path] = None

@dataclass
class EngineConfig:
    backend: str
    ctx_size: int
    kv: str
    pf_chunk: int
    mode: str
```

These structures represent resolved settings. Parse optional inputs separately so defaults never obscure whether a value was supplied. For an in-process launch, resolve once at the service entry point. For existing subprocess boundaries, use the same resolver on either side for preflight and startup. A wrapper forwards only the user's selections and explicit overrides, without filling in competing defaults. Where daemon reuse requires a comparison, call the same resolver and verify the active plan.

### End-to-end trace of the original example

Assume the base in Section 6, `HOME=/home/alex`, a CUDA IQ host and the command below. The only override is `pf_chunk`. No profile is selected.

```sh
qwen4 serve --pf-chunk 8192 --print-engine-cmd
```

Python keeps the tokenizer path, loopback bind, port, API name, authentication and default request mode. For the mapped fields, the rendered POSIX command would be:

```sh
./qwen4_fast_iq --serve-stdin \
  --model /models/qwen4-IQ3_XXS.gguf \
  --ple-gguf /data/ngram-BF16.gguf \
  --dflash /home/alex/.qwen4_fast/models/iq3_xxs/dflash2_q4.q4iq \
  --mmproj /assets/mmproj-F16.gguf --vision-cpu \
  --expert-profile /assets/expert_profile_q4ep.bin \
  --max-seq 131072 --kv int8 --pf-chunk 8192 \
  --vram-reserve-mb 192 --prefix-cache-slots 4 \
  --ple-io direct --ple-direct-cache 524288 --ple-prefetch
```

Sampling capabilities may add their own existing flags. Hybrid is the service's default for generation requests over the worker protocol. It does not need to be inferred from the filename. Launch the real child with `subprocess.Popen(argv)` and no shell. The copyable form is a display feature. For example, `D:\Shared Models\Qwen4.gguf` remains one argument even when the path contains spaces.

Native users can continue to invoke a binary directly. Native validation must remain intact because direct launches bypass Python. Avoid porting kernel-specific VRAM arithmetic or an entire GGUF parser to Python solely for preview.

## 10. Selection, capability checks and failure behavior

For the new interface, reserve fallback for `auto`. Preserve legacy behavior in the migration period. The table is a proposed policy for review.

| Input or condition | Proposed decision |
|---|---|
| Compatible GGUF v3 trunk | Inspect available header and tensor facts. Choose a backend that actually supports this export. Use the live loader on CUDA IQ. |
| Q4IQ trunk | Use a compatible existing packed reader. Do not infer CUDA from the extension alone. |
| Q4B trunk | Check support in the dedicated compatible backend and hardware before launch. |
| Mixed types, unknown quantization or misleading name | Report verified types or “unknown”. Never fabricate a single quant from the directory. |
| Multiple supported backends | Honor an explicit compatible choice. Otherwise follow documented platform defaults and show the reason. |
| Missing explicit path | Stop with the option, source and missing file. Do not silently substitute the installed pack. |
| Several matching local models with no configured default | List bounded candidates and ask for `--model`. Never guess by modification time. |
| Split export missing a required tensor | Identify the missing tensor or applicable shard. Do not reject an otherwise complete trunk solely because it has a split filename. |
| `mode=auto` with a compatible draft | Prefer hybrid if supported by this backend. Report selected capability. |
| `mode=auto` with no draft | Use nospec and explain why. |
| Explicit hybrid or DFlash2 without a compatible draft | Stop and suggest `--draft PATH` or `--mode nospec`. |
| Explicit nospec-only service | Skip inherited draft loading and reject unsupported speculative requests. If request switching is enabled, declare supported modes and load their prerequisites. |
| Vision off or no projector selected | Text-only service. A forced vision device without a projector requires a correction. |
| Explicit direct I/O on an unsupported platform | Explain the limitation and suggest RAM. Under auto, use only supported defaults. |
| Insufficient VRAM or incompatible tensors | Native initialization remains authoritative. Surface its reason and avoid silently changing an explicit context size. |

Two example diagnostics:

```text
Cannot enable hybrid. No compatible draft was found.
  Source  config.toml [speculation].mode
  Fix     supply --draft PATH or choose --mode nospec

Conflicting context limits at the command line.
  --ctx-size 128k resolves to 131072
  --max-seq 65536 resolves to 65536
  Fix     keep one value
```

## 11. Preview, actual status and daemon reuse

### Before launch

`--dry-run` should read only configuration, directory entries, lightweight metadata and available device inventory. It must not load weight payloads, initialize CUDA, bind ports, start a worker, download files or modify client settings. If metadata requires the engine, print “pending native validation”. Keep unknown values visible.

Phase 1 uses a flat JSON object with `schema_version: 1` and `phase: "plan"`. It reports `backend`, `model`, `ple`, `draft`, `max_seq`, `kv` and `pf_chunk` at the top level. Custom commands hide their arguments and model paths. Validation errors appear in `errors` with a nonzero exit status.

The following text and nested JSON illustrate a possible later design with profiles and header inspection.

```text
$ qwen4 serve --pf-chunk 8192 --dry-run
PLAN   No engine started
  Trunk       /models/qwen4-IQ3_XXS.gguf      base file
  Container   GGUF v3, live loading           header
  Backend     CUDA IQ                         auto, supported candidate
  Tokenizer   /home/alex/.qwen4_fast/models/tokenizer-compat
  PLE         BF16 / direct / 524288 rows / prefetch on
  Draft       DFlash2 Q4IQ                    base file
  Decoding    hybrid                          service request default
  Vision      CPU, mmproj-F16.gguf            base file
  CVEC        disabled
  Context     131072 tokens, INT8 KV          base file
  Chunk       8192                            CLI overrides base 4096
  Prefix      4 slots
  Listen      127.0.0.1 port 8080
  Allocation  pending native validation
```

Proposed excerpt of `--dry-run --json` for the same launch:

```json
{
  "phase": "plan",
  "backend": {"value": "cuda-iq", "source": "auto"},
  "engine": {
    "pf_chunk": {"value": 8192, "source": "cli", "overrode": 4096},
    "ctx_size": {"value": 131072, "source": "base"}
  },
  "pending": ["native_tensor_validation", "device_allocation"]
}
```

A failed preview returns a nonzero exit status with actionable errors. Success means the available checks passed. It cannot guarantee the model fits. `--print-engine-cmd` renders a redacted native command for the target shell and exits. Never echo credentials, raw custom command strings containing secrets, prompts or tokens in diagnostics.

### After launch

`qwen4 status --json` should report actual backend, loaded trunk, enabled features, context, effective KV type, prefill chunk and available memory or residency counters when the engine supplies them. `qwen4 doctor --json` should report relevant versions, dependencies, missing assets and mismatches. Offer a shareable view with local user paths redacted. Keep detailed status local or authenticated and leave public liveness minimal.

### A warm service is useful only if it matches the request

```mermaid
flowchart TD
    P["Resolve requested launch"] --> H{"Port in use?"}
    H -->|No| Start["Start service"]
    H -->|Other| Busy["Busy port or auto-port"]
    H -->|qwen4| C{"Identity known?"}
    C -->|No| U["Ask before reuse"]
    C -->|Yes| M{"Settings match?"}
    M -->|Yes| Reuse["Reuse and report"]
    M -->|No| Diff["Show diff and options"]
```

Compare the actual trunk and companion identities, backend, context, KV, PLE policy, chunk, relevant cache settings, supported modes and service options that cannot change per request. Start with normalized paths and available file identity or version metadata. Avoid hashing tens of gigabytes on every connection. A public model ID alone is insufficient. Display unknown identity if verification is impossible.

For example, if a running process reports Q4IQ and 4096 while the user requested GGUF and 8192, show both differences. Do not send benchmark requests to it. Do not stop an unrelated, unverified or busy process automatically. Retain the existing safety checks for an explicitly requested restart.

### Client discovery after launch

Two nearly identical picker entries can point to one local port. In an OpenCode session the agent read a screenshot, the client profile declared text input only, and the engine logged no visual work despite a loaded projector. HTTP success alone cannot tell us which model ran or whether it received the picture.

```mermaid
flowchart LR
    A[Running service] --> B[Discover identity and capabilities]
    B --> C{Matches profile?}
    C -->|Yes| D[Preview client changes]
    C -->|No or unknown| E[Resolve mismatch]
    D --> F[Explicit apply with backup]
```

| Field | Proposed behavior |
|---|---|
| Provider and label | Separate providers by engine. Distinguish the local selection key, API model ID and display name. Include variant, quantization, context and enabled features in the picker. |
| Loaded identity | Read IDs from `/v1/models` and active capabilities from `/api/v1/models` where available. Extend runtime status with engine, build, loaded variant and quantization when verifiable. A generic ID or filename alone cannot establish identity. |
| Capabilities | Advertise image input when the route supports it and the projector is ready. Report tools and reasoning levels separately. Recheck after restart or model swap. |
| Limits | Distinguish context, default total output and thinking budget. For example, 131072 context, 65536 default output and 16384 thinking. Clients can override defaults. Preserve intentional lower client limits. |
| Authentication | Report whether loopback requires a key. Offer opt-in local key enforcement and keep remote inference authenticated. Exclude secrets and private model paths from public metadata. |

**Routing proposal.** Publish a canonical model ID and accepted aliases. Allow pinning the loaded model or using an explicit “current model” alias. Keep legacy aliases. Warn on an unknown ID in compatibility mode and offer strict mode returning HTTP 404 with `model_not_found` before generation. Use the same rules for Chat Completions, Responses and Messages. Selecting a label cannot switch weights. Flag shared URLs and verify the active engine before syncing.

**Optional client update.** Extend the connection workflow with a read-only comparison, for example `qwen4 connect opencode --preview`, and an explicit apply action shared with the [GUI proposal](https://github.com/chenwainuo/qwen4_fast/issues/38). Redact credentials, preserve unrelated entries, defaults and variants, and refresh the diff if the file changed. Back up, validate, write atomically and verify the client lists the result. Launch alone never changes client files.

**Acceptance example.** Switch a shared endpoint from a text-only profile to a vision profile. Detect stale capabilities and preview the exact entry. After apply, verify a direct image and an agent screenshot reach vision processing. Repeat with the projector disabled. Distinguish missing client input from media filtered by the API adapter. A second identical sync produces no diff.

## 12. Migration without breaking existing users

Keep old entry points and add explicit mappings only where needed. The proposed names below can change without changing ownership or precedence.

| Existing input | Proposed interpretation | Compatibility promise |
|---|---|---|
| `python tools/serve.py` and installed CLI commands | Call the shared resolver internally | Preserve the current defaults for legacy-only launches. |
| `--models-dir` | Search root for known assets | An explicitly selected file still wins. |
| `--track iq3_xxs` or `ud_iq4_xs` | Legacy discovery and sizing hints | Preserve existing track-specific KV and placement heuristics. Identify metadata separately from hints. |
| Server `--iq-model` from #36 | CUDA IQ shortcut for a proposed general `--model` | Preserve its backend restriction and existing validation. |
| `--max-seq` | Same context field as proposed `--ctx-size` | Keep native spelling and support existing server invocations. |
| Native `--ple-gguf` and `--dflash` | Same resources as proposed `--ple` and `--draft` | Keep native flags. Reusing those exact spellings at the public layer is also viable. |
| Native `--vision-cpu` | CPU vision encoding | Preserve the native flag. A public alias can map to `--vision-device cpu`. |
| `--engine-cmd` | Complete expert override | Preserve command ownership. Do not inject a second model, PLE or draft. |
| Existing Q4IQ packs and old directories | Existing compatible reader and discovery | No forced conversion, renaming or moving files. |
| Existing scripts and customer automation | Continue to run | No removal schedule until maintainers agree and migration examples exist. |

### Exact boundary for custom commands

The server still owns tokenizer, listener, authentication, API name and request defaults. With a legacy custom command, preserve the supplied executable and arguments. If the new interface explicitly supplies a competing native setting such as `--model` alongside `--engine-cmd`, fail with a clear choice. Do not merge inherited native profile values into a custom command. Report which settings are bypassed. Keep existing valid legacy combinations working.

Custom wrappers may hide the actual model. Preview should say “custom, unverified” rather than inventing the active quantization from a track. Existing shell scripts can migrate one at a time.

### Before and after

Representative legacy launch, with the long native command abbreviated to the fields being migrated:

```sh
python3 tools/serve.py --models-dir ./models --track iq3_xxs --mode hybrid \
  --engine-cmd "./qwen4_fast_iq --serve-stdin --model ./models/iq3_xxs/qwen4_iq.q4iq --dflash ./models/iq3_xxs/dflash2_q4.q4iq --ple-gguf /data/ngram-BF16.gguf --ple-io direct --pf-chunk 4096"
```

Proposed equivalent selection of those same fields, with other settings held constant:

```sh
qwen4 serve --models-dir ./models --model ./models/iq3_xxs/qwen4_iq.q4iq \
  --draft ./models/iq3_xxs/dflash2_q4.q4iq --ple /data/ngram-BF16.gguf \
  --ple-io direct --pf-chunk 4096 --mode hybrid
```

Move common values into the base file when convenient. To reproduce the intended GGUF experiment, switch **only** the trunk and chunk, inspect the plan, then launch:

```sh
qwen4 serve --model /models/qwen4-IQ3_XXS.gguf --pf-chunk 8192 --dry-run
qwen4 serve --model /models/qwen4-IQ3_XXS.gguf --pf-chunk 8192
```

The last pair assumes the remaining assets and runtime settings in Section 6. A migration test should compare the generated arguments before changing the two experimental variables.

## 13. Future model resources and backends

The long-term goal is a short launch command when the model or installation supplies enough information. Avoid adding machinery for formats the engine cannot yet consume.

| Candidate | Evidence needed before enabling it | Behavior in the meantime |
|---|---|---|
| Embedded tokenizer and chat template | Token ID, special token, tool-call and template parity with the supported tokenizer | Continue to accept external tokenizer directories. |
| Embedded PLE | Required tensors, dimensions, quantization, offsets and I/O behavior verified | Use an explicit or known compatible external table. |
| GGUF draft | Supported draft architecture, vocabulary and speculative parity | Keep the Q4IQ DFlash2 pack. |
| Optional MTP tensors | A separate verified MTP implementation and explicit mode semantics | Do not treat MTP as DFlash2 or select it automatically. |
| Vision and control vectors | Compatible projector and explicit behavior selection | Preserve opt-in controls. |
| Additional backends or multi-session serving | Backend capability checks and isolation tests | Keep scheduling and session policy out of this RFC's first implementation. |

If embedded resources become available, propose explicit compatible selection first, then verified model-provided assets, then unambiguous installed defaults. Never silently enable optional behavior. The resolver should be able to explain the chosen source. No model registry, migration service or generic plugin framework is required.

## 14. Suggested implementation sequence and acceptance tests

The table is the original roadmap. The agreed Phase 1 scope combines shared resolution, a minimal preview and one CUDA IQ override. The PRs at the top describe the reviewable subset. The wider regression matrix includes future work.

| Phase | Smallest useful change | Review evidence |
|---|---|---|
| P0 | Inventory the flags, defaults and supported environments of existing entry points | Representative legacy commands and their expected effective settings, including custom commands |
| P1 | Share value normalization, asset resolution and validation | Existing launches select the same files and backends. Preserve track-specific sizing. |
| P2 | Expose common advanced flags through the normal server builder | Same effective native argv as a known custom launch, paths with spaces intact |
| P3 | Add one optional base file and one profile only if approved | Tests for priority, relative paths, unknown keys, explicit zero and false |
| P4 | Complete preview, status, doctor and reuse checks | Redacted plans and mismatch tests. A minimal dry run can ship with P1. |
| P5 | Reuse the same behavior in CLI tools, benchmarks and installer discovery | Existing local weights are recognized without a second download. |
| P6 | Publish migration examples and simplify sample scripts | Old scripts still run. Users can change one variable without copying the full command. |
| P7 | Evaluate embedded assets and additional draft formats independently | Separate loader review and model-specific correctness gates |

### Concrete regression matrix

| Case | Expected result |
|---|---|
| Old no-argument launch and old explicit track | Same asset choices and service behavior as the baseline on the same hardware |
| Q4IQ vs matching GGUF | Same effective runtime settings, matching greedy tokens and fixed-seed sampling under supported deterministic conditions |
| Direct BF16 PLE, 8192 chunk and CPU vision | Plan and active report agree with the selected table, chunk and projector device |
| Override one profile key | Unrelated keys remain unchanged. Source is shown for each override. |
| Zero prefix slots and prefetch false | No default or profile re-enables either option. |
| Windows path with spaces and relative config paths | Exactly one argv item per path. A different daemon working directory cannot change the chosen file. |
| Missing draft, ambiguous trunk or incompatible backend | Clear preflight error for explicit requests. Documented choices only for auto. |
| Preview with GPU occupied | No worker process, GPU allocation, port binding, download or client config change |
| Existing daemon using a different model or chunk | Show mismatch. No silent reuse or automatic termination. |
| Legacy custom command with private arguments | Preserve invocation. No secrets in diagnostics or public health output. |
| Benchmark vs service | Compare the same settings. Measure startup, first-token latency, prefill, decode and memory separately. Keep raw measurements and disclose hardware gaps. |

Keep native CLI and Python integration tests separate. Validate each supported platform on available hardware. Label build-only checks clearly. No CUDA kernel, quantization math or scheduling changes are needed to evaluate this design.

## 15. Decisions for upstream

Here is our proposed starting position. Please disagree with individual rows, suggest a simpler option or share one command that must keep working.

| ID | Recommendation | Alternative or trade-off |
|---|---|---|
| D1 | Start with shared resolution, compatibility fixtures and a minimal dry run. | Expose more flags first. Faster initially, but leaves multiple places choosing defaults. |
| D2 | Keep Python responsible for user settings and native code responsible for hardware feasibility. | Ask each engine for more metadata through an explicit inspection mode if preview needs it. |
| D3 | Keep existing names where clear. Add a general `--model` and keep compatible aliases. | Adopt native names throughout and skip most new aliases. Which names matter to your scripts? |
| D4 | Allow automatic fallback only for auto choices in the new interface. | Preserve lenient behavior with warnings for selected legacy workflows. Which ones? |
| D5 | Offer one optional TOML base and one profile after confirming Python support. | CLI-only first, or JSON for older Python without new dependencies. |
| D6 | Verify launch-critical settings before daemon reuse. | For older daemons without enough metadata, require explicit confirmation or another port. |
| D7 | Preserve existing layouts and add no compulsory migration. | Defer even the optional family layout until installer work begins. |
| D8 | Share verified runtime discovery and opt-in client sync with the GUI. | Should unknown model IDs warn by default or require an explicit alias? |

**A useful reply can be short.** For example, “D1 yes, D3 keep `--max-seq`, D5 CLI only for now. Our Windows launcher needs paths with spaces.” Examples from Linux, Windows and macOS users, benchmark authors and people maintaining custom launch scripts would be especially useful.

Please review the [Phase 1 changes](#phase-1-review) first. The remaining decisions can be discussed independently.
