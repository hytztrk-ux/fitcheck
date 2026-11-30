# fitcheck reference

**English** | [Türkçe](reference.tr.md) · [Back to the README](../README.md)

- [Commands](#commands)
- [Global options](#global-options)
- [Verdicts](#verdicts)
- [How the estimate works](#how-the-estimate-works)
- [Hardware detection](#hardware-detection)
- [The catalog](#the-catalog)
- [Measuring speed with bench](#measuring-speed-with-bench)
- [JSON output](#json-output)
- [Exit codes](#exit-codes)
- [Environment variables](#environment-variables)

## Commands

| Command | What it does |
|---|---|
| `fitcheck` | Detects the hardware and prints the recommended models: for each family and main purpose (chat, code, reasoning), the one that gets the best verdict here. |
| `fitcheck list [TEXT]` | Every catalog model with its recommended quantization, memory and verdict. |
| `fitcheck why <MODEL>` | The arithmetic behind one model's verdict, and a table of all its quantizations. |
| `fitcheck hw` | The hardware report: what was detected, where it came from, and what could not be detected. |
| `fitcheck bench` | Measures generation speed against a running Ollama or OpenAI-compatible server. |
| `fitcheck catalog path` | Prints where the user catalog file is looked for, and whether it exists. |
| `fitcheck catalog dump` | Prints the built-in catalog. |
| `fitcheck catalog check <FILE>` | Validates a catalog file as it would be merged into the built-in one, reporting every problem at once. |

`MODEL` can be a catalog id (`llama3.1-8b`), an Ollama tag (`llama3.1:8b`,
`:latest` is ignored) or the full name (`"Llama 3.1 8B Instruct"`), without
regard to case. An unknown name exits with code 1 and suggests similar ids.

### `fitcheck list` options

| Option | Effect |
|---|---|
| `TEXT` | Only models whose id or name contains `TEXT`. |
| `--family <F>` | Only one family: `llama`, `qwen`, `gemma`, `mistral`, `phi`, `deepseek`, `gpt-oss`, or one from your file. |
| `--tag <T>` | Only models with this tag: `chat`, `code`, `reasoning`, `vision`, `moe`. |
| `--verdict <V>` | Only `gpu`, `partial`, `cpu` or `too-large`. |
| `--fits` | Only models that run here (any verdict except too large). |
| `--min-params <B>`, `--max-params <B>` | Parameter range in billions (total parameters). |
| `--quant <Q>` | Evaluate every model at this quantization instead of picking one. Models that do not offer it are left out. |
| `--sort <S>` | `catalog` (default), `size`, `memory`, `name` or `verdict`. |

In the table, `PARAMS` shows `total/active` for mixture-of-experts models.
For a model that is too large, the smallest quantization is shown so you
can see how far off it is.

### `fitcheck why` options

`--quant <Q>` explains that quantization instead of the recommended one.
Without it, the recommended quantization is explained; if nothing fits, the
smallest one.

## Global options

These work with every command.

| Option | Default | Description |
|---|---|---|
| `--ram <GiB>` | detected | Total RAM. Replaces the detected value, for "what if" questions about another machine. |
| `--vram <GiB>` | detected | Replaces the detected GPUs with one GPU of this size. `--vram 0` means no GPU. |
| `--unified` | off | Treat the machine as Apple Silicon: one memory pool. With `--vram`, that is the GPU's share; without it, the macOS default is assumed. |
| `--ctx <TOKENS>` | `8192` | The context length to plan for. A model's own maximum caps it. |
| `--kv-cache <TYPE>` | `f16` | KV cache type: `f16` (2 bytes per value), `q8_0` (1.0625) or `q4_0` (0.5625), as in llama.cpp's `--cache-type-k/v`. |
| `--catalog <FILE>` | – | Merge this file into the built-in catalog, instead of the user catalog file. |
| `--builtin-only` | off | Ignore the user catalog file. |
| `--lang <en\|tr>` | from the environment | Output language. |
| `--json` | off | JSON instead of text. |
| `--no-color` | off | No colors. Colors are also off when the output is not a terminal or `NO_COLOR` is set. |

A note on units: all sizes are in GiB (1024³ bytes). That is also how RAM
and video memory are sold, so a "16 GB" machine is `--ram 16`.

## Verdicts

| Verdict | Meaning |
|---|---|
| **GPU** | Weights, KV cache and overhead fit in the GPU budget. The fastest way to run the model. |
| **partial, N % on GPU** | The KV cache, the overhead and N % of the weights fit on the GPU; the rest of the weights run from RAM on the CPU. It works, but the CPU part sets the pace. |
| **CPU only** | No usable GPU, or so little GPU memory that under 10 % of the weights would fit there; the model runs from RAM. |
| **too large** | Does not fit even when GPU and RAM are combined. |
| **(tight)** | Added when a fit uses over 90 % of the memory it depends on (GPU budget for GPU, RAM budget otherwise), or needs more RAM than is free right now. Other programs, a longer context or a different runtime can push it over. |

## How the estimate works

### Per model and quantization

```text
weights   = params × bits / 8
KV cache  = layers × kv_values × context × bytes_per_value
overhead  = overhead_gib + overhead_fraction × (weights + KV cache)
total     = weights + KV cache + overhead
```

- `params` is the total parameter count. For mixture-of-experts models all
  experts must be in memory, so the total counts, not the active parameters.
- `bits` is the effective bits per weight of the quantization (table below).
- `kv_values` is the number of K and V values cached per layer and token:
  `2 × kv_heads × head_dim` for standard and grouped-query attention, or a
  value given directly in the catalog (DeepSeek-R1: 576, its compressed
  latent cache).
- `context` is `--ctx`, capped at the model's maximum.
- `bytes_per_value` is 2 for an f16 cache, 1.0625 for q8_0, 0.5625 for q4_0.
- `overhead_gib` (0.5) and `overhead_fraction` (0.05) stand for the runtime's
  CUDA/ROCm/Metal context, compute buffers and allocator slack. They are a
  rule of thumb, not a measurement of a particular runtime.

Example, Llama 3.1 8B at Q4_K_M with 8192 tokens of context:

```text
weights   8.03 × 10⁹ × 4.85 / 8                           = 4.53 GiB
KV cache  32 layers × 2048 values × 8192 tokens × 2 bytes = 1.00 GiB
overhead  0.50 GiB + 5 % × (4.53 + 1.00) GiB              = 0.78 GiB
total                                                     = 6.31 GiB
```

### Quantizations

| Name | Bits per weight | Quality label |
|---|---|---|
| `Q2_K` | 3.0 | low |
| `Q3_K_M` | 3.9 | low |
| `MXFP4` | 4.25 | good (only for models that list it: gpt-oss) |
| `Q4_0` | 4.5 | ok |
| `Q4_K_M` | 4.85 | good |
| `Q5_K_M` | 5.7 | high |
| `Q6_K` | 6.6 | high |
| `Q8_0` | 8.5 | near-lossless |
| `F16` | 16.0 | original |

These are effective values for whole GGUF files, including the tensors
llama.cpp keeps at a higher precision. `Q8_0`, `Q4_0` and `F16` follow from
their block layout; the K-quant mixes vary slightly from model to model and
the table uses typical values. Quality labels are a coarse guide, not a
measurement.

### The budget

```text
RAM budget = RAM − max(os_reserve_gib, os_reserve_fraction × RAM)     (2 GiB, 10 %)
GPU budget = Σ (video memory − vram_reserve_gib) over usable GPUs     (0.5 GiB each)
```

- On Linux, a container memory limit (cgroup v1 or v2) lower than the RAM
  replaces the RAM.
- GPUs with less than 2 GiB of dedicated memory are treated as integrated
  graphics and not used.
- With several usable GPUs, their memory is added up.
- On Apple Silicon (unified memory), the GPU budget is the share macOS lets
  the GPU use, at most the RAM budget, and everything counts against RAM.
  fitcheck reads `iogpu.wired_limit_mb` if it is set; otherwise it assumes
  about two thirds of the memory for machines with up to 36 GiB and three
  quarters above, which approximates Metal's recommended working-set size.

### The verdict

1. `total ≤ GPU budget`: **GPU**.
2. Otherwise, with a GPU: the KV cache and the overhead are placed on the
   GPU first, then as large a share of the weights as fits. If that share is
   at least 10 % and the rest fits in the RAM budget: **partial**.
3. Otherwise, if `total ≤ RAM budget`: **CPU only**. (On unified memory:
   if the total fits the RAM budget but not the GPU share, it is partial.)
4. Otherwise: **too large**.

### The recommended quantization

1. Only quantizations that run are considered. Those labelled good, high or
   near-lossless come first; ok and low only when none of those runs; the
   unquantized original only as a last resort.
2. The best verdict wins (GPU, then partial, then CPU), and a comfortable
   fit beats a tight one.
3. On the GPU, the highest quality that fits. With partial offload or on the
   CPU, the smallest of the preferred ones, because there every extra byte
   per token costs speed.

The default view then keeps one model per family and main purpose (the first
tag): the best verdict, then a recommended quality over a fallback, then a
comfortable fit over a tight one, then the larger model.

### Speed

Generating one token reads (roughly) every active weight once, so

```text
tokens per second ≤ memory bandwidth / (active params × bits / 8)
```

`fitcheck why` prints the bytes per token. It does not guess the bandwidth:
real speed also depends on the runtime, the batch size and how a split model
is divided. Use `fitcheck bench`.

## Hardware detection

Detection never fails as a whole: what cannot be found is reported under
"Not detected, or worth knowing" in `fitcheck hw`, and as `hint:` lines in
the default view when it changes how the result should be read.

| | Linux | macOS | Windows |
|---|---|---|---|
| RAM total / available | `/proc/meminfo` (MemTotal, MemAvailable), cgroup `memory.max` | `sysctl hw.memsize`, `vm_stat` (free + inactive + speculative + purgeable pages) | `GlobalMemoryStatusEx` |
| CPU model | `/proc/cpuinfo`, `lscpu` as fallback (ARM) | `sysctl machdep.cpu.brand_string` | `reg query ...\CentralProcessor\0 /v ProcessorNameString` |
| Physical cores | distinct (physical id, core id) pairs in `/proc/cpuinfo` | `sysctl hw.physicalcpu` | not detected |
| SIMD features | CPU feature detection at run time (x86-64: SSE4.2, AVX, AVX2, FMA, F16C, AVX-512F/BW/VNNI; ARM64: NEON, FP16, dot product, I8MM, SVE) | same | same |
| NVIDIA GPUs | `nvidia-smi --query-gpu=...` | – | `nvidia-smi` |
| Other GPUs | `/sys/class/drm/card*/device` (vendor, `mem_info_vram_total`), names from `lspci -mm` | Apple Silicon: unified memory; Intel Macs: `system_profiler SPDisplaysDataType -json` | display adapter class in the registry (`HardwareInformation.qwMemorySize`) |

Notes:

- Helper programs run with a timeout (8 s; 20 s for `system_profiler`).
- If `nvidia-smi` is installed but fails, the error is shown and NVIDIA
  GPUs may be missing; pass `--vram`.
- On Intel Macs the GPU is listed, but common local runtimes do not
  accelerate on it, so the estimate assumes the CPU.
- On x86-64 without AVX2, fitcheck warns that CPU inference will be slow
  and some prebuilt runtimes will not start.
- `FITCHECK_NVIDIA_SMI` can point to an `nvidia-smi` that is not on `PATH`.

## The catalog

The built-in catalog is a TOML file compiled into the binary
(`catalog/models.toml` in the source). It is a snapshot of well-established
open-weight models at the time of the release, and it ages.

### Your own catalog file

fitcheck merges one more file into the built-in catalog:

- the file given with `--catalog FILE` (or `FITCHECK_CATALOG`), or else
- the user catalog: `$XDG_CONFIG_HOME/fitcheck/catalog.toml` (usually
  `~/.config/fitcheck/catalog.toml`) on Linux,
  `~/Library/Application Support/fitcheck/catalog.toml` on macOS,
  `%APPDATA%\fitcheck\catalog.toml` on Windows. `fitcheck catalog path`
  prints it.

Merging works by key: a `[[model]]` with an existing `id` replaces the
built-in entry, a new `id` is added; the same for `[[quant]]` by `name`;
keys under `[estimate]` override one by one. Unknown keys are errors, so
typos are caught. An invalid file stops fitcheck with exit code 2 and a list
of every problem; `fitcheck catalog check FILE` shows the same list.

[`catalog.example.toml`](../catalog.example.toml) is an annotated example.

### Model fields

| Key | Required | Description |
|---|---|---|
| `id` | yes | Lowercase letters, digits, `-`, `.`, `_`. Used on the command line. |
| `name` | yes | Display name. |
| `family` | yes | Used by `--family` and for grouping the default view. |
| `params_b` | yes | Total parameters, in billions. |
| `active_params_b` | for MoE | Parameters used per token, in billions. |
| `context` | yes | Maximum context length in tokens (`max_position_embeddings`). |
| `layers` | yes | `num_hidden_layers`. |
| `kv_heads` | yes¹ | `num_key_value_heads` (or `num_attention_heads` without grouped-query attention). |
| `head_dim` | yes¹ | `head_dim`, or `hidden_size / num_attention_heads`. |
| `kv_values_per_layer` | ¹ | Cached K and V values per layer and token, for other attention types. |
| `vendor`, `license`, `released` | no | Shown by `fitcheck why`. `released` is `YYYY-MM`. |
| `tags` | no | The first tag is the "main purpose" for the default view. |
| `ollama` | no | The Ollama tag; also accepted as a model name. |
| `quants` | no | Restricts the quantizations considered for this model. |
| `note` | no | Shown by `fitcheck why`. |

¹ Either `kv_heads` and `head_dim`, or `kv_values_per_layer`.

Most of these values are in the model's `config.json` on its model page.

### Quantization fields

`name`, `bits` (effective bits per weight, 0.5 to 32), `quality` (`low`,
`ok`, `good`, `high`, `near-lossless` or `original`) and optionally
`only_listed = true` for a quantization that applies only to models naming
it in `quants`.

### Estimate fields

`overhead_gib`, `overhead_fraction`, `os_reserve_gib`, `os_reserve_fraction`,
`vram_reserve_gib`, as described in [the budget](#the-budget).

## Measuring speed with bench

```sh
fitcheck bench -m llama3.2:3b                        # Ollama on the default port
fitcheck bench --url http://127.0.0.1:8080           # llama.cpp's llama-server
fitcheck bench --url http://127.0.0.1:1234 -m qwen3-8b   # LM Studio
```

Without `--url`, fitcheck tries `http://127.0.0.1:11434` (Ollama), `:8080`
(llama.cpp server) and `:1234` (LM Studio) in this order. It detects the API
by asking `/api/tags` (Ollama) and then `/v1/models` (OpenAI-compatible);
`--api ollama|openai` skips the detection. If the server has exactly one
model, `--model` is optional. Ollama names without a tag match `:latest`.

What happens:

1. A warm-up request generating up to 8 tokens, which also makes the
   runtime load the model (`--no-warmup` skips it). Ollama reports the load
   time, which is shown.
2. `--runs` (default 3) streamed requests with the same prompt, each asking
   for `--max-tokens` (default 128) tokens. Ollama uses `/api/generate` with
   `num_predict`; other servers use `/v1/chat/completions` with `max_tokens`
   and `stream_options.include_usage`.
3. The median of the runs is reported.

| Number | How it is measured |
|---|---|
| time to first token | From sending the request to the first streamed text (including reasoning text). Includes prompt processing and, without warm-up, model loading. |
| generation | The server's own figure if it reports one (Ollama: `eval_count / eval_duration`; llama.cpp: `timings.predicted_per_second`). Otherwise fitcheck measures it: tokens after the first, divided by the time between the first and the last streamed token. |
| tokens | The server's count (`eval_count`, `usage.completion_tokens`, `timings.predicted_n`); if it reports none, the number of streamed chunks, which is usually but not always one token each. The output says which applies. |
| prompt processing | Only when the server reports it (Ollama, llama.cpp). |

Other options: `--prompt`, `--timeout <seconds>` per request (default 300),
`--api-key` / `FITCHECK_API_KEY` for a server that wants a bearer token.

Limits: plain HTTP only (local runtimes do not use TLS); proxy environment
variables are ignored; no redirects are followed. The benchmark has been
tested against local mock servers, not against the real runtimes.

## JSON output

With `--json`, every command prints one JSON document to standard output.
Keys are English and stable within a major version; sizes are in bytes.
Errors still go to standard error as text, with a non-zero exit code. For
`bench`, progress lines go to standard error so standard output stays valid
JSON.

| Command | Top-level keys |
|---|---|
| `fitcheck` | `fitcheck` (version), `hardware`, `budget`, `settings`, `counts`, `recommended` |
| `list` | `budget`, `settings`, `quant`, `models` |
| `why` | `model`, `settings`, `budget`, `estimate_params`, `recommended_quant`, `focus`, `estimates` |
| `hw` | `hardware`, `budget`, `settings` |
| `bench` | `url`, `api`, `model`, `prompt_chars`, `max_tokens`, `warmup`, `runs`, `median_gen_tps`, `median_ttft_ms`, `median_prompt_tps` |
| `catalog path` / `check` | `path`, `exists` / `ok`, `models`, `quants` |

An evaluated model (`recommended[]`, `models[]`) has `id`, `name`, `family`,
`params_b`, `active_params_b`, `max_context`, `ollama`, `tags`, `verdict`
(`gpu`, `partial`, `cpu`, `too_large`), `best` (the recommended estimate or
`null`) and `estimates`. An estimate has `quant`, `bits`, `quality`, `ctx`,
`weights_bytes`, `kv_bytes`, `overhead_bytes`, `total_bytes`, `verdict`,
`gpu_share`, `vram_bytes`, `ram_bytes`, `tight` (`little_headroom` or
`exceeds_available`, absent when not tight) and `bytes_per_token`.

`hardware.notes[]` entries have a `code` (for example `no_gpu_found`,
`vram_unknown`, `nvidia_smi_failed`, `container_limit`, `no_avx2`), any
details, and a `message` in the output language.

## Exit codes

| Code | Meaning |
|---|---|
| `0` | Success. Also when no model fits: that is an answer, not an error. |
| `1` | Something could not be done: RAM could not be detected (pass `--ram`), the model is not in the catalog or not on the server, the server could not be reached or answered with an error. |
| `2` | Invalid usage (unknown option or value) or an invalid catalog file. |

## Environment variables

| Variable | Effect |
|---|---|
| `FITCHECK_LANG` | `en` or `tr`; overrides `LC_ALL`, `LC_MESSAGES` and `LANG`. `--lang` overrides it. |
| `LC_ALL`, `LC_MESSAGES`, `LANG` | The first one that is set picks Turkish if it starts with `tr`, English otherwise. |
| `FITCHECK_CATALOG` | Same as `--catalog`. |
| `FITCHECK_API_KEY` | Same as `bench --api-key`. |
| `FITCHECK_NVIDIA_SMI` | Path to the `nvidia-smi` program. |
| `NO_COLOR` | Turns colors off. |
| `XDG_CONFIG_HOME`, `HOME`, `APPDATA` | Where the user catalog is looked for. |
