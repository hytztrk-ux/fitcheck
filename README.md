<p align="center">
  <img src="assets/banner.svg" alt="fitcheck: which local AI models will run on this machine?" width="820">
</p>

<p align="center">
  One command that tells you which local AI models fit on this machine, at which quantization, and how fast they really run.
</p>

<p align="center">
  <a href="https://github.com/hytztrk-ux/fitcheck/actions/workflows/ci.yml"><img src="https://github.com/hytztrk-ux/fitcheck/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-blue.svg" alt="License: MIT"></a>
  <img src="https://img.shields.io/badge/rust-1.88%2B-orange.svg" alt="Rust 1.88+">
  <img src="https://img.shields.io/badge/platform-Linux%20%7C%20macOS%20%7C%20Windows-lightgrey.svg" alt="Platforms: Linux, macOS, Windows">
</p>

<p align="center">
  <b>English</b> · <a href="README.tr.md">Türkçe</a> · <a href="README.zh-CN.md">简体中文</a>
</p>

---

If you are new to running language models locally, the first question is
usually "which of these will run on my computer?", and the honest answer
depends on numbers most people have never had to look up: how much RAM and
video memory there is, how many bits per weight a quantization uses, and how
much memory the context window needs. fitcheck reads the RAM, CPU and GPU of
the machine it runs on, compares them with a catalog of open-weight models,
and says for each one whether it runs on the GPU, splits between GPU and RAM,
runs on the CPU only, or does not fit, with the best quantization that does.
`fitcheck why <model>` prints the arithmetic, so nothing is a black box. When
you have picked a model, `fitcheck bench` measures its real speed against
Ollama, llama.cpp's server or LM Studio.

<p align="center">
  <img src="assets/cli-summary.svg" alt="Output of fitcheck on a machine without a GPU: the detected RAM and CPU, and a table of seven recommended models with quantization, memory and verdict" width="760">
</p>

<p align="center"><sub>Real output of the release binary on the machine it was developed on:
a 2-core virtual machine with 7.8 GiB of RAM and no GPU.</sub></p>

`--ram` and `--vram` answer "what if" for another machine, for example a
desktop with 32 GiB of RAM and a 12 GiB graphics card:

<p align="center">
  <img src="assets/cli-whatif.svg" alt="Output of fitcheck --ram 32 --vram 12: models that run on the GPU, and one that is split between GPU and RAM" width="760">
</p>

## Quick start

Building from source is the way to install it today (Rust 1.88 or newer).
Prebuilt binaries for Linux, macOS and Windows are on the [Releases page](https://github.com/hytztrk-ux/fitcheck/releases).

```sh
cargo install --git https://github.com/hytztrk-ux/fitcheck --locked

fitcheck                     # what runs on this machine
fitcheck hw                  # what was detected, and what was not
fitcheck list --fits         # every model that runs here
fitcheck why qwen3:8b        # the arithmetic for one model
fitcheck bench -m qwen3:8b   # real speed, with Ollama running
```

Model names can be catalog ids (`qwen3-8b`), Ollama tags (`qwen3:8b`) or
full names. Every command takes `--json`, and `--lang tr` switches the
output to Turkish (the `LANG` environment variable is used when it starts
with `tr`).

## What it does

- **Hardware detection without extra software:** total and available RAM
  (and a container memory limit on Linux), the CPU model, cores and the SIMD
  features that matter for CPU inference (AVX2, AVX-512, NEON, ...), and GPUs
  with their video memory: NVIDIA through `nvidia-smi`, AMD and Intel through
  `/sys` on Linux, the Windows registry on Windows, unified memory on Apple
  Silicon. Whatever cannot be detected is said plainly, with a hint to use
  `--ram` or `--vram`.
- **A model catalog compiled into the binary:** 50 entries from the Llama,
  Qwen, Gemma, Mistral, Phi, DeepSeek-R1 and gpt-oss families, including
  mixture-of-experts models, with parameter counts, attention layout, context
  length, license and Ollama tag. A file of your own adds or replaces entries.
- **A transparent memory estimate:** weights from parameters × bits per
  weight, KV cache from the model's layers and attention heads for the
  context you plan to use, plus runtime overhead. No file sizes are stored;
  everything is computed and shown by `fitcheck why`.
- **Verdicts:** runs on the GPU, partial offload (with the share on the GPU),
  CPU only, or too large, plus a "tight" warning when a fit uses over 90 % of
  the memory it depends on or more RAM than is free right now. For each model
  fitcheck picks the quantization it would recommend.
- **Speed measurement:** `fitcheck bench` streams a few generations from a
  running Ollama or OpenAI-compatible server and reports tokens per second,
  time to first token and prompt speed, preferring the server's own
  statistics where it reports them.
- What-if mode (`--ram`, `--vram`, `--unified`), any context length
  (`--ctx`) and quantized KV cache (`--kv-cache q8_0`), filters on `list`,
  JSON output, English and Turkish.

`fitcheck why` shows where a verdict comes from, here for Llama 3.1 8B on a
machine with 16 GiB of RAM and an 8 GiB graphics card:

<p align="center">
  <img src="assets/cli-why.svg" alt="Output of fitcheck why llama3.1:8b --ram 16 --vram 8: the formulas for weights, KV cache and overhead, the machine's budgets, the verdict, and a table of all quantizations" width="760">
</p>

## How it works

```mermaid
flowchart LR
    hw[RAM, CPU, GPU<br/>/proc, sysfs, nvidia-smi,<br/>sysctl, registry] --> budget[Memory budget<br/>minus OS and driver reserve]
    cat[Model catalog<br/>built-in TOML + your file] --> est[Estimate per quantization<br/>weights + KV cache + overhead]
    budget --> verdict[Verdict<br/>GPU / partial / CPU / too large]
    est --> verdict
    verdict --> out[Table, why, JSON]
    run[Running runtime<br/>Ollama, llama.cpp, LM Studio] --> bench[bench<br/>tokens/s, time to first token]
```

For each model and quantization:

```text
weights   = parameters × bits per weight / 8
KV cache  = layers × (2 × KV heads × head size) × context × bytes per value
overhead  = 0.5 GiB + 5 % of (weights + KV cache)
total     = weights + KV cache + overhead
```

The budget is the GPU memory minus 0.5 GiB per card, and the RAM minus
2 GiB or 10 %, whichever is larger. On Apple Silicon the GPU may use about
two thirds of the unified memory on machines with up to 36 GiB and three
quarters above that (an approximation of the macOS default). A model whose
total fits the GPU budget runs on the GPU; otherwise as many layers as fit
go to the GPU and the rest to RAM; with no usable GPU it runs from RAM. The
bits per weight of each quantization, the overhead and the reserves are in
the catalog file and can be changed. [docs/reference.md](docs/reference.md#how-the-estimate-works)
has the details, including how the recommended quantization is chosen.

fitcheck does not estimate speed. Generating a token reads roughly all the
active weights once, so the speed is capped by memory bandwidth divided by
the bytes per token; `fitcheck why` prints that size, but the bandwidth
of a given machine, the runtime and its settings decide the rest. The only
reliable number is a measured one, which is what `fitcheck bench` is for.

## Compared with the usual options

| | fitcheck | Rule of thumb ("file size plus a bit") | Online VRAM calculators | Download and try |
|---|---|---|---|---|
| Uses your actual hardware | Yes, detected | You look it up | You type it in | Yes |
| Context and KV cache | Computed per model from its attention layout | Usually ignored | Often included | Shows up as a crash or slowdown |
| Shows the arithmetic | Yes, `fitcheck why` | Not applicable | Varies | No |
| Real speed | Measured with `bench` against your runtime | No | Estimated, if at all | Yes, after the download |
| Model coverage | A snapshot catalog, extensible by file | Any model | Usually current | Any model |
| Works offline | Yes | Yes | No | After the download |

A calculator on the web will usually know about newer models than the
built-in catalog, and downloading a model is the final test either way.
fitcheck is for the step before that: a quick, explainable answer from the
machine itself.

## Measured numbers

Measured on this build, on the machine it was developed on (Linux x86_64,
glibc, 2 cores, no GPU). They are measurements, not guarantees.

| | |
|---|---|
| Release binary (`target/release/fitcheck`, stripped) | 1.4 MiB (1 434 160 bytes) |
| `fitcheck` from start to exit, median of 20 runs | 2.1 ms |
| Test suite (`cargo test`) | 91 tests |

The run time was taken by a script that started the binary 20 times with
its output discarded; it covers detection and evaluating all 50 models. On a machine
with an NVIDIA GPU, `nvidia-smi` itself takes extra time, and
`system_profiler` on Intel Macs takes noticeably longer; fitcheck waits for
them with a timeout.

## Documentation

The full reference is in [docs/reference.md](docs/reference.md): every
command and option, the estimate and its assumptions, what is detected on
each operating system, the catalog format, the benchmark, the JSON output,
exit codes and environment variables. An annotated example of a user
catalog is in [`catalog.example.toml`](catalog.example.toml).

### The catalog is a snapshot

The built-in catalog lists models that were well established when this
version was put together. Newer releases are missing, and the Ollama tags
reflect the library at that time. Adding a model takes a few lines from its
`config.json` (parameter count, layers, KV heads, head size, context length):

```sh
fitcheck catalog path        # where your own catalog file goes
fitcheck catalog dump        # the built-in catalog, as a starting point
fitcheck catalog check my.toml
```

Entries in your file with an existing id replace the built-in ones; new ids
are added. See [the catalog section of the reference](docs/reference.md#the-catalog).
Corrections and new models for the built-in catalog are welcome as pull
requests, with a link to the model's `config.json`.

## Limitations

- **Estimates are estimates.** Real memory use depends on the runtime, its
  version, the batch size, flash attention, the GPU driver and what else is
  running. The overhead term is a rule of thumb, not a measurement of any
  particular runtime. Treat "tight" as "may not work".
- **Speed is only known by measuring.** fitcheck gives no speed estimate for
  a model you have not run. `fitcheck bench` measures one you have.
- **The catalog ages.** It is a snapshot (see above) and will miss newer
  models. Parameter counts and attention layouts were taken from the models'
  published configurations; mistakes are possible and fixable in a user file.
- **Simplified attention.** Sliding-window attention (Gemma 2 and 3, gpt-oss)
  is counted as full attention, so those KV estimates are on the high side.
  For DeepSeek-R1 the latent KV cache is assumed. Vision encoders of
  multimodal models are not counted.
- **Quantization sizes are typical values.** Bits per weight for the K-quant
  mixes vary a little between models; gpt-oss files are larger than their
  MXFP4 figure because some tensors stay in BF16.
- **Multiple GPUs are added up.** Runtimes can split a model across cards,
  but with some extra memory per card that is not modelled.
- **Detection gaps.** Intel discrete GPUs on Linux and some AMD APUs report
  no usable video memory size; they are treated as integrated (use `--vram`).
  On Windows, GPUs other than NVIDIA are read from the registry, which may be
  inaccurate for some drivers. On Intel Macs the GPU is listed but the
  estimate assumes the CPU.
- **Only some parsers were tested against real output.** The Linux
  `/proc/meminfo`, `/proc/cpuinfo` and `lscpu` parsers were checked against
  output captured on the development machine. The nvidia-smi, lspci, macOS
  (`sysctl`, `vm_stat`, `system_profiler`) and Windows (`reg.exe`) parsers
  are tested against sample output written in each tool's documented format,
  not captured from such machines.
- **`bench` has only been tested against local mock servers** that imitate
  the Ollama and OpenAI-compatible streaming APIs, not against a real
  Ollama, llama.cpp or LM Studio. It speaks plain HTTP only (local runtimes
  do not use TLS), ignores proxy settings, and counts streamed chunks as
  tokens when a server reports no token counts.
- Model notes from the catalog are in English even with `--lang tr`.

## Roadmap

Ideas, not promises:

- Read GGUF file headers to check a model file you already have.
- List the models installed in Ollama or LM Studio and mark them in the table.
- A memory-bandwidth probe, to turn the bytes-per-token figure into a rough
  upper bound on speed.
- Sliding-window-aware KV estimates.
- Optional catalog updates from a URL you choose, with a checksum.
- Better detection for Intel Arc and AMD APUs.

## Contributing

Bug reports and pull requests are welcome, in English or Turkish. Output of
`fitcheck hw --json` from machines that are detected wrongly is especially
useful. See [CONTRIBUTING.md](CONTRIBUTING.md).

## License

[MIT](LICENSE) © The fitcheck contributors

---

<p align="center"><sub>Built and maintained at <a href="https://nexnexus.com">NEXNEXUS</a>.</sub></p>
