# Changelog

All notable changes to this project are documented in this file.
The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/).

## [Unreleased]

## [0.1.0] - 2026-11-30

First public release.

### Added

- Single `fitcheck` binary with the default summary and the commands `list`,
  `why`, `hw`, `bench` and `catalog` (`path`, `dump`, `check`).
- Hardware detection on Linux (`/proc`, `/sys`, cgroup limits, `nvidia-smi`,
  `lspci`), macOS (`sysctl`, `vm_stat`, `system_profiler`, Apple Silicon
  unified memory) and Windows (`GlobalMemoryStatusEx`, registry,
  `nvidia-smi`), with run-time SIMD feature detection. Everything that could
  not be detected is reported; `--ram`, `--vram` and `--unified` override
  the detected values.
- Built-in model catalog (50 entries: Llama, Qwen, Gemma, Mistral, Phi,
  DeepSeek-R1, gpt-oss) as TOML, merged with a user catalog file or
  `--catalog FILE`, with strict validation that reports every problem.
- Memory estimate from parameters, bits per weight, attention layout and
  context length, with configurable overhead and reserves; verdicts GPU,
  partial offload, CPU only and too large, a "tight" warning, and a
  recommended quantization per model.
- `fitcheck why` with the full arithmetic; `--ctx` and `--kv-cache`.
- `fitcheck bench` for Ollama and OpenAI-compatible servers (llama.cpp
  server, LM Studio): tokens per second, time to first token and prompt
  speed, preferring the server's own statistics.
- `--json` for every command, English and Turkish output, CI and release
  workflows.

[Unreleased]: https://github.com/hytztrk-ux/fitcheck/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/hytztrk-ux/fitcheck/releases/tag/v0.1.0
