# Contributing to fitcheck

Thank you for your interest in fitcheck. Bug reports, catalog corrections and
pull requests are welcome, in English or Turkish.

## Reporting bugs

Please open an issue with:

- the fitcheck version (`fitcheck --version`) and your operating system,
- the output of `fitcheck hw --json`,
- what you expected and what happened.

If a GPU or the amount of memory is detected wrongly, the raw output of the
tool fitcheck reads helps most: `nvidia-smi --query-gpu=index,name,memory.total,memory.used,driver_version --format=csv,noheader,nounits`,
`lspci -mm -d <vendor:device>`, `vm_stat` and `system_profiler SPDisplaysDataType -json`
on macOS, or `reg query "HKLM\SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}" /s`
on Windows. It becomes a test fixture.

If an estimate is far from what a runtime really uses, please include the
runtime and its version, the model file, the context length and the memory
use you saw.

## Catalog changes

Additions and corrections to `catalog/models.toml` are welcome. Please link
the model's `config.json` (or another primary source) for the parameter
count, layers, KV heads, head size and context length. Do not add file sizes
or benchmark numbers: sizes are computed, and speed is measured on the user's
machine. `cargo test` validates every entry.

## Development

You need a stable Rust toolchain (1.88 or newer). No system libraries are
required.

```sh
cargo build
cargo test
cargo fmt --all
cargo clippy --all-targets -- -D warnings
```

CI runs exactly these checks on Linux, Windows and macOS, so please run them
before opening a pull request.

### Tests

- Tests must not need the internet, a GPU or a running model runtime.
- The estimate (`src/estimate.rs`) is plain arithmetic without I/O; test it
  with synthetic machines (see `tests/verdicts.rs`).
- Parsers for OS and tool output live in `src/hw/parse.rs` and are compiled
  on every platform. Add a sample to `tests/fixtures/` and a test in
  `tests/parsers.rs`, and say in the test file whether the sample was
  captured on a real machine or written by hand.
- Benchmark changes need a test against the mock servers in
  `tests/common/mod.rs`.

### Project layout

| Path | Contents |
|---|---|
| `catalog/models.toml` | The built-in catalog, compiled into the binary |
| `src/catalog.rs` | Catalog loading, merging and validation |
| `src/estimate.rs` | Memory estimate, budget, verdicts, recommended quantization |
| `src/hw/` | Hardware detection: `parse.rs` (pure parsers), `linux.rs`, `macos.rs`, `windows.rs`, `cmd.rs` |
| `src/bench.rs` | Benchmark client for Ollama and OpenAI-compatible servers |
| `src/render.rs` | Number formatting, colors, tables |
| `src/i18n.rs` | English and Turkish texts |
| `src/main.rs` | Command line |
| `tests/` | Integration tests and fixtures |

### Guidelines

- Keep the binary small and the dependency list short. Discuss new
  dependencies in an issue first.
- No network access except `fitcheck bench`, and only to the address the user
  gives (or the local default ports).
- User-visible text must exist in English and Turkish (`src/i18n.rs`).
- Update `README.md`, `README.tr.md`, `docs/` and `CHANGELOG.md` when
  behaviour, output or the catalog format changes.

## License

By contributing, you agree that your contributions are licensed under the MIT
license of this project.
