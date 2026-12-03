<p align="center">
  <img src="assets/banner.svg" alt="fitcheck：这台机器能跑哪些本地 AI 模型？" width="820">
</p>

<p align="center">
  一条命令告诉你：这台机器能装下哪些本地 AI 模型，用哪种量化，以及它们实际跑多快。
</p>

<p align="center">
  <a href="https://github.com/hytztrk-ux/fitcheck/actions/workflows/ci.yml"><img src="https://github.com/hytztrk-ux/fitcheck/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-blue.svg" alt="License: MIT"></a>
  <img src="https://img.shields.io/badge/rust-1.88%2B-orange.svg" alt="Rust 1.88+">
  <img src="https://img.shields.io/badge/platform-Linux%20%7C%20macOS%20%7C%20Windows-lightgrey.svg" alt="Platforms: Linux, macOS, Windows">
</p>

<p align="center">
  <a href="README.md">English</a> · <a href="README.tr.md">Türkçe</a> · <b>简体中文</b>
</p>

> 本文为英文 README 的翻译。如有出入，以[英文版](README.md)为准。

---

如果你刚开始在本地运行语言模型，第一个问题通常是“这些模型里哪些能在我的电脑上跑？”，而诚实的答案取决于大多数人从没查过的数字：有多少内存和显存，某种量化每个权重用多少位，上下文窗口需要多少内存。fitcheck 读取所在机器的内存、CPU 和 GPU，与一个开放权重模型目录进行比较，然后告诉你每个模型是能在 GPU 上运行、需要在 GPU 和内存之间拆分、只能在 CPU 上运行，还是装不下，并给出能装下的最佳量化。`fitcheck why <model>` 会把计算过程打印出来，没有任何黑箱。选好模型后，`fitcheck bench` 会通过 Ollama、llama.cpp 服务器或 LM Studio 测量它的真实速度。

<p align="center">
  <img src="assets/cli-summary.svg" alt="在没有 GPU 的机器上运行 fitcheck 的输出：检测到的内存和 CPU，以及七个推荐模型的量化、内存和结论表格" width="760">
</p>

<p align="center"><sub>发布版二进制文件在开发机上的真实输出：一台 2 核、7.8 GiB 内存、没有 GPU 的虚拟机。</sub></p>

`--ram` 和 `--vram` 可以回答另一台机器的“如果……会怎样”，例如一台 32 GiB 内存、12 GiB 显卡的台式机：

<p align="center">
  <img src="assets/cli-whatif.svg" alt="fitcheck --ram 32 --vram 12 的输出：能在 GPU 上运行的模型，以及一个在 GPU 和内存之间拆分的模型" width="760">
</p>

## 快速开始

目前从源码编译是安装方式（需要 Rust 1.88 或更高版本）。Linux、macOS 和 Windows 的预编译二进制文件在 [Releases 页面](https://github.com/hytztrk-ux/fitcheck/releases)。

```sh
cargo install --git https://github.com/hytztrk-ux/fitcheck --locked

fitcheck                     # 这台机器能跑什么
fitcheck hw                  # 检测到了什么，没检测到什么
fitcheck list --fits         # 所有能在这里运行的模型
fitcheck why qwen3:8b        # 某个模型的计算过程
fitcheck bench -m qwen3:8b   # 真实速度，需要 Ollama 正在运行
```

模型名称可以是目录 id（`qwen3-8b`）、Ollama 标签（`qwen3:8b`）或完整名称。每个命令都支持 `--json`，`--lang tr` 会把输出切换为土耳其文（当 `LANG` 环境变量以 `tr` 开头时也会使用土耳其文）。

## 功能

- **无需额外软件的硬件检测：** 总内存和可用内存（在 Linux 上还包括容器内存限制），CPU 型号、核心数以及对 CPU 推理重要的 SIMD 特性（AVX2、AVX-512、NEON 等），以及 GPU 和它们的显存：NVIDIA 通过 `nvidia-smi`，AMD 和 Intel 在 Linux 上通过 `/sys`，在 Windows 上通过注册表，Apple Silicon 使用统一内存。凡是检测不到的都会直接说明，并提示使用 `--ram` 或 `--vram`。
- **编译进二进制文件的模型目录：** 来自 Llama、Qwen、Gemma、Mistral、Phi、DeepSeek-R1 和 gpt-oss 系列的 50 个条目，包括混合专家模型，附带参数量、注意力结构、上下文长度、许可证和 Ollama 标签。你自己的文件可以添加或替换条目。
- **透明的内存估算：** 权重由参数量 × 每权重位数计算，KV 缓存由模型的层数和注意力头数按你计划使用的上下文计算，再加上运行时开销。不存储任何文件大小；一切都是计算出来的，并由 `fitcheck why` 展示。
- **结论：** 在 GPU 上运行、部分卸载（附带在 GPU 上的比例）、仅 CPU，或太大，另外当某个结果使用了所依赖内存的 90% 以上，或者需要的内存超过当前空闲内存时，会给出“紧张”警告。fitcheck 会为每个模型选出推荐的量化。
- **速度测量：** `fitcheck bench` 从正在运行的 Ollama 或兼容 OpenAI 的服务器流式生成几次，报告每秒 token 数、首 token 时间和提示词处理速度，优先使用服务器自己报告的统计数据。
- “如果”模式（`--ram`、`--vram`、`--unified`），任意上下文长度（`--ctx`）和量化 KV 缓存（`--kv-cache q8_0`），`list` 上的过滤条件，JSON 输出，英文和土耳其文。

`fitcheck why` 展示结论从何而来，这里以 Llama 3.1 8B 在一台 16 GiB 内存、8 GiB 显卡的机器上为例：

<p align="center">
  <img src="assets/cli-why.svg" alt="fitcheck why llama3.1:8b --ram 16 --vram 8 的输出：权重、KV 缓存和开销的公式，机器的预算，结论，以及所有量化的表格" width="760">
</p>

## 工作原理

```mermaid
flowchart LR
    hw[内存、CPU、GPU<br/>/proc、sysfs、nvidia-smi、<br/>sysctl、注册表] --> budget[内存预算<br/>减去系统和驱动保留]
    cat[模型目录<br/>内置 TOML + 你的文件] --> est[按量化估算<br/>权重 + KV 缓存 + 开销]
    budget --> verdict[结论<br/>GPU / 部分 / CPU / 太大]
    est --> verdict
    verdict --> out[表格、why、JSON]
    run[正在运行的运行时<br/>Ollama、llama.cpp、LM Studio] --> bench[bench<br/>tokens/s、首 token 时间]
```

对每个模型和量化：

```text
权重      = 参数量 × 每权重位数 / 8
KV 缓存   = 层数 × (2 × KV 头数 × 头维度) × 上下文 × 每个值的字节数
开销      = 0.5 GiB + (权重 + KV 缓存) 的 5%
总计      = 权重 + KV 缓存 + 开销
```

预算是每张显卡的显存减去 0.5 GiB，以及内存减去 2 GiB 或 10%（取较大者）。在 Apple Silicon 上，统一内存不超过 36 GiB 的机器，GPU 大约可以使用三分之二，更大的机器为四分之三（这是对 macOS 默认值的近似）。总量能装进 GPU 预算的模型在 GPU 上运行；否则尽可能多的层放到 GPU，其余放到内存；没有可用 GPU 时从内存运行。每种量化的每权重位数、开销和保留量都在目录文件中，可以修改。详情见 [docs/reference.md](docs/reference.md#how-the-estimate-works)，包括推荐量化是如何选出的。

fitcheck 不估算速度。生成一个 token 大致要把所有活跃权重读一遍，所以速度的上限是内存带宽除以每个 token 的字节数；`fitcheck why` 会打印这个大小，但具体机器的带宽、运行时及其设置决定了其余部分。唯一可靠的数字是实测的数字，这正是 `fitcheck bench` 的用途。

## 与常见方案对比

| | fitcheck | 经验法则（“文件大小再多一点”） | 在线显存计算器 | 下载下来试试 |
|---|---|---|---|---|
| 使用你的真实硬件 | 是，自动检测 | 你自己去查 | 你自己输入 | 是 |
| 上下文和 KV 缓存 | 根据每个模型的注意力结构计算 | 通常被忽略 | 常常包含 | 表现为崩溃或变慢 |
| 展示计算过程 | 是，`fitcheck why` | 不适用 | 视情况而定 | 否 |
| 真实速度 | 用 `bench` 在你的运行时上实测 | 否 | 估算，如果有的话 | 是，下载之后 |
| 模型覆盖 | 一份快照目录，可用文件扩展 | 任何模型 | 通常是最新的 | 任何模型 |
| 离线可用 | 是 | 是 | 否 | 下载之后 |

网上的计算器通常比内置目录知道更新的模型，而无论如何，下载模型才是最终的检验。fitcheck 用于这之前的一步：直接从机器本身得到一个快速、可解释的答案。

## 实测数据

在本版本、开发它的机器上测得（Linux x86_64，glibc，2 核，无 GPU）。这些是实测数据，不是保证。

| | |
|---|---|
| 发布版二进制文件（`target/release/fitcheck`，已 strip） | 1.4 MiB（1 434 160 字节） |
| `fitcheck` 从启动到退出，20 次运行的中位数 | 2.1 ms |
| 测试套件（`cargo test`） | 91 个测试 |

运行时间由一个脚本测得，它启动二进制文件 20 次并丢弃输出；涵盖检测和评估全部 50 个模型。在有 NVIDIA GPU 的机器上，`nvidia-smi` 本身需要额外时间，在 Intel Mac 上 `system_profiler` 明显更慢；fitcheck 会带超时地等待它们。

## 文档

完整参考见 [docs/reference.md](docs/reference.md)：每个命令和选项、估算方法及其假设、各操作系统上检测的内容、目录格式、基准测试、JSON 输出、退出码和环境变量。带注释的用户目录示例见 [`catalog.example.toml`](catalog.example.toml)。

### 目录是一份快照

内置目录列出的是本版本整理时已经成熟的模型。更新的发布不在其中，Ollama 标签反映的也是当时的模型库。添加一个模型只需要从它的 `config.json` 中取几行数据（参数量、层数、KV 头数、头维度、上下文长度）：

```sh
fitcheck catalog path        # 你自己的目录文件放在哪里
fitcheck catalog dump        # 内置目录，可以作为起点
fitcheck catalog check my.toml
```

你的文件中 id 已存在的条目会替换内置条目；新的 id 会被添加。参见[参考文档的目录部分](docs/reference.md#the-catalog)。欢迎以 pull request 的形式为内置目录提交修正和新模型，并附上模型 `config.json` 的链接。

## 局限

- **估算只是估算。** 实际内存占用取决于运行时及其版本、批大小、flash attention、GPU 驱动以及同时运行的其他程序。开销一项是经验法则，不是对任何特定运行时的测量。请把“紧张”理解为“可能跑不起来”。
- **速度只能靠测量得知。** 对于你还没运行过的模型，fitcheck 不给出速度估算。`fitcheck bench` 测量你已经在运行的模型。
- **目录会过时。** 它是一份快照（见上文），会缺少更新的模型。参数量和注意力结构取自模型公开的配置；可能有错误，可以在用户文件中修正。
- **简化的注意力计算。** 滑动窗口注意力（Gemma 2 和 3、gpt-oss）按完整注意力计算，所以这些模型的 KV 估算偏高。DeepSeek-R1 按潜在 KV 缓存计算。多模态模型的视觉编码器不计入。
- **量化大小是典型值。** K-quant 混合量化的每权重位数在不同模型之间略有差异；gpt-oss 文件比 MXFP4 数值所示的要大，因为部分张量保留为 BF16。
- **多张 GPU 的显存会相加。** 运行时可以把模型拆分到多张卡上，但每张卡需要的额外内存没有建模。
- **检测空缺。** Linux 上的 Intel 独立显卡和部分 AMD APU 不报告可用的显存大小；它们会被当作集成显卡处理（请使用 `--vram`）。在 Windows 上，NVIDIA 以外的 GPU 从注册表读取，对某些驱动可能不准确。在 Intel Mac 上会列出 GPU，但估算假设使用 CPU。
- **只有部分解析器用真实输出测试过。** Linux 的 `/proc/meminfo`、`/proc/cpuinfo` 和 `lscpu` 解析器用开发机上采集的输出检查过。nvidia-smi、lspci、macOS（`sysctl`、`vm_stat`、`system_profiler`）和 Windows（`reg.exe`）解析器则是用按各工具文档格式编写的示例输出测试的，不是从这类机器上采集的。
- **`bench` 只在本地模拟服务器上测试过**，这些服务器模拟 Ollama 和兼容 OpenAI 的流式 API，没有在真实的 Ollama、llama.cpp 或 LM Studio 上测试。它只支持普通 HTTP（本地运行时不使用 TLS），忽略代理设置，在服务器不报告 token 数时把流式数据块计为 token。
- 即使使用 `--lang tr`，目录中的模型说明仍是英文。

## 路线图

只是想法，不是承诺：

- 读取 GGUF 文件头，检查你已有的模型文件。
- 列出 Ollama 或 LM Studio 中已安装的模型，并在表格中标出。
- 内存带宽测试，把每 token 字节数转换为一个粗略的速度上限。
- 支持滑动窗口的 KV 估算。
- 可选地从你指定的 URL 更新目录，并校验 checksum。
- 更好地检测 Intel Arc 和 AMD APU。

## 参与贡献

欢迎提交 bug 报告和 pull request，可以用英文或土耳其文，也欢迎使用中文。被错误检测的机器上 `fitcheck hw --json` 的输出尤其有用。参见 [CONTRIBUTING.md](CONTRIBUTING.md)。

## 许可证

[MIT](LICENSE) © fitcheck 贡献者

---

<p align="center"><sub>由 <a href="https://nexnexus.com">NEXNEXUS</a> 开发和维护。</sub></p>
