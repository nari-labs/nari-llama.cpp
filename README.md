![Nari Labs · nari-llama.cpp · Local inference for NariQ and standard GGUF models](media/nariq/nari-llama.png)

<p align="center">
  <a href="#nariq-qwen4-35b-a3b"><strong>Qwen4</strong></a> ·
  <a href="#nariq-qwen38-27b"><strong>Qwen3.8</strong></a> ·
  <a href="#build-from-source"><strong>Standard GGUF</strong></a>
</p>

Run [NariQ](https://huggingface.co/nari-labs/models?search=NariQ) models and your existing GGUFs with the Nari Labs fork of [llama.cpp](https://github.com/ggml-org/llama.cpp). NariQ uses [trellis quantization](https://arxiv.org/abs/2611.26157) to keep weights compressed on the GPU during inference.

## NariQ Qwen4-35B-A3B

**128K context in 12 GB of VRAM.** At 2.51 bits per GPU weight, all 40 layers and every expert fit on the GPU. The input embeddings and Q8 Engram table use system RAM. We recommend 32 GiB.

[Model card](https://huggingface.co/nari-labs/Qwen4-35B-A3B-NariQ-GGUF) · [Run guide](https://huggingface.co/nari-labs/Qwen4-35B-A3B-NariQ-GGUF/blob/main/RUNNING.md) · [Build](tools/qwen4-p1/README.md)

**Linux x86-64** · AVX2 · NVIDIA driver 580+ · Compute capability 8.6, 8.9 or 9.0 · [uv](https://docs.astral.sh/uv/)

```bash
uv run --script "$(uvx --from huggingface-hub hf download nari-labs/Qwen4-35B-A3B-NariQ-GGUF run.py -q)" --start
```

Connect an [OpenAI-compatible client](https://huggingface.co/nari-labs/Qwen4-35B-A3B-NariQ-GGUF/blob/main/RUNNING.md#test-the-api) to `http://127.0.0.1:8080/v1` with model `Qwen/Qwen4-35B-A3B`. This starts one text session with 4-bit SealKV.

<details>
<summary>Memory, downloads and the 128K test</summary>

The launcher downloads 33.62 GB of weights and the server for your GPU. Allow 36 GB of free disk space. For image input, use the separate [GPU vision setup](tools/qwen4-p1/README.md#agent-requests-and-optional-gpu-vision).

The [128K test](tools/qwen4-p1/README.md#choose-a-profile) peaked at **12,143 MiB** with 131,161 input tokens and 384 generated tokens. We tested under a 12 GiB memory cap. We haven’t tested a physical 12 GB card yet. Close other GPU applications first.

</details>

<picture>
  <source media="(max-width: 640px)" srcset="media/nariq/qwen4-compact.png">
  <img width="100%" alt="Qwen4-35B-A3B at 2.51 bits per GPU weight versus BF16 on five benchmarks. DeepSWE 59.29% vs 61.06%. Terminal-Bench 84.26% vs 81.48% with no agent deadline. Full scores below." src="media/nariq/qwen4-scores.png">
</picture>

<details>
<summary>Scores and test conditions</summary>

| Benchmark | BF16 | NariQ 2.51 bpw |
| --- | ---: | ---: |
| DeepSWE v1.1 | 61.06% (69/113) | 59.29% (67/113) |
| Terminal-Bench 2.1 | 81.48% (176/216) | 84.26% (182/216) |
| AIME 2026 | 94.17% (226/240) | 92.92% (223/240) |
| GPQA Diamond | 85.73% (679/792) | 84.47% (669/792) |
| MGSM | 92.36% (2,540/2,750) | 92.44% (2,542/2,750) |

DeepSWE counts fully solved tasks in one attempt. Terminal-Bench covers a 72-task subset with three attempts per task and **no agent deadline**. Both used Claude Code with 256K context. The other scores measure accuracy.

</details>

## NariQ Qwen3.8-27B

**27B parameters in 10.12 GB.** The default model uses 3.0 bits per weight. Smaller versions are available at 2.5 bpw (8.44 GB) and 2.0 bpw (6.75 GB). Vision uses a separate projector.

[Model card](https://huggingface.co/nari-labs/Qwen3.8-27B-NariQ-GGUF) · [Run guide](nariq/README-release.md) · [Build](#build-from-source)

**Linux x86-64** · NVIDIA driver 570+ · Compute capability 8.0+ · curl

```bash
curl -fsSLO https://github.com/nari-labs/nari-llama.cpp/releases/download/b12974-nariv1/run.sh
bash run.sh 3.0
```

Open [localhost:8080](http://127.0.0.1:8080) to chat or connect to `http://127.0.0.1:8080/v1`. The launcher includes vision by default. For a smaller text-only setup, use `bash run.sh 2.5 --no-vision`.

<details>
<summary>Memory, downloads and decode speed</summary>

The launcher caches about 13 GB for the 3.0 bpw model, projector and server in `~/.cache/nari-llama.cpp`. It fits the context to free GPU memory. The estimates below include the projector.

| NariQ | GGUF | Context on 24 GB | VRAM for 262K | Decode at 4K | Decode at 64K |
| --- | ---: | ---: | ---: | ---: | ---: |
| 3.0 bpw | 10.12 GB | 135K | 30 GB | 88.9 tok/s | 70.7 tok/s |
| 2.5 bpw | 8.44 GB | 160K | 28 GB | 99.2 tok/s | 77.5 tok/s |
| 2.0 bpw | 6.75 GB | 184K | 27 GB | 111.7 tok/s | 85.0 tok/s |

[Decode measurements](https://huggingface.co/nari-labs/Qwen3.8-27B-NariQ-GGUF) used one RTX PRO 6000 Blackwell, one session and 512 greedy output tokens.

</details>

<picture>
  <source media="(max-width: 640px)" srcset="media/nariq/qwen38-compact.png">
  <img width="100%" alt="Qwen3.8-27B at 3.0, 2.5 and 2.0 bits per weight versus BF16 on five benchmarks. DeepSWE mean pass rates are 41.0%, 41.9% and 28.6% versus 39.8% for BF16. Full scores below." src="media/nariq/qwen38-scores.png">
</picture>

<details>
<summary>Scores and test conditions</summary>

| Benchmark | BF16 | NariQ 3.0 bpw | NariQ 2.5 bpw | NariQ 2.0 bpw |
| --- | ---: | ---: | ---: | ---: |
| DeepSWE v1.1 | 39.8% | 41.0% | 41.9% | 28.6% |
| Terminal-Bench 2.1 | 62.6% | 63.8% | 60.2% | 52.4% |
| AIME 2025 + 2026 | 97.7% | 98.3% | 96.5% | 86.0% |
| RealWorldQA | 82.4% | 82.4% | 81.3% | 80.9% |
| MGSM | 94.0% | 93.1% | 91.8% | 90.6% |

DeepSWE reports the mean solve rate over three rounds of 113 tasks. One BF16 verifier timeout counts as zero. Terminal-Bench covers 82 tasks with three attempts each. Both used Claude Code with 256K context. The other scores measure accuracy.

</details>

<details>
<summary>Linux, Windows, Apple Silicon, Docker and other platforms</summary>

On Apple Silicon, follow the [Metal quickstart](nariq/README-metal.md#mac-quick-start).

### Linux requirements and options

The [Linux launcher](nariq/run.sh) downloads the [CUDA 12.8 binaries](https://github.com/nari-labs/nari-llama.cpp/releases/tag/b12974-nariv1). They require glibc 2.34 or newer, libstdc++ with `GLIBCXX_3.4.30` and libgomp. On RHEL 9, Rocky 9 or Amazon Linux 2023, use `bash run.sh 3.0 --docker`.

Use `--port 8081` if another server is using port 8080. Other options include `--no-vision`, `--docker` and `--download-only`. Pass server flags after `--` or run `bash run.sh --help`.

The launcher uses the `hf` CLI for parallel model downloads when available. Set `TRELLIS_NO_HF=1` to use curl. On the first launch after upgrading, it rechecks existing model files locally.

### Windows (experimental)

The latest native Windows build is `b12431-nariv0`. Download [run.ps1](https://github.com/nari-labs/nari-llama.cpp/releases/download/b12431-nariv0/run.ps1) and run it in PowerShell with NVIDIA driver 572 or newer.

```powershell
powershell -ExecutionPolicy Bypass -File run.ps1 -Budget 3.0
```

The launcher downloads the model and server, checks file hashes and starts [local chat](http://127.0.0.1:8080). The Windows desktop can use about 1.5 GB of VRAM. On an RTX 5060 Ti 16 GB, the 2.5 bpw file with vision fit about 47K tokens.

The Windows binaries are unsigned. If Smart App Control blocks them, run the Linux command inside a WSL2 distribution. The [checkout script](nariq/run.ps1) also supports `-Wsl`. See the [manual Windows setup](nariq/README-windows.md).

### Manual setup

Download the two Linux archives from the [release page](https://github.com/nari-labs/nari-llama.cpp/releases/tag/b12974-nariv1). Install the `hf` CLI with `pip install -U huggingface_hub`.

```sh
mkdir nari-llama.cpp
tar -xzf nari-llama.cpp-b12974-nariv1-bin-linux-cuda-12.8-x64.tar.gz --strip-components=1 -C nari-llama.cpp
tar -xzf cudart-nari-llama.cpp-b12974-nariv1-linux-cuda-12.8-x64.tar.gz --strip-components=1 -C nari-llama.cpp
hf download nari-labs/Qwen3.8-27B-NariQ-GGUF \
    Qwen3.8-27B-NariQ-3.0bpw.gguf Qwen3.8-27B-NariQ-mmproj-BF16.gguf --local-dir .
./nari-llama.cpp/llama-server -m Qwen3.8-27B-NariQ-3.0bpw.gguf --mmproj Qwen3.8-27B-NariQ-mmproj-BF16.gguf \
    --fit-target 2560 --port 8080 --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0
```

The server fits the context to free GPU memory. The flag `--fit-target 2560` reserves space for the projector. Use `-c N` to cap the context. The release defaults to port 9931 unless you specify a port.

### Docker

The Docker image uses `b12431-nariv0`. Run this in the folder containing both GGUFs with the NVIDIA Container Toolkit installed.

```sh
docker run --rm --gpus all -p 127.0.0.1:8080:8080 -v "$PWD:/models:ro" ghcr.io/nari-labs/nari-llama.cpp:b12431-nariv0 \
    -m /models/Qwen3.8-27B-NariQ-3.0bpw.gguf --mmproj /models/Qwen3.8-27B-NariQ-mmproj-BF16.gguf \
    --fit-target 2560 --min-p 0 --host 0.0.0.0 --port 8080
```

### Hardware

| Hardware | Status |
| --- | --- |
| NVIDIA, compute capability 8.0+, Linux | Tested on RTX PRO 6000, H100, L4 and A10G. Native code for 8.6, 8.9, 9.0 and 12.0. Other cards compile PTX on first start (about 50 s). |
| NVIDIA, Windows | Experimental. Run on a GeForce RTX 5060 Ti (Windows 11), not qualified yet. Blocked by Smart App Control when it is on (not code-signed yet). |
| NVIDIA GeForce | One card run so far, not qualified: RTX 5060 Ti 16 GB, 2.5bpw with the vision projector, about 38 tokens/s decode on Windows (512 tokens, short prompt). |
| NVIDIA, Linux ARM64 (GH200, DGX Spark) | No release binaries. Build from source, untested. |
| Apple Silicon | Experimental, build from source, about 3.8 (3.0bpw) to 4.9 (2.0bpw) tokens/s on an M3 Pro ([Metal notes](nariq/README-metal.md)). |
| CPU | Every coded operation runs on the CPU, slowly for a 27B model. |
| AMD GPUs, Linux (ROCm) | Experimental source build for the RX 7900 XTX and RX 9070 XT. GPU validation is pending. [Use the `nariq/experimental-amd` branch](https://github.com/nari-labs/nari-llama.cpp/tree/nariq/experimental-amd). |
| Other AMD GPUs, Intel GPUs | NariQ coded operations run on the CPU. |

Kernel tuning has focused on the RTX PRO 6000. On other GPUs NariQ files are slower than comparable stock GGUFs for
now. Coded embedding lookups run on the CPU. LoRA adapters on NariQ weights are rejected.

</details>

## Build from source

This build runs standard GGUFs and NariQ Qwen3.8. NariQ Qwen4 uses a [separate build](tools/qwen4-p1/README.md#build-from-the-fork-root) with Engram and SealKV.

Install Git, CMake, a C++17 compiler and the CUDA toolkit. For CPU only, set `-DGGML_CUDA=OFF`.

```bash
git clone --branch nariq/b12431 https://github.com/nari-labs/nari-llama.cpp.git
cd nari-llama.cpp
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON
cmake --build build -j 4 --target llama-server llama-cli
```

Replace `model.gguf` with your file. Choose the [local server](tools/server/README.md) or [terminal chat](tools/cli/README.md).

```bash
./build/bin/llama-server -m model.gguf --port 8080
```

```bash
./build/bin/llama-cli -m model.gguf
```

For vision, add `--mmproj projector.gguf` with the matching projector. See the [build guide](docs/build.md) for other backends.

## Development

[Tensor format](nariq/FORMAT.md) · [Packaging and tests](nariq/README.md) · [CUDA results](nariq/cuda-qualification.md) · [llama.cpp docs](docs/)

Report bugs and hardware results in [Issues](https://github.com/nari-labs/nari-llama.cpp/issues). Target `nariq/b12431` for both models. For performance changes, include prefill and decode speeds before and after the change. For Qwen3.8, run the [CUDA parity checks](nariq/cuda-qualification.md).

Contact [founders@narilabs.com](mailto:founders@narilabs.com) for partnerships, compute sponsorships or consulting.

## License

- **MIT** · [llama.cpp and the NariQ additions](LICENSE). The coded layout follows [exllamav3](https://github.com/turboderp-org/exllamav3). See [NOTICE](nariq/NOTICE).
- **Apache 2.0** · [libtrellis](ggml/src/ggml-cuda/libtrellis/LICENSE), [SealKV components](tools/qwen4-p1/seal/sealkv/PROVENANCE.md) and the [Qwen4 chat template](tools/qwen4-p1/gateway/README.md#template-provenance).
