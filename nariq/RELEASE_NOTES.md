**NariQ Qwen4-35B-A3B can now run a 128K context on a single GPU with 12 GiB of available VRAM.** This release also updates the Linux launcher for Qwen3.8-27B and brings the standard GGUF build to llama.cpp [b12974](https://github.com/ggml-org/llama.cpp/releases/tag/b12974).

## Qwen4-35B-A3B · 2.5 bpw

[Model and benchmarks](https://huggingface.co/nari-labs/Qwen4-35B-A3B-NariQ-GGUF) · [Run guide](https://huggingface.co/nari-labs/Qwen4-35B-A3B-NariQ-GGUF/blob/7461b5c36f218ab1cf2b0af11965185ec50460aa/RUNNING.md) · [Build from source](https://github.com/nari-labs/nari-llama.cpp/blob/b12974-nariv1/tools/qwen4-p1/README.md)

Linux x86-64, AVX2, NVIDIA driver 580+, compute capability 8.6, 8.9 or 9.0 and [uv](https://docs.astral.sh/uv/). Allow 36 GB of disk space and 32 GiB of system RAM.

```bash
uv run --script "$(uvx --from huggingface-hub hf download nari-labs/Qwen4-35B-A3B-NariQ-GGUF run.py --revision 7461b5c36f218ab1cf2b0af11965185ec50460aa -q)" --start
```

Connect an OpenAI-compatible client to `http://127.0.0.1:8080/v1` with model `Qwen/Qwen4-35B-A3B`. The launcher downloads the matching CUDA runtime and both GGUF files from Hugging Face. All transformer layers and experts stay on the GPU. The input embeddings and Q8 Engram table use system RAM.

We tested 131,161 input tokens and 384 generated tokens on an H100 with 12,287 MiB available. The 4-bit SealKV cache kept the session within that budget. A physical 12 GB consumer card remains unverified, and desktop applications can use the remaining VRAM.

## Qwen3.8-27B · 3.0, 2.5 or 2.0 bpw

[Model and benchmarks](https://huggingface.co/nari-labs/Qwen3.8-27B-NariQ-GGUF) · [Linux setup](https://github.com/nari-labs/nari-llama.cpp/blob/b12974-nariv1/nariq/README-release.md)

Linux x86-64, NVIDIA driver 570+, compute capability 8.0+ and curl.

```bash
curl -fsSLO https://github.com/nari-labs/nari-llama.cpp/releases/download/b12974-nariv1/run.sh
bash run.sh 3.0
```

Open [localhost:8080](http://127.0.0.1:8080) to chat. Replace `3.0` with `2.5` or `2.0` for a smaller model. The launcher checks existing downloads when upgrading and reuses valid files. Use `--port 8081` to run alongside Qwen4.

## Standard GGUF models

Download both Linux archives below into one directory. They include the server, CLI and CUDA 12.8 libraries for standard GGUFs and NariQ Qwen3.8. Qwen4 uses the separate launcher above.

```bash
mkdir -p nari-llama.cpp
tar -xzf nari-llama.cpp-b12974-nariv1-bin-linux-cuda-12.8-x64.tar.gz --strip-components=1 -C nari-llama.cpp
tar -xzf cudart-nari-llama.cpp-b12974-nariv1-linux-cuda-12.8-x64.tar.gz --strip-components=1 -C nari-llama.cpp
./nari-llama.cpp/llama-server -m model.gguf --port 8080
```

Replace `model.gguf` with your file. Verify downloaded assets with `sha256sum -c SHA256SUMS --ignore-missing`.

<!-- windows -->
Windows users can download the experimental `win-cuda-12.8-x64.zip` archives and `run.ps1`.
<!-- /windows -->
<!-- linux-only -->
For native Windows and Docker, use the [previous Qwen3.8 release](https://github.com/nari-labs/nari-llama.cpp/releases/tag/b12431-nariv0).
<!-- /linux-only -->
Apple Silicon users can [build the Qwen3.8 Metal backend](https://github.com/nari-labs/nari-llama.cpp/blob/b12974-nariv1/nariq/README-metal.md).

The Linux binaries were built from [186b163](https://github.com/nari-labs/nari-llama.cpp/commit/186b163593dbcb022256ca3fe447632e59d70e60). The bundled launcher also fixes a false CPU warning on multi-GPU systems.

[Source and licenses](https://github.com/nari-labs/nari-llama.cpp/tree/b12974-nariv1#license)
