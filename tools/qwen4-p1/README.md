# NariQ Qwen4 on one NVIDIA GPU

This Linux build runs the [Qwen4-35B-A3B GGUF](https://huggingface.co/nari-labs/Qwen4-35B-A3B-NariQ-GGUF) with packed GPU experts, a separate Q8 Engram table and refitted 4-bit SealKV.
The builder applies the server changes to a copy of the source tree and checks the patches before compiling.
For the prebuilt version, use the [one-command quickstart](https://huggingface.co/nari-labs/Qwen4-35B-A3B-NariQ-GGUF#quickstart).

## Choose a profile

| Profile | Slots | Context per slot | Prompt batch | Intended hardware |
| --- | ---: | ---: | ---: | --- |
| `12gb` | 1 | 131,584 | 128 | One 12 GiB GPU and 32 GiB system RAM |
| `h100` | 8 | 262,144 | 1,024 | One H100 80 GB |

Each context includes both the prompt and generated tokens. The server
aborts oversized requests with context shifting disabled. Prefill and
decode share the same card. A long tool response can slow other users.

The single-session profile peaked at **12,143 MiB** on an H100 with
131,161 prompt tokens and 384 generated tokens. That leaves **145 MiB**
below 12 GiB. A full 131,072-token input leaves room for 512 output tokens
including template overhead. Close GPU-heavy desktop apps. A different
driver, GPU architecture or display allocation can consume that margin.
This is an H100 measurement. Physical 12 GiB GPUs with 32 GiB system RAM
remain unverified.

The input embedding and Engram table together map about 21.2 GiB on the
host. The GPU holds all transformer layers and experts. The profile has
no automatic layer offload or smaller-context fallback.

## Build from the fork root

Use Python 3.11 or newer, CMake with Unix Makefiles, GNU patch, g++,
binutils (nm and readelf), a CUDA C++ toolchain and the usual llama.cpp
build dependencies. Use the same nvcc on PATH and in CUDACXX. The reference build
used CUDA 13.0. Specify the target compute capability with the decimal
point removed. The available targets are 86, 89 and 90. Build on the target
host since the CPU library may use native instructions.

From the root of the `nariq/b12431` branch, choose a fresh output directory outside the checkout.

```sh
GPU=0
PY=python3.12
TOOLS=tools/qwen4-p1
ARCH=$(nvidia-smi -i "$GPU" --query-gpu=compute_cap --format=csv,noheader | tr -d '[:space:].')
export CUDACXX="$(command -v nvcc)"
OUT="$HOME/.cache/nari-llama.cpp/nariq-qwen4-sm$ARCH"
"$PY" -B "$TOOLS/test_p1.py"
"$PY" -B "$TOOLS/build.py" "$OUT" --arch "$ARCH" --jobs 4 --start
```

The builder disables UI downloads and writes `p1.json` after the build succeeds.
Keep the build directory for subsequent launches.

## Serve

In the same shell, download both GGUF files with [uv](https://docs.astral.sh/uv/), or set `MODEL` and `ENGRAM` to existing copies.

```sh
WEIGHTS="$HOME/models/nariq-qwen4"
uvx --from huggingface-hub hf download nari-labs/Qwen4-35B-A3B-NariQ-GGUF \
  qwen4-35b-a3b-nariq-2p50-vram-p1-no-ple.gguf qwen4-35b-a3b-ple-q8_0.gguf --local-dir "$WEIGHTS"
MODEL="$WEIGHTS/qwen4-35b-a3b-nariq-2p50-vram-p1-no-ple.gguf"
ENGRAM="$WEIGHTS/qwen4-35b-a3b-ple-q8_0.gguf"
```

The launcher verifies
both SHA-256 digests and the local runtime before it starts. It listens on
loopback only, without authentication. Anyone with local access can send
requests. Use the launcher each time. Calling the underlying server
directly would omit the packed cache and fusion hooks.

```sh
"$PY" -B "$TOOLS/serve.py" "$OUT" --model "$MODEL" --engram "$ENGRAM" --profile 12gb --gpu "$GPU" --port 8080 --start
```

For eight sessions use `--profile h100`. The GPU index is the local physical
index from `nvidia-smi`. Omit `--start` for a command preview or replace it
with `--check` to verify the files without starting the server. To check the API
from a second shell, run

```sh
curl --fail http://127.0.0.1:8080/health
curl --fail http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"What is 7 times 9?"}],"max_tokens":512}'
```

## Agent requests and optional GPU vision

Send the complete conversation each turn. A stable `X-P1-Session` header
helps reuse cached text. For Claude Code, set
`CLAUDE_CODE_GATEWAY_HINT_HEADERS=1` on the client to request text-only
compaction. Both generation and token counting apply the same template.
See [request handling](gateway/README.md) for cancellation, request limits
and an agent smoke test. The launcher starts one server on one GPU. A
multi-GPU benchmark harness, load balancer and agent client are separate.

For image input on H100, set `PROJECTOR` to the matching F16 projector
(`qwen4-f16.gguf`). It adds 899,283,200 bytes on disk. Start a fresh process
with the same two text files and the extra flag.

```sh
uvx --from huggingface-hub hf download nari-labs/Qwen4-35B-A3B-NariQ-GGUF qwen4-f16.gguf --local-dir "$WEIGHTS"
PROJECTOR="$WEIGHTS/qwen4-f16.gguf"
"$PY" -B "$TOOLS/serve.py" "$OUT" --model "$MODEL" --engram "$ENGRAM" \
  --profile h100 --gpu "$GPU" --mmproj "$PROJECTOR" --start
```

The [vision worker](vision/README.md) encodes images on a separate GPU stream.
Text proceeds during image encoding. Image requests and large prefills still
reduce throughput. The `12gb` profile accepts text only.

## Verify the running server

Confirm `offloaded 41/41 layers to GPU`, the expected per-slot context
and `P1 SealKV graph refit active` in the log. On shutdown check that the
SealKV summary has zero errors. This path uses the native Q4 allocation
for compressed key and value data, plus a short higher-precision tail.
The sparse attention index has its own storage. There is no full BF16 KV
copy. The microbatch limit is 128. One in-memory checkpoint per text slot
keeps the recurrent state, sparse attention index and compact tail in sync.
The H100 profile interleaves two decode turns with long prompt slices.
On shutdown, check both SealKV summaries for zero errors.

The opt-in build sends packed Q4 attention directly to SealKV. Only that
path skips the temporary FP16 conversion buffer. Ordinary Flash Attention
keeps its normal workspace. The server rejects unsupported slot and cache
operations. The standard launcher clears inherited engine overrides and
never opens a benchmark token recording pipe.

The loader checks the locally generated manifest for accidental changes.
Use a trusted build directory. No code, model or benchmark data is uploaded.
The encoder and codebook provenance is in [the SealKV notice](seal/sealkv/PROVENANCE.md).
