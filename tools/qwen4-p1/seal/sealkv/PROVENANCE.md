# SealKV sources for Qwen4 P1

Copyright 2026 The SealKV Authors. The files in this directory come from
[Dao-AILab SealKV at 47633f1](https://github.com/Dao-AILab/sealkv-kv-quant-inference/tree/47633f1d5b9b5d20afb179147c17b46c9a18cc1c).
See [LICENSE](LICENSE) for Apache-2.0 and [NOTICE](NOTICE) for the upstream notice.
The upstream notice also describes files outside this subset.

- `encoder_intrinsics.h` is an unchanged copy of `sealkv/csrc/encoder_intrinsics.h`.
- `viterbi.cuh` retains the two-pass K4 kernel from `sealkv/csrc/encode_k4.cu`.
  P1 removes the PyTorch bindings and other encoder paths. A device-side count
  gates block and row processing on CUDA graph replay.
- `constants.cuh` contains the 1,024 values from `sealkv/data/codebook_L10_bf16.bin`
  converted to IEEE half bit patterns. The original BF16 table has SHA-256
  `508e632a14d78a9bac147662e749bd85015c93f8066dd3d825b413ba4c8c341d`.
  The signs follow `sealkv/rotation.py` with 128 channels and CPU seed 0.
  P1 incorporates the factor 1/sqrt(128) into each sign.
