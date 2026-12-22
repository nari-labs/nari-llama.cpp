# P1 GPU vision and prompt scheduling

Use the [P1 launcher](../README.md) with `--profile h100 --mmproj "$PROJECTOR"` for the
matching F16 projector. The launcher checks the model, projector and runtime, then loads
`vision.so` before SealKV. The 12 GiB profile is text only.

The eight-slot profile gives active decoders two turns between long prompt slices,
including when the server runs without a projector. Short prompts can share a batch.
The native logical batch holds up to 1,024 tokens. An isolated prompt slice contains
at most 128 rows, preserving the physical batch shape and checkpoint offsets.

One worker encodes images on a lower-priority CUDA stream. The server thread feeds
the projected rows to the language model in slices, with the original M-RoPE positions.
Disconnecting drops queued work. An encode already in flight can finish safely after
its slot has been reused. Image histories skip text checkpoints because image positions
and physical cache rows differ. Switching between text and image histories resets the
slot cache.

Stream priority is a scheduling hint. Long prompts and image processing still compete
with decoding for GPU time.

## Checks

From the fork root, run the CPU-only tests with a C++17 compiler and GNU binutils.

```sh
python3 -B tools/qwen4-p1/vision/check.py
```

For an unscored overlap test, redirect the launcher’s output to a fresh log with
`>server.log 2>&1`. Wait for the dedicated H100 server to become ready, then run
the following command in a second shell. It uses all eight slots.

```sh
python3 -B tools/qwen4-p1/vision/smoke.py --log server.log --port 8080 --start
```

Six text streams run alongside two image sessions. The test disconnects one image
request after the server starts handling its image batch, waits for cancellation
and reuses the same slot for text and images. It checks both color replies and
reports stream progress and the longest observed gap. A streaming event can contain
more than one token.

On shutdown, inspect the `P1 vision async`, `P1 vision CUDA`, `P1 prefill` and
`P1 SealKV` summaries. A deliberate cancellation should appear separately from errors.
