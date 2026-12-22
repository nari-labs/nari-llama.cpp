#pragma once

#include "encoder.h"
#include "llama-cpp.h"

namespace p1_vision {
// Same rows, absolute M-RoPE coordinates and logits policy as the pinned
// mtmd_helper_decode_image_chunk. Only the original context thread touches
// llama_process. Never put image and text rows into the same physical batch.
inline int decode_slice(llama_context * ctx, llama_seq_id seq, const mtmd_image_tokens * image,
                        const float * embd, llama_pos base, size_t offset, size_t count) {
    const auto width = size_t(llama_model_n_embd_inp(llama_get_model(ctx)));
    llama_batch_ext_ptr batch(llama_batch_ext_init(ctx));
    if (!batch || !width || !embd || !image || count == 0 || count > rows) return -1;
    for (size_t i = offset; i < offset + count; ++i) {
        auto p = mtmd_image_tokens_get_decoder_pos(image, base, i);
        llama_pos pos[4] = { llama_pos(p.t), llama_pos(p.y), llama_pos(p.x), llama_pos(p.z) };
        int idx = llama_batch_ext_add_embd(batch.get(), seq, { embd + i * width, 1, width });
        if (idx < 0 || !llama_batch_ext_set_pos(batch.get(), idx, pos)) return -1;
    }
    return llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get());
}
} // namespace p1_vision
