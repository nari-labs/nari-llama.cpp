#ifndef GGML_SYCL_TRELLIS_HPP
#define GGML_SYCL_TRELLIS_HPP

#include "common.hpp"

// GGML_OP_TRELLIS (ggml_trellis_mul_mat) on SYCL. The device pipeline runs the
// input transform, the decoded product, the output transform and the gathers on
// device; shapes it does not handle fall back to the CPU reference (see
// trellis.cpp).
void ggml_sycl_trellis(ggml_backend_sycl_context & ctx, ggml_tensor * dst);

// NeonRank3: the single definition of "the device path handles this node".
// trellis.cpp's dispatcher and ggml-sycl.cpp's graph-compatibility guard both
// call this, so graph capture can be enabled exactly for the shapes that have no
// host synchronisation and disabled for the ones that still fall back to the CPU
// reference (which does memcpy().wait() per row).
bool ggml_sycl_trellis_is_device_path(const ggml_tensor * dst);

#endif // GGML_SYCL_TRELLIS_HPP
