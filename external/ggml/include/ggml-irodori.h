#pragma once

#include "ggml.h"
#include <cstring>

// Private graph contract shared by the v5 builder and the CUDA backend.
// Keep the generic custom callback, task count and userdata intact.
namespace ggml_irodori {
enum class Kernel : int32_t { prepare, softmax, gate, norm, residual };
constexpr int tag = 0x49524f35;
constexpr int tail = GGML_MAX_OP_PARAMS / sizeof(int32_t) - 3;
static_assert(tail * sizeof(int32_t) >= 3 * sizeof(void *));

inline void mark(ggml_tensor *node, Kernel kernel, float eps = 0) {
    node->op_params[tail] = tag;
    node->op_params[tail + 1] = static_cast<int32_t>(kernel);
    std::memcpy(node->op_params + tail + 2, &eps, sizeof(eps));
}

inline bool handles(const ggml_tensor *node) {
    return node->op == GGML_OP_CUSTOM && node->op_params[tail] == tag &&
           node->op_params[tail + 1] >= 0 &&
           node->op_params[tail + 1] <= static_cast<int32_t>(Kernel::residual);
}

// The small F32 MMA kernel explicitly rounds to TF32, even when cuBLAS
// has TF32 disabled. Scope this opt-out to the requesting graph.
inline void require_f32(ggml_cgraph *graph) {
    for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
        auto *node = ggml_graph_node(graph, i);
        if ((node->op == GGML_OP_MUL_MAT || node->op == GGML_OP_MUL_MAT_PACK4) &&
            node->src[0]->type == GGML_TYPE_F32) {
            node->op_params[tail] = tag;
        }
    }
}
} // namespace ggml_irodori
