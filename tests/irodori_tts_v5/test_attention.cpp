#include "test_assert.h"

#include <ggml-alloc.h>
#include <ggml-cuda.h>
#include <ggml-irodori.h>

#include <iostream>
#include <vector>

namespace {
using engine::test::require;

void check_softmax(ggml_backend_t backend, int width) {
  auto *ctx = ggml_init({1024 * 1024, nullptr, true});
  require(ctx != nullptr, "context allocation");
  auto *scores = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, width, 3, 20, 2);
  auto *mask = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, width, 3, 1, 2);
  auto *reference = ggml_soft_max_ext(ctx, scores, mask, 0.125f, 0);
  ggml_tensor *args[] = {scores, mask};
  auto *actual = ggml_custom_4d(ctx, GGML_TYPE_F32, width, 3, 20, 2, args, 2, nullptr, 1, nullptr);
  ggml_set_name(actual, "v5soft");
  require(!ggml_backend_supports_op(backend, actual), "an unrelated custom op cannot opt in by name");
  ggml_irodori::mark(actual, ggml_irodori::Kernel::softmax);
  ggml_set_name(actual, "probabilities");
  require(ggml_backend_supports_op(backend, actual), "masked softmax dispatch");
  auto *graph = ggml_new_graph_custom(ctx, 32, false);
  ggml_build_forward_expand(graph, reference);
  ggml_build_forward_expand(graph, actual);
  auto buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
  require(buffer != nullptr, "device allocation");
  std::vector<float> data(ggml_nelements(scores));
  for (size_t i = 0; i < data.size(); ++i) {
    data[i] = float(int(i * 37 % 197) - 98) / 7;
  }
  std::vector<ggml_fp16_t> bias(ggml_nelements(mask), 0);
  for (int row = 0; row < 6; ++row) {
    bias[row * width + row] = 0xfc00; // negative infinity
  }
  ggml_backend_tensor_set(scores, data.data(), 0, ggml_nbytes(scores));
  ggml_backend_tensor_set(mask, bias.data(), 0, ggml_nbytes(mask));
  require(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS, "compute");
  std::vector<float> expected(data.size());
  ggml_backend_tensor_get(reference, expected.data(), 0, ggml_nbytes(reference));
  ggml_backend_tensor_get(actual, data.data(), 0, ggml_nbytes(actual));
  require(data == expected, "softmax reduction mismatch, width " + std::to_string(width));
  ggml_backend_cuda_clear_graph(backend, graph);
  ggml_backend_buffer_free(buffer);
  ggml_free(ctx);
}
} // namespace

int main() {
  if (!ggml_backend_cuda_get_device_count()) return 77;
  auto backend = ggml_backend_cuda_init(0);
  if (!backend) return 1;
  ggml_tensor probe{};
  probe.op = GGML_OP_CUSTOM;
  ggml_irodori::mark(&probe, ggml_irodori::Kernel::softmax);
  if (!ggml_backend_supports_op(backend, &probe)) {
    ggml_backend_free(backend);
    return 77;
  }
  try {
    for (int width : {31, 128, 257, 492, 513, 1024}) check_softmax(backend, width);
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
  ggml_backend_free(backend);
  return 0;
}
