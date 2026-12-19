#pragma once
#include "common.cuh"
#include "ggml-irodori.h"
namespace ggml_irodori {
// Preserve the two independent 32-lane reductions of the 64-wide ggml RMS norm.
__global__ void prepare_qk(float *o, const float *x, const float *k, const float *qw, const float *kw,
                           const int *pos, int F, int L, float eps, float base) {
  int i = blockIdx.x * 8 + threadIdx.y, h = i % 20, t = i / 20, b = blockIdx.y, j = threadIdx.x;
  if (t >= F + L)
    return;
  bool key = t >= F;
  int f = t - key * F;
  float *out = o + 64 * ((key ? gridDim.y * 20 * F : 0) + (b * 20 + h) * (key ? L : F) + f);
  if (f >= F) {
    ((float2 *)out)[j] = ((const float2 *)k)[((b * (L - F) + f - F) * 20 + h) * 32 + j];
    return;
  }
  const float *p = x + ((b * F + f) * 80 + key * 20 + h) * 64;
  float a = p[j], d = p[j + 32];
  float sum = warp_reduce_sum(a * a) + warp_reduce_sum(d * d);
  float r = rsqrtf(sum / 64.f + eps);
  const float *w = (key ? kw : qw) + 64 * h;
  a = (a * r) * w[j];
  d = (d * r) * w[j + 32];
  if (h < 10) {
    float u = __shfl_sync(~0u, a, j & ~1), v = __shfl_sync(~0u, a, j | 1);
    float m = __shfl_sync(~0u, d, j & ~1), n = __shfl_sync(~0u, d, j | 1);
    float s, c;
    sincosf(pos[f] * powf(base, float(j / 2)), &s, &c);
    a = j % 2 ? u * s + v * c : u * c - v * s;
    sincosf(pos[f] * powf(base, float(j / 2 + 16)), &s, &c);
    d = j % 2 ? m * s + n * c : m * c - n * s;
  }
  out[j] = a;
  out[j + 32] = d;
}
__global__ void transpose_values(float *o, const float *x, const float *v, int F, int L) {
  __shared__ float tile[32][33];
  int b = blockIdx.z, h = blockIdx.y / 2, col = blockIdx.y % 2 * 32, row = blockIdx.x * 32, j = threadIdx.x;
#pragma unroll
  for (int i = threadIdx.y; i < 32; i += 8) {
    int f = row + i;
    if (f < L)
      tile[i][j] =
          (f < F ? x + ((b * F + f) * 80 + 40 + h) * 64 : v + ((b * (L - F) + f - F) * 20 + h) * 64)[col + j];
  }
  __syncthreads();
  if (row + j < L)
    for (int i = threadIdx.y; i < 32; i += 8)
      o[((b * 20 + h) * 64 + col + i) * L + row + j] = tile[j][i];
}
__global__ void gate_output(float *o, const float *x, const float *p, int F) {
  int i = blockIdx.x * 256 + threadIdx.x, b = blockIdx.y;
  if (i >= F * 1280)
    return;
  int f = i / 1280, h = i / 64 % 20;
  float g = p[(b * F + f) * 5120 + 3840 + i % 1280];
  o[b * F * 1280 + i] = x[((b * 20 + h) * F + f) * 64 + i % 64] * (1.f / (1.f + expf(-g)));
}
__global__ void masked_softmax(float *o, const float *x, const half *mask, int L) {
  int i = threadIdx.x, r = ((blockIdx.z * 20 + blockIdx.y) * gridDim.x + blockIdx.x) * L;
  mask += (blockIdx.z * gridDim.x + blockIdx.x) * L;
  __shared__ float mx[32], sm[32];
  float v[4], m = -INFINITY;
#pragma unroll
  for (int j = 0; j < 4; j++) {
    int t = i + j * 256;
    v[j] = t < L ? x[r + t] * .125f + __half2float(mask[t]) : -INFINITY;
    m = fmaxf(m, v[j]);
  }
  m = block_reduce<block_reduce_method::MAX, 256>(m, mx);
#pragma unroll
  for (int j = 0; j < 4; j++)
    v[j] = expf(v[j] - m);
  // Match XOR reduction offsets 16, 8, 4, 2, 1 across the logical warps.
  float a = warp_reduce_sum(v[0]) + warp_reduce_sum(v[2]);
  float b = warp_reduce_sum(v[1]) + warp_reduce_sum(v[3]);
  if (i % 32 == 0)
    sm[i / 32] = a + b;
  __syncthreads();
  float sum = i % 32 < 8 ? sm[i % 32] : 0.f;
  float inv = 1.f / warp_reduce_sum(sum);
#pragma unroll
  for (int j = 0; j < 4; j++)
    if (i + 256 * j < L)
      o[r + i + 256 * j] = v[j] * inv;
}
__global__ void residual(float *o, const float *x, const float *y, const float *g) {
  int i = blockIdx.x * 256 + threadIdx.x;
  o[i] = x[i] + __fmul_rn(y[i], g[i % 1280]);
}
__global__ void adaptive_norm(float *o, const float *x, const float *s, const float *m, float eps,
                              int ncols) {
  int i = threadIdx.x, r = blockIdx.x * 1280;
  __shared__ float sums[32];
  float a = x[r + i], b = i < 256 ? x[r + i + 1024] : 0;
  // Keep the runtime divisor and the baseline multiply/add rounding boundaries.
  float q = block_reduce<block_reduce_method::SUM, 1024>(__fmaf_rn(b, b, __fmul_rn(a, a)), sums);
  float k = rsqrtf(q / ncols + eps);
  o[r + i] = __fmul_rn(k * a, 1 + s[i]) + m[i];
  if (i < 256)
    o[r + i + 1024] = __fmul_rn(k * b, 1 + s[i + 1024]) + m[i + 1024];
}

static void compute(ggml_backend_cuda_context &ctx, ggml_tensor *dst) {
  auto arg = [&](int i) { return (float *)dst->src[i]->data; };
  auto *o = (float *)dst->data;
  auto st = ctx.stream();
  const auto kernel = static_cast<Kernel>(dst->op_params[tail + 1]);
  float eps;
  memcpy(&eps, dst->op_params + tail + 2, sizeof(eps));

  if (kernel == Kernel::softmax) {
    dim3 grid(dst->ne[1], 20, dst->ne[3]);
    masked_softmax<<<grid, 256, 0, st>>>(o, arg(0), (half *)arg(1), dst->ne[0]);
  } else if (kernel == Kernel::norm) {
    adaptive_norm<<<dst->ne[1] * dst->ne[2], 1024, 0, st>>>(o, arg(0), arg(1), arg(2), eps, dst->ne[0]);
  } else if (kernel == Kernel::residual) {
    residual<<<dst->ne[1] * dst->ne[2] * 5, 256, 0, st>>>(o, arg(0), arg(1), arg(2));
  } else if (kernel == Kernel::prepare) {
    int F = dst->src[0]->ne[1], B = dst->src[0]->ne[2], L = F + dst->src[1]->ne[2];
    prepare_qk<<<dim3(((F + L) * 20 + 7) / 8, B), dim3(32, 8), 0, st>>>(
        o, arg(0), arg(1), arg(3), arg(4), (int *)arg(5), F, L, eps, powf(10000.f, -2.f / 64));
    transpose_values<<<dim3((L + 31) / 32, 40, B), dim3(32, 8), 0, st>>>(o + (F + L) * 1280 * B, arg(0),
                                                                         arg(2), F, L);
  } else {
    GGML_ASSERT(kernel == Kernel::gate);
    int F = dst->ne[1], B = dst->ne[2];
    gate_output<<<dim3(F * 5, B), 256, 0, st>>>(o, arg(0), arg(1), F);
  }
}

} // namespace ggml_irodori
