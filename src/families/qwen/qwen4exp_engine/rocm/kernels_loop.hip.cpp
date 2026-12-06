#include <hip/hip_bfloat16.h>
#include <hip/hip_runtime.h>

#include <cstdint>

#include "src/families/qwen/qwen4exp_engine/rocm/loop_adapter.hpp"

namespace gufo::models::qwen4exp::rocm {
namespace {

constexpr float kLoopRmsEps = 1e-6f;

__device__ __forceinline__ float BlockSum256(float val, float* smem) {
  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t lane = tid & 31u;
  const std::uint32_t wave = tid >> 5u;
#pragma unroll
  for (int off = 16; off > 0; off >>= 1)
    val += __shfl_down(val, off, 32);
  if (lane == 0)
    smem[wave] = val;
  __syncthreads();
  float total = 0.0f;
  if (wave == 0) {
    total = lane < 8 ? smem[lane] : 0.0f;
#pragma unroll
    for (int off = 4; off > 0; off >>= 1)
      total += __shfl_down(total, off, 32);
    if (lane == 0)
      smem[0] = total;
  }
  __syncthreads();
  return smem[0];
}

/// Grid: dim3(hc_count, n_tokens), Block: 256.
/// Computes GroupedRMSNorm on `s_prev` and `anchor`, writes `cat = [ns, na]`,
/// computes `s_hat` (per-stream rms_match or mul_ref_rms), and stores `rms_a`.
__launch_bounds__(256) __global__ void LoopWorkspaceEntryNormKernel(
    const float* __restrict__ anchor, const float* __restrict__ s_prev,
    const float* __restrict__ norm_a_w, const float* __restrict__ norm_s_w,
    float* __restrict__ cat_out, float* __restrict__ s_hat_out,
    float* __restrict__ rms_a_out, std::uint32_t hc_count,
    std::uint32_t hidden_size, bool s_hat_rms_match) {
  __shared__ float smem[8];
  const std::uint32_t h = blockIdx.x;
  const std::uint32_t tok = blockIdx.y;
  const std::uint32_t hc_dim = hc_count * hidden_size;
  const std::size_t row_off = static_cast<std::size_t>(tok) * hc_dim +
                              static_cast<std::size_t>(h) * hidden_size;
  const std::size_t w_off = static_cast<std::size_t>(h) * hidden_size;

  float sum_a2 = 0.0f;
  float sum_s2 = 0.0f;
  for (std::uint32_t d = threadIdx.x; d < hidden_size; d += 256) {
    const float av = anchor[row_off + d];
    const float sv = s_prev[row_off + d];
    sum_a2 += av * av;
    sum_s2 += sv * sv;
  }
  const float inv_rms_a =
      rsqrtf(BlockSum256(sum_a2, smem) / static_cast<float>(hidden_size) +
             kLoopRmsEps);
  const float rms_a = 1.0f / inv_rms_a;
  const float inv_rms_s =
      rsqrtf(BlockSum256(sum_s2, smem) / static_cast<float>(hidden_size) +
             kLoopRmsEps);
  if (threadIdx.x == 0)
    rms_a_out[static_cast<std::size_t>(tok) * hc_count + h] = rms_a;

  const std::size_t cat_ns_off =
      static_cast<std::size_t>(tok) * (2ULL * hc_dim) +
      static_cast<std::size_t>(h) * hidden_size;
  const std::size_t cat_na_off = cat_ns_off + hc_dim;

  float sum_ns2 = 0.0f;
  for (std::uint32_t d = threadIdx.x; d < hidden_size; d += 256) {
    const float ns =
        s_prev[row_off + d] * inv_rms_s * (1.0f + norm_s_w[w_off + d]);
    const float na =
        anchor[row_off + d] * inv_rms_a * (1.0f + norm_a_w[w_off + d]);
    cat_out[cat_ns_off + d] = ns;
    cat_out[cat_na_off + d] = na;
    sum_ns2 += ns * ns;
  }
  const float scale_s =
      s_hat_rms_match ? rms_a * rsqrtf(BlockSum256(sum_ns2, smem) /
                                           static_cast<float>(hidden_size) +
                                       kLoopRmsEps)
                      : rms_a;
  for (std::uint32_t d = threadIdx.x; d < hidden_size; d += 256) {
    s_hat_out[row_off + d] = cat_out[cat_ns_off + d] * scale_s;
  }
}

constexpr std::uint32_t kLoopSplitK = 64;

/// Deterministic Split-K coalesced matmul for small m_dim (e.g. rank=128) and
/// large k_dim (8192/16384): Grid dim3(kLoopSplitK, n_tokens), Block 128.
/// Writes partial sums [n_tokens, kLoopSplitK, m_dim] into `partials`.
__launch_bounds__(128) __global__
    void LoopMatmulSplitKKernel(const float* __restrict__ x,
                                const hip_bfloat16* __restrict__ w,
                                float* __restrict__ partials,
                                std::uint32_t n_tokens, std::uint32_t k_dim,
                                std::uint32_t m_dim) {
  const std::uint32_t col = threadIdx.x;
  const std::uint32_t split = blockIdx.x;
  const std::uint32_t tok = blockIdx.y;
  if (col >= m_dim || tok >= n_tokens)
    return;
  const std::uint32_t chunk = (k_dim + kLoopSplitK - 1u) / kLoopSplitK;
  const std::uint32_t k0 = split * chunk;
  const std::uint32_t k1 = min(k0 + chunk, k_dim);
  const float* x_row = x + static_cast<std::size_t>(tok) * k_dim;
  float acc = 0.0f;
  for (std::uint32_t k = k0; k < k1; ++k) {
    acc = fmaf(x_row[k],
               static_cast<float>(w[static_cast<std::size_t>(k) * m_dim + col]),
               acc);
  }
  partials[(static_cast<std::size_t>(tok) * kLoopSplitK + split) * m_dim +
           col] = acc;
}

/// Reduces [n_tokens, kLoopSplitK, m_dim] -> [n_tokens, m_dim]
/// deterministically.
__launch_bounds__(128) __global__
    void LoopMatmulSplitKReduceKernel(const float* __restrict__ partials,
                                      float* __restrict__ out,
                                      std::uint32_t n_tokens,
                                      std::uint32_t m_dim) {
  const std::uint32_t col = threadIdx.x;
  const std::uint32_t tok = blockIdx.x;
  if (col >= m_dim || tok >= n_tokens)
    return;
  const float* p =
      partials + static_cast<std::size_t>(tok) * kLoopSplitK * m_dim;
  float sum = 0.0f;
#pragma unroll
  for (std::uint32_t s = 0; s < kLoopSplitK; ++s)
    sum += p[static_cast<std::size_t>(s) * m_dim + col];
  out[static_cast<std::size_t>(tok) * m_dim + col] = sum;
}

/// Coalesced F32 input [N, K] @ BF16 weight [K, M] -> F32 output [N, M].
/// Grid: dim3((M + 127) / 128, N), Block: 128.
__launch_bounds__(128) __global__
    void LoopMatmulF32Bf16TKernel(const float* __restrict__ x,
                                  const hip_bfloat16* __restrict__ w,
                                  float* __restrict__ out,
                                  std::uint32_t n_tokens, std::uint32_t k_dim,
                                  std::uint32_t m_dim) {
  const std::uint32_t col = blockIdx.x * 128u + threadIdx.x;
  const std::uint32_t tok = blockIdx.y;
  if (col >= m_dim || tok >= n_tokens)
    return;
  const float* x_row = x + static_cast<std::size_t>(tok) * k_dim;
  float acc = 0.0f;
  for (std::uint32_t k = 0; k < k_dim; ++k) {
    acc = fmaf(x_row[k],
               static_cast<float>(w[static_cast<std::size_t>(k) * m_dim + col]),
               acc);
  }
  out[static_cast<std::size_t>(tok) * m_dim + col] = acc;
}

/// Grid: dim3(hc_count, n_tokens), Block: 256.
/// Combines anchor, s_hat, and delta (with optional per-stream
/// delta_rms_match).
__launch_bounds__(256) __global__ void LoopWorkspaceEntryCombineKernel(
    const float* __restrict__ anchor, const float* __restrict__ s_hat,
    const float* __restrict__ delta, const float* __restrict__ rms_a_in,
    const float* __restrict__ gs_tanh, const float* __restrict__ gm_eff,
    float* __restrict__ out, std::uint32_t hc_count, std::uint32_t hidden_size,
    bool delta_rms_match) {
  __shared__ float smem[8];
  const std::uint32_t h = blockIdx.x;
  const std::uint32_t tok = blockIdx.y;
  const std::uint32_t hc_dim = hc_count * hidden_size;
  const std::size_t row_off = static_cast<std::size_t>(tok) * hc_dim +
                              static_cast<std::size_t>(h) * hidden_size;
  const std::size_t w_off = static_cast<std::size_t>(h) * hidden_size;

  float d_scale = 1.0f;
  if (delta_rms_match) {
    float sum_d2 = 0.0f;
    for (std::uint32_t d = threadIdx.x; d < hidden_size; d += 256) {
      const float dv = delta[row_off + d];
      sum_d2 += dv * dv;
    }
    const float rms_a = rms_a_in[static_cast<std::size_t>(tok) * hc_count + h];
    d_scale = rms_a * rsqrtf(BlockSum256(sum_d2, smem) /
                                 static_cast<float>(hidden_size) +
                             kLoopRmsEps);
  }
  for (std::uint32_t d = threadIdx.x; d < hidden_size; d += 256) {
    const float af = anchor[row_off + d];
    const float sh = s_hat[row_off + d];
    const float dv = delta[row_off + d] * d_scale;
    out[row_off + d] =
        af + gs_tanh[w_off + d] * (sh - af) + gm_eff[w_off + d] * dv;
  }
}

/// Grid: dim3(hc_count, n_tokens), Block: 256.
/// Computes GroupedRMSNorm on `s_prev` into `norm_out`.
__launch_bounds__(256) __global__
    void LoopGroupedRmsNormKernel(const float* __restrict__ src,
                                  const float* __restrict__ norm_w,
                                  float* __restrict__ out,
                                  std::uint32_t hc_count,
                                  std::uint32_t hidden_size) {
  __shared__ float smem[8];
  const std::uint32_t h = blockIdx.x;
  const std::uint32_t tok = blockIdx.y;
  const std::uint32_t hc_dim = hc_count * hidden_size;
  const std::size_t row_off = static_cast<std::size_t>(tok) * hc_dim +
                              static_cast<std::size_t>(h) * hidden_size;
  const std::size_t w_off = static_cast<std::size_t>(h) * hidden_size;

  float sum2 = 0.0f;
  for (std::uint32_t d = threadIdx.x; d < hidden_size; d += 256) {
    const float v = src[row_off + d];
    sum2 += v * v;
  }
  const float inv_rms = rsqrtf(
      BlockSum256(sum2, smem) / static_cast<float>(hidden_size) + kLoopRmsEps);
  for (std::uint32_t d = threadIdx.x; d < hidden_size; d += 256) {
    out[row_off + d] = src[row_off + d] * inv_rms * (1.0f + norm_w[w_off + d]);
  }
}

/// Grid: dim3(hc_count, n_tokens), Block: 256.
/// Combines `x` and `delta` (with optional per-stream delta_rms_match to `x`).
__launch_bounds__(256) __global__ void LoopCrossPassMixerCombineKernel(
    const float* __restrict__ x, const float* __restrict__ delta,
    const float* __restrict__ gamma_eff,
    const float* __restrict__ one_plus_dkappa_eff, float* __restrict__ out,
    std::uint32_t hc_count, std::uint32_t hidden_size, bool delta_rms_match) {
  __shared__ float smem[8];
  const std::uint32_t h = blockIdx.x;
  const std::uint32_t tok = blockIdx.y;
  const std::uint32_t hc_dim = hc_count * hidden_size;
  const std::size_t row_off = static_cast<std::size_t>(tok) * hc_dim +
                              static_cast<std::size_t>(h) * hidden_size;
  const std::size_t w_off = static_cast<std::size_t>(h) * hidden_size;

  float d_scale = 1.0f;
  if (delta_rms_match) {
    float sum_x2 = 0.0f;
    float sum_d2 = 0.0f;
    for (std::uint32_t d = threadIdx.x; d < hidden_size; d += 256) {
      const float xv = x[row_off + d];
      const float dv = delta[row_off + d];
      sum_x2 += xv * xv;
      sum_d2 += dv * dv;
    }
    const float rms_x =
        sqrtf(BlockSum256(sum_x2, smem) / static_cast<float>(hidden_size) +
              kLoopRmsEps);
    const float inv_rms_d =
        rsqrtf(BlockSum256(sum_d2, smem) / static_cast<float>(hidden_size) +
               kLoopRmsEps);
    d_scale = rms_x * inv_rms_d;
  }
  for (std::uint32_t d = threadIdx.x; d < hidden_size; d += 256) {
    out[row_off + d] = one_plus_dkappa_eff[w_off + d] * x[row_off + d] +
                       gamma_eff[w_off + d] * (delta[row_off + d] * d_scale);
  }
}

/// Grid: dim3(rank, n_tokens), Block: 256.
/// Computes rank_buf[tok, r] = sum_k x[tok, k] * a_t[k, r].
__launch_bounds__(256) __global__
    void LoopLoraDownKernel(const float* __restrict__ x,
                            const hip_bfloat16* __restrict__ a_t,
                            float* __restrict__ rank_buf, std::uint32_t in_dim,
                            std::uint32_t rank) {
  __shared__ float smem[8];
  const std::uint32_t r = blockIdx.x;
  const std::uint32_t tok = blockIdx.y;
  const float* x_row = x + static_cast<std::size_t>(tok) * in_dim;
  float acc = 0.0f;
  for (std::uint32_t k = threadIdx.x; k < in_dim; k += 256) {
    acc = fmaf(x_row[k],
               static_cast<float>(a_t[static_cast<std::size_t>(k) * rank + r]),
               acc);
  }
  const float total = BlockSum256(acc, smem);
  if (threadIdx.x == 0)
    rank_buf[static_cast<std::size_t>(tok) * rank + r] = total;
}

/// Grid: dim3((out_dim + 127) / 128, n_tokens), Block: 128.
/// Adds sum_r rank_buf[tok, r] * b_eff_t[r, col] into
/// out[tok * out_stride + out_offset + col].
__launch_bounds__(128) __global__
    void LoopLoraUpAddKernel(const float* __restrict__ rank_buf,
                             const hip_bfloat16* __restrict__ b_eff_t,
                             float* __restrict__ out, std::uint32_t out_offset,
                             std::uint32_t out_stride, std::uint32_t rank,
                             std::uint32_t out_dim) {
  const std::uint32_t col = blockIdx.x * 128u + threadIdx.x;
  const std::uint32_t tok = blockIdx.y;
  if (col >= out_dim)
    return;
  const float* r_row = rank_buf + static_cast<std::size_t>(tok) * rank;
  float acc = 0.0f;
  for (std::uint32_t r = 0; r < rank; ++r) {
    acc = fmaf(r_row[r],
               static_cast<float>(
                   b_eff_t[static_cast<std::size_t>(r) * out_dim + col]),
               acc);
  }
  out[static_cast<std::size_t>(tok) * out_stride + out_offset + col] += acc;
}

}  // namespace

void LaunchLoopWorkspaceEntry(const DeviceLoopAdapter& adapter,
                              std::uint32_t pass_idx, const float* anchor,
                              const float* s_prev, float* out, float* cat_buf,
                              float* s_hat_buf, float* rank_buf,
                              float* delta_buf, float* rms_a_buf,
                              std::uint32_t n_tokens, hipStream_t stream) {
  const std::uint32_t hc = adapter.hc_count();
  const std::uint32_t d = adapter.hidden_size();
  const std::uint32_t hc_dim = hc * d;
  const std::uint32_t rank = adapter.rank();
  const auto& gates = adapter.entry_pass(pass_idx);

  hipLaunchKernelGGL(LoopWorkspaceEntryNormKernel, dim3(hc, n_tokens),
                     dim3(256), 0, stream, anchor, s_prev,
                     adapter.entry_norm_a(), adapter.entry_norm_s(), cat_buf,
                     s_hat_buf, rms_a_buf, hc, d, adapter.s_hat_rms_match());
  if (rank <= 128 && kLoopSplitK * rank <= hc_dim) {
    hipLaunchKernelGGL(LoopMatmulSplitKKernel, dim3(kLoopSplitK, n_tokens),
                       dim3(128), 0, stream, cat_buf,
                       static_cast<const hip_bfloat16*>(adapter.entry_a_t()),
                       delta_buf, n_tokens, 2u * hc_dim, rank);
    hipLaunchKernelGGL(LoopMatmulSplitKReduceKernel, dim3(n_tokens), dim3(128),
                       0, stream, delta_buf, rank_buf, n_tokens, rank);
  } else {
    hipLaunchKernelGGL(LoopMatmulF32Bf16TKernel,
                       dim3((rank + 127u) / 128u, n_tokens), dim3(128), 0,
                       stream, cat_buf,
                       static_cast<const hip_bfloat16*>(adapter.entry_a_t()),
                       rank_buf, n_tokens, 2u * hc_dim, rank);
  }
  hipLaunchKernelGGL(LoopMatmulF32Bf16TKernel,
                     dim3((hc_dim + 127u) / 128u, n_tokens), dim3(128), 0,
                     stream, rank_buf,
                     static_cast<const hip_bfloat16*>(adapter.entry_b_t()),
                     delta_buf, n_tokens, rank, hc_dim);
  hipLaunchKernelGGL(LoopWorkspaceEntryCombineKernel, dim3(hc, n_tokens),
                     dim3(256), 0, stream, anchor, s_hat_buf, delta_buf,
                     rms_a_buf, gates.gs_tanh, gates.gm_eff, out, hc, d,
                     adapter.delta_rms_match());
}

void LaunchLoopCrossPassMixer(const DeviceLoopAdapter& adapter,
                              const DeviceLoopAdapter::LayerMixer& mixer,
                              std::uint32_t pass_idx, const float* x,
                              const float* s_prev, float* out, float* norm_buf,
                              float* rank_buf, float* delta_buf,
                              std::uint32_t n_tokens, hipStream_t stream) {
  const std::uint32_t hc = adapter.hc_count();
  const std::uint32_t d = adapter.hidden_size();
  const std::uint32_t hc_dim = hc * d;
  const std::uint32_t rank = adapter.rank();
  const std::size_t pidx =
      pass_idx > 0
          ? std::min<std::size_t>(pass_idx - 1, mixer.passes.size() - 1)
          : 0;
  const auto& gates = mixer.passes[pidx];

  hipLaunchKernelGGL(LoopGroupedRmsNormKernel, dim3(hc, n_tokens), dim3(256), 0,
                     stream, s_prev, mixer.norm_w, norm_buf, hc, d);
  if (rank <= 128 && kLoopSplitK * rank <= hc_dim) {
    hipLaunchKernelGGL(LoopMatmulSplitKKernel, dim3(kLoopSplitK, n_tokens),
                       dim3(128), 0, stream, norm_buf,
                       static_cast<const hip_bfloat16*>(mixer.mix_a_t),
                       delta_buf, n_tokens, hc_dim, rank);
    hipLaunchKernelGGL(LoopMatmulSplitKReduceKernel, dim3(n_tokens), dim3(128),
                       0, stream, delta_buf, rank_buf, n_tokens, rank);
  } else {
    hipLaunchKernelGGL(LoopMatmulF32Bf16TKernel,
                       dim3((rank + 127u) / 128u, n_tokens), dim3(128), 0,
                       stream, norm_buf,
                       static_cast<const hip_bfloat16*>(mixer.mix_a_t),
                       rank_buf, n_tokens, hc_dim, rank);
  }
  hipLaunchKernelGGL(LoopMatmulF32Bf16TKernel,
                     dim3((hc_dim + 127u) / 128u, n_tokens), dim3(128), 0,
                     stream, rank_buf,
                     static_cast<const hip_bfloat16*>(mixer.mix_b_t), delta_buf,
                     n_tokens, rank, hc_dim);
  hipLaunchKernelGGL(LoopCrossPassMixerCombineKernel, dim3(hc, n_tokens),
                     dim3(256), 0, stream, x, delta_buf, gates.gamma_eff,
                     gates.one_plus_dkappa_eff, out, hc, d,
                     adapter.delta_rms_match());
}

void LaunchLoopLoraAdd(const DeviceLoopAdapter::LoraPair& lora, const float* x,
                       float* out, std::uint32_t out_offset,
                       std::uint32_t out_stride, float* rank_buf,
                       std::uint32_t n_tokens, hipStream_t stream) {
  if (lora.empty() || n_tokens == 0)
    return;
  hipLaunchKernelGGL(LoopLoraDownKernel, dim3(lora.rank, n_tokens), dim3(256),
                     0, stream, x, static_cast<const hip_bfloat16*>(lora.a_t),
                     rank_buf, lora.in_dim, lora.rank);
  hipLaunchKernelGGL(LoopLoraUpAddKernel,
                     dim3((lora.out_dim + 127u) / 128u, n_tokens), dim3(128), 0,
                     stream, rank_buf,
                     static_cast<const hip_bfloat16*>(lora.b_eff_t), out,
                     out_offset, out_stride, lora.rank, lora.out_dim);
}

}  // namespace gufo::models::qwen4exp::rocm
