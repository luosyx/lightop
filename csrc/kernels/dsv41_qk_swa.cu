// SPDX-License-Identifier: Apache-2.0
// DeepSeek V4.1 K1 Q head norm, RoPE and paged V4 SWA store on gfx938.
#include "dsv41_qk_swa.h"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#ifdef USE_ROCM
#include <hip/hip_runtime.h>
#include <hip/hip_fp8.h>
#endif

namespace lightop::attention {
namespace {

#ifdef USE_ROCM
using Bf16 = c10::BFloat16;
constexpr int kHead = 512;
constexpr int kNope = 448;
constexpr int kWarp = 32;
constexpr int kThreads = 256;
constexpr int kWarps = kThreads / kWarp;
constexpr int kV4Payload = 576;
constexpr int kV4Scales = 8;

template <int Width>
__device__ __forceinline__ float sum_lanes(float x) {
  for (int offset = Width / 2; offset > 0; offset /= 2) {
    x += __shfl_xor(x, offset, Width);
  }
  return x;
}

__device__ __forceinline__ float max_lanes(float x) {
  for (int offset = kWarp / 2; offset > 0; offset /= 2) {
    x = fmaxf(x, __shfl_xor(x, offset, kWarp));
  }
  return x;
}

__device__ __forceinline__ void rotate(float& x, float& y, const float* frequency) {
  const float real = x * frequency[0] - y * frequency[1];
  y = x * frequency[1] + y * frequency[0];
  x = real;
}

__global__ void qk_swa(const Bf16* q, const Bf16* kv, const Bf16* kv_weight,
                       const float* frequencies, const int64_t* positions,
                       const int32_t* slots, uint8_t* cache, Bf16* q_out,
                       int heads, int tokens, int page_size, int64_t page_stride,
                       int64_t kv_stride, int64_t q_out_stride, float eps, bool normalize_q) {
#if defined(__gfx938__)
  const int lane = threadIdx.x % kWarp;
  const int warp = threadIdx.x / kWarp;
  const int q_blocks = (tokens * heads + kWarps - 1) / kWarps;

  if (blockIdx.x < q_blocks) {
    const int item = blockIdx.x * kWarps + warp;
    if (item >= tokens * heads) return;
    const int token = item / heads;
    const int head = item % heads;
    const Bf16* in = q + item * kHead;
    Bf16* out = q_out + token * q_out_stride + head * kHead;
    const float* freq = frequencies + positions[token] * (kHead - kNope);
    float sum = 0.0f;
    float data[2][8];
#pragma unroll
    for (int tile = 0; tile < 2; ++tile) {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const float x = in[tile * kThreads + lane * 8 + i];
        data[tile][i] = x;
        if (normalize_q) sum += x * x;
      }
    }
    const float inv = normalize_q ? rsqrtf(sum_lanes<kWarp>(sum) / kHead + eps) : 1.0f;
#pragma unroll
    for (int tile = 0; tile < 2; ++tile) {
#pragma unroll
      for (int i = 0; i < 8; i += 2) {
        const int dim = tile * kThreads + lane * 8 + i;
        // The DAS Q reference rounds the normalized head before applying RoPE.
        float x = Bf16(data[tile][i] * inv);
        float y = Bf16(data[tile][i + 1] * inv);
        if (dim >= kNope) {
          const float* pair = freq + dim - kNope;
          if (normalize_q) {
            rotate(x, y, pair);
          } else {
            // Match the DAS flat RoPE kernel: round x * sin first, then fuse x * cos.
            const float real = fmaf(x, pair[0], -y * pair[1]);
            y = fmaf(y, pair[0], x * pair[1]);
            x = real;
          }
        }
        out[dim] = Bf16(x);
        out[dim + 1] = Bf16(y);
      }
    }
    return;
  }

  const int token = static_cast<int>(blockIdx.x) - q_blocks;
  const int slot = slots[token];
  if (slot < 0) return;
  const int dim = threadIdx.x * 2;
  const Bf16* in = kv + token * kv_stride + dim;
  float x = in[0], y = in[1];
  __shared__ float partial[kWarps];
  const float local_sum = sum_lanes<kWarp>(x * x + y * y);
  if (lane == 0) partial[warp] = local_sum;
  __syncthreads();
  const float inv = rsqrtf(sum_lanes<kWarps>(partial[lane % kWarps]) / kHead + eps);
  x = x * inv * static_cast<float>(kv_weight[dim]);
  y = y * inv * static_cast<float>(kv_weight[dim + 1]);

  uint8_t* page = cache + static_cast<int64_t>(slot / page_size) * page_stride;
  const int row = slot % page_size;
  uint8_t* payload = page + row * kV4Payload;
  if (dim >= kNope) {
    rotate(x, y, frequencies + positions[token] * (kHead - kNope) + dim - kNope);
    Bf16* rope = reinterpret_cast<Bf16*>(payload + kNope);
    rope[dim - kNope] = Bf16(x);
    rope[dim - kNope + 1] = Bf16(y);
  } else {
    const float peak = fmaxf(1.e-4f, max_lanes(fmaxf(fabsf(x), fabsf(y))));
#if HIP_FP8_TYPE_FNUZ
    constexpr float fp8_max = 224.f;
#else
    constexpr float fp8_max = 448.f;
#endif
    const uint32_t scale_bits = __float_as_uint(peak / fp8_max);
    const uint32_t scale = (scale_bits >> 23) + ((scale_bits & 0x7fffffu) != 0);
    const float inv_scale = __uint_as_float((254u - scale) << 23);
    const auto packed = __hip_fp8x2_e4m3{make_float2(
        fmaxf(-fp8_max, fminf(fp8_max, x * inv_scale)),
        fmaxf(-fp8_max, fminf(fp8_max, y * inv_scale)))};
    reinterpret_cast<uint16_t*>(payload)[threadIdx.x] = packed.__x;
    if (lane == 0) {
      page[page_size * kV4Payload + row * kV4Scales + warp] = static_cast<uint8_t>(scale);
    }
  }
#endif
}
#endif

}  // namespace

void dsv41_qk_swa(const at::Tensor& q, const at::Tensor& kv,
                  const at::Tensor& kv_weight, const at::Tensor& frequencies,
                  const at::Tensor& positions, const at::Tensor& slots,
                  at::Tensor& cache, at::Tensor& q_out,
                  int64_t page_size, double epsilon, bool normalize_q) {
#ifdef USE_ROCM
  // Keep the device-ISA guard inside the kernel definition on multi-arch builds.
  TORCH_CHECK(q.is_cuda() && q.scalar_type() == at::kBFloat16 && q.is_contiguous() &&
                  q.dim() == 3 && q.size(2) == 512 && q.size(0) > 0 && q.size(1) > 0,
              "q must be contiguous GPU BF16 [tokens, heads, 512]");
  const c10::cuda::CUDAGuard guard(q.device());
  const auto* props = at::cuda::getCurrentDeviceProperties();
  TORCH_CHECK(std::string(props->gcnArchName).rfind("gfx938", 0) == 0,
              "dsv41_qk_swa requires gfx938");
  const int64_t tokens = q.size(0), heads = q.size(1);
  const auto check = [&](const at::Tensor& t, at::ScalarType type) {
    return t.device() == q.device() && t.scalar_type() == type;
  };
  TORCH_CHECK(check(kv, at::kBFloat16) && kv.sizes() == at::IntArrayRef({tokens, 512}) &&
                  kv.stride(1) == 1, "kv must be GPU BF16 [tokens, 512]");
  TORCH_CHECK(check(kv_weight, at::kBFloat16) && kv_weight.numel() == 512 &&
                  kv_weight.is_contiguous(), "kv_weight must be contiguous GPU BF16 [512]");
  TORCH_CHECK(check(frequencies, at::kFloat) && frequencies.dim() == 2 &&
                  frequencies.size(1) == 64 && frequencies.is_contiguous(),
              "frequencies must be contiguous GPU FP32 [positions, 64]");
  TORCH_CHECK(check(positions, at::kLong) && positions.sizes() == at::IntArrayRef({tokens}) &&
                  positions.is_contiguous(), "positions must be contiguous GPU int64 [tokens]");
  TORCH_CHECK(check(slots, at::kInt) && slots.sizes() == at::IntArrayRef({tokens}) &&
                  slots.is_contiguous(), "slots must be contiguous GPU int32 [tokens]");
  TORCH_CHECK(check(cache, at::kByte) && cache.dim() == 2 && cache.stride(1) == 1 &&
                  page_size > 0 && cache.size(1) >= page_size * 584 &&
                  cache.stride(0) % 2 == 0, "cache must use the paged V4 layout");
  TORCH_CHECK(check(q_out, at::kBFloat16) && q_out.sizes() == q.sizes() &&
                  q_out.stride(2) == 1 && q_out.stride(1) == 512 &&
                  q_out.stride(0) >= heads * 512, "q_out must have dense heads");
  constexpr int threads = 256;
  const int blocks = (tokens * heads + 7) / 8 + tokens;
  qk_swa<<<blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
      q.data_ptr<c10::BFloat16>(), kv.data_ptr<c10::BFloat16>(),
      kv_weight.data_ptr<c10::BFloat16>(), frequencies.data_ptr<float>(),
      positions.data_ptr<int64_t>(), slots.data_ptr<int32_t>(),
      cache.data_ptr<uint8_t>(), q_out.data_ptr<c10::BFloat16>(),
      heads, tokens, page_size, cache.stride(0), kv.stride(0), q_out.stride(0), epsilon, normalize_q);
#else
  TORCH_CHECK(false, "dsv41_qk_swa requires ROCm");
#endif
}

}  // namespace lightop::attention
