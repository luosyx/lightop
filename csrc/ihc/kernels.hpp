// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <hip/hip_runtime.h>
#include <cstdint>
#include <type_traits>

namespace ihc {
constexpr int D = 7168;
constexpr int K = 4 * D;
constexpr int Wave = 64;

template <int N>
using Vec = short __attribute__((ext_vector_type(N)));
using B4 = Vec<4>;
using F4 = float __attribute__((ext_vector_type(4)));

using U4 = unsigned int __attribute__((ext_vector_type(4)));

__device__ __forceinline__ U4 resource(const void* p) {
  auto addr = reinterpret_cast<uintptr_t>(p);
  return {unsigned(addr), unsigned(addr >> 32), 0x80000000u, 0x00020000u};
}

template <typename V = Vec<8>, typename T>
__device__ __forceinline__ V read_vec(const T* p, int index) {
  if constexpr (sizeof(V) == 16) {
    auto words =
        __builtin_amdgcn_buffer_load_dwordx4(resource(p), 0, int(sizeof(T)) * index, false, false);
    return __builtin_bit_cast(V, words);
  } else {
    return *reinterpret_cast<const V*>(p + index);
  }
}
template <typename V, typename T>
__device__ __forceinline__ void write_vec(T* p, int index, V val) {
  if constexpr (sizeof(V) == 16) {
    __builtin_amdgcn_buffer_store_dwordx4(__builtin_bit_cast(U4, val), resource(p), 0,
                                          int(sizeof(T)) * index, false, false);
  } else {
    *reinterpret_cast<V*>(p + index) = val;
  }
}

__device__ __forceinline__ float decode(short v) {
  return __uint_as_float(unsigned(static_cast<unsigned short>(v)) << 16);
}

__device__ __forceinline__ short round_bf16(float v) {
#if defined(__gfx938__) || defined(__gfx946__)
  return __builtin_hcu_cvt_bf16_f32(v, false, false);
#else
  __builtin_trap();
#endif
}

// The clamp table is generated once and checked for identity through 0x4574.
template <int N, bool Masked>
__device__ __forceinline__ void clamp_vec(Vec<N>& v, const unsigned short* table) {
  // A magnitude above 17780 sets the sign bit after the bias. Neither
  // 16-bit half can overflow, so the two comparisons share one addition.
  unsigned outside = 0;
#pragma unroll
  for (int i = 0; i < N; i += 2) {
    const auto word = __builtin_bit_cast(unsigned, (Vec<2>{v[i], v[i + 1]}));
    outside |= (word & 0x7fff7fffu) + (32767u - 17780u) * 0x10001u;
  }
  if (outside & 0x80008000u) {
#pragma unroll
    for (int i = 0; i < N; ++i) {
      const auto bits = static_cast<unsigned short>(v[i]);
      if (!Masked || (bits & 0x7fff) > 17780) v[i] = static_cast<short>(table[bits]);
    }
  }
}

__device__ __forceinline__ Vec<2> rounded_pair(float a, float b) {
#if defined(__gfx946__)
  return __builtin_hcu_cvt_pk_bf16_f32(a, b, false);
#else
  return {round_bf16(a), round_bf16(b)};
#endif
}

template <int N, bool Clamp, bool Masked = true>
__device__ __forceinline__ Vec<N> update(Vec<N> x, Vec<N> residual, float gate,
                                         const unsigned short* table) {
  // Rounding at both FP32 steps is part of the public residual contract.
#pragma clang fp contract(off)
  Vec<N> result;
#pragma unroll
  for (int i = 0; i < N; i += 2) {
    const float a = decode(residual[i]) + gate * decode(x[i]);
    const float b = decode(residual[i + 1]) + gate * decode(x[i + 1]);
    const auto v = rounded_pair(a, b);
    result[i] = v[0];
    result[i + 1] = v[1];
  }
  if constexpr (Clamp) clamp_vec<N, Masked>(result, table);
  return result;
}

template <int Width, bool Clamp, bool Masked>
__global__ __launch_bounds__(Wave) void post_kernel(const short* __restrict__ x,
                                                    const short* __restrict__ residual,
                                                    const float* __restrict__ post,
                                                    const unsigned short* table,
                                                    short* __restrict__ out) {
  constexpr int N = Width == 256 ? 4 : 8;
  const int t = blockIdx.y;
  const int start = blockIdx.x * Width + threadIdx.x * N;
  const F4 coeff = read_vec<F4>(post, t * 4);
#pragma unroll
  for (int step = 0; step < Width; step += Wave * N) {
    const int col = start + step;
    const auto dx = read_vec<Vec<N>>(x, t * D + col);
    Vec<N> rs[4];
#pragma unroll
    for (int s = 0; s < 4; s++) rs[s] = read_vec<Vec<N>>(residual, (t * 4 + s) * D + col);
    __builtin_amdgcn_sched_barrier(0);
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      const int idx = (t * 4 + s) * D + col;
      write_vec(out, idx, update<N, Clamp, Masked>(dx, rs[s], coeff[s], table));
    }
  }
}

struct Inputs {
  const short* x;
  const short* residual;
  const float* post;
  const short* weight;
  const unsigned short* table;
  short* updated;
  float* partial;
  int rows;
};

// A wave projects 16 tokens onto the eight high and eight low gate columns.
// Each quarter-wave owns four of the 16 K values for the same 16 tokens.
template <int Split, bool Clamp, bool Full>
__global__ __launch_bounds__(Wave) void post_gate_kernel(Inputs a) {
#if defined(__gfx938__) || defined(__gfx946__)
  constexpr int Parts = K / Split;
  static_assert(D % Split == 0);
  const int lane = threadIdx.x, row = lane % 16, quarter = lane / 16;
  const int t = blockIdx.x * 16 + row;
  const int part = blockIdx.y;
  const int stream = part / (D / Split);
  const int col = (part % (D / Split)) * Split;
  // Each group of eight lanes loads 64 consecutive features per token.
  // The low/high groups of eight tokens reuse the same feature indices.
  const int urow = (blockIdx.x * 16) + lane / 8;
  const int dx_base = urow * D + col;
  const int base = urow * K + part * Split;
  const bool valid = Full || t < a.rows;
  float mix[2];
#pragma unroll
  for (int i = 0; i < 2; i++)
    mix[i] = (Full || urow + i * 8 < a.rows) ? a.post[(urow + i * 8) * 4 + stream] : 0.f;
  F4 dot = {}, squares = {};
  constexpr int Tiles = Split >= 256 ? 8 : Split / 32;
  __shared__ Vec<8> coeff[Tiles][64], lhs[Tiles / 2][128];
  for (int chunk = 0; chunk < Split; chunk += Tiles * 32) {
    Vec<8> xs[Tiles], rs[Tiles], ws[Tiles];
#pragma unroll
    for (int i = 0; i < Tiles; i++) {
      const int k = chunk + (i / 2) * 64 + (lane % 8) * 8;
      if (Full || urow + (i % 2) * 8 < a.rows) {
        xs[i] = read_vec(a.x, dx_base + k + (i % 2) * 8 * D);
        rs[i] = read_vec(a.residual, base + k + (i % 2) * 8 * K);
      }
      ws[i] = read_vec(a.weight, (part * Split + chunk) * 16 + (i * 64 + lane) * 8);
    }
    __builtin_amdgcn_sched_barrier(0);
    // Swizzle both operands in LDS from the contiguous load layout to
    // MMAC fragments. Pad incomplete token tiles with zero before sharing.
#pragma unroll
    for (int i = 0; i < Tiles; ++i) coeff[i][lane ^ (quarter * 2)] = ws[i];
#pragma unroll
    for (int i = 0; i < Tiles; ++i) {
      Vec<8> v = {};
      const int k = chunk + (i / 2) * 64 + (lane % 8) * 8;
      if (Full || urow + (i % 2) * 8 < a.rows) {
        v = update<8, Clamp, false>(xs[i], rs[i], mix[i % 2], a.table);
        write_vec(a.updated, base + k + (i % 2) * 8 * K, v);
      }
      lhs[i / 2][(i % 2) * 64 + (lane ^ (lane / 8))] = v;
    }
    __syncthreads();
#pragma unroll
    for (int i = 0; i < Tiles; i++) {
      const Vec<8> v = lhs[i / 2][row * 8 + ((quarter + (i % 2) * 4) ^ (row % 8))];
#pragma unroll
      for (int z = 0; z < 2; ++z) {
        B4 w, u;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const int wi = ((quarter * 8 + z * 4 + j) * 2 + row / 8) ^ (quarter * 2);
          w[j] = reinterpret_cast<short*>(&coeff[i][0])[wi * 8 + row % 8];
          u[j] = v[z * 4 + j];
          const float f = decode(u[j]);
          squares[j] = __builtin_fmaf(f, f, squares[j]);
        }
        dot = __builtin_hcu_mmac_f32_16x16x16_bf16_lit_lts(u, w, dot, false, false);
      }
    }
    // Finish all fragment reads before reusing the tile for the next chunk.
    __syncthreads();
  }
  float ss = (squares[0] + squares[2]) + (squares[1] + squares[3]);
  ss += __uint_as_float(__builtin_amdgcn_ds_swizzle(__float_as_uint(ss), (16 << 10) | 31));
  ss += __shfl_xor(ss, 32, Wave);
  if (valid) {
    const int idx = t * Parts * 9 + part;
    // The two BF16 limbs represent hi + lo without an extra scale.
    a.partial[idx + quarter * Parts] = dot[0] + dot[2];
    a.partial[idx + (quarter + 4) * Parts] = dot[1] + dot[3];
    if (quarter == 0) a.partial[idx + 8 * Parts] = ss;
  }
#endif
}

struct Finish {
  const short* updated;
  const float* partial;
  const float* scale;
  const float* base;
  short* layer;
  float* gates;
  float rms_eps, hc_eps, magnitude;
};

// Eight groups of eight adjacent lanes reduce the gate columns in parallel.
template <int Parts, int Block>
__global__ __launch_bounds__(Wave) void pre_kernel(Finish a) {
  const int t = blockIdx.y, lane = threadIdx.x, gate = lane / 8;
  const int offset = blockIdx.x * Block + lane * 8;
  const float scale = a.scale[gate / 4], bias = a.base[gate];
  constexpr int N = (Parts + 31) / 32;
  F4 values[N], sq[N];
#pragma unroll
  for (int j = 0; j < N; j++) {
    const int col = j * 32 + (lane & 7) * 4;
    const int off = min(col, Parts - 4);
    auto d = read_vec<F4>(a.partial, t * Parts * 9 + gate * Parts + off);
    auto s = read_vec<F4>(a.partial, t * Parts * 9 + 8 * Parts + off);
    values[j] = col < Parts ? d : F4{};
    sq[j] = col < Parts ? s : F4{};
  }
  // Prefetch the four streams while the partial projections are in flight.
  Vec<8> saved[Block / 512][4];
#pragma unroll
  for (int j = 0; j < Block / 512; ++j)
    if (offset + j * 512 < D)
#pragma unroll
      for (int s = 0; s < 4; ++s)
        saved[j][s] = read_vec(a.updated, t * K + s * D + offset + j * 512);
  __builtin_amdgcn_sched_barrier(0);
  F4 v = {}, q = {};
#pragma unroll
  for (int i = 0; i < N; i++) {
    v += values[i];
    q += sq[i];
  }
  float dot = (v[0] + v[2]) + (v[1] + v[3]);
  float ss = (q[0] + q[2]) + (q[1] + q[3]);
  // XOR within an eight-lane group never crosses a half wave.
  auto reduce = [&](auto delta) {
    constexpr int mask = (decltype(delta)::value << 10) | 31;
    dot += __uint_as_float(__builtin_amdgcn_ds_swizzle(__float_as_uint(dot), mask));
    ss += __uint_as_float(__builtin_amdgcn_ds_swizzle(__float_as_uint(ss), mask));
  };
  reduce(std::integral_constant<int, 4>{});
  reduce(std::integral_constant<int, 2>{});
  reduce(std::integral_constant<int, 1>{});
  const float inv = __builtin_amdgcn_rsqf(ss * (1.f / float(K)) + a.rms_eps);
  const float value = dot * inv * scale + bias;
  // exp2(-x * log2(e)) implements the sigmoid denominator.
  const float sig = __builtin_amdgcn_rcpf(1.f + __builtin_amdgcn_exp2f(-value * 1.44269504f));
  if (blockIdx.x == 0 && lane >= 32 && lane % 8 == 0) a.gates[t * 4 + gate - 4] = sig * a.magnitude;
  float gates[4];
#pragma unroll
  for (int s = 0; s < 4; ++s)
    gates[s] = __uint_as_float(__builtin_amdgcn_readlane(__float_as_uint(sig), s * 8)) + a.hc_eps;
#pragma unroll
  for (int step = 0; step < Block; step += Wave * 8) {
    const int col = offset + step;
    if (col < D) {
      float acc[8] = {};
#pragma unroll
      for (int s = 0; s < 4; ++s) {
        const auto x = saved[step / 512][s];
#pragma unroll
        for (int j = 0; j < 8; ++j) acc[j] = __builtin_fmaf(gates[s], decode(x[j]), acc[j]);
      }
      Vec<8> y;
#pragma unroll
      for (int j = 0; j < 8; j += 2) {
        const auto p = rounded_pair(acc[j], acc[j + 1]);
        y[j] = p[0];
        y[j + 1] = p[1];
      }
      write_vec(a.layer, t * D + col, y);
    }
  }
}

}  // namespace ihc
