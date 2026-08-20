// Block-sparse attention for sm_120: no tcgen05 and no TMA, so tiles are staged through shared memory with
// cp.async and multiplied with mma.sync.

#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <torch/extension.h>

#include <cmath>

namespace {

constexpr int kBlockM = 128;   // query rows per CTA, equal to the routing block
constexpr int kBlockN = 64;    // keys per pipeline stage
constexpr int kHeadDim = 128;
constexpr int kWarps = 8;
constexpr int kThreads = kWarps * 32;
constexpr int kStages = 2;
constexpr int kRowStride = kHeadDim + 8;  // keeps every shared-memory row 16-byte aligned for ldmatrix
constexpr int kNTiles = kBlockN / 8;      // score tiles per warp
constexpr int kDTiles = kHeadDim / 8;     // output tiles per warp
constexpr int kKSteps = kHeadDim / 16;    // mma k-steps of one Q x K product
constexpr int kChunks = kHeadDim / 8;     // 16-byte chunks per row
constexpr int kStageElems = kBlockN * kRowStride;
// Q is staged over the key/value pipeline buffers before that pipeline starts, so it has to fit there.
static_assert(2 * kStages * kStageElems >= kBlockM * kRowStride);
constexpr float kMasked = -1.0e30f;

__device__ __forceinline__ uint32_t shared_address(const void *ptr) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}

__device__ __forceinline__ void copy_async(void *dst, const void *src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(shared_address(dst)), "l"(src));
}

__device__ __forceinline__ void copy_async_commit() { asm volatile("cp.async.commit_group;\n" ::); }

template <int Pending>
__device__ __forceinline__ void copy_async_wait() {
  asm volatile("cp.async.wait_group %0;\n" ::"n"(Pending));
}

__device__ __forceinline__ void load_matrix_x4(uint32_t (&regs)[4], const __nv_bfloat16 *addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(regs[0]), "=r"(regs[1]), "=r"(regs[2]), "=r"(regs[3])
               : "r"(shared_address(addr)));
}

__device__ __forceinline__ void load_matrix_x4_trans(uint32_t (&regs)[4], const __nv_bfloat16 *addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(regs[0]), "=r"(regs[1]), "=r"(regs[2]), "=r"(regs[3])
               : "r"(shared_address(addr)));
}

__device__ __forceinline__ void mma(float (&acc)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
      "{%0, %1, %2, %3};\n"
      : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint32_t pack(float low, float high) {
  __nv_bfloat162 packed = __floats2bfloat162_rn(low, high);
  return *reinterpret_cast<const uint32_t *>(&packed);
}

// An accumulator lane owns two rows; the four lanes of its quad own the rest.
__device__ __forceinline__ float quad_max(float value) {
  value = fmaxf(value, __shfl_xor_sync(0xffffffff, value, 1));
  return fmaxf(value, __shfl_xor_sync(0xffffffff, value, 2));
}

__device__ __forceinline__ float quad_sum(float value) {
  value += __shfl_xor_sync(0xffffffff, value, 1);
  return value + __shfl_xor_sync(0xffffffff, value, 2);
}

__device__ __forceinline__ void stage_rows(__nv_bfloat16 *dst, const __nv_bfloat16 *src, int64_t row_stride,
                                           int first_row, int last_row, int rows, int tid) {
  for (int i = tid; i < rows * kChunks; i += kThreads) {
    const int row = i / kChunks;
    const int chunk = i % kChunks;
    const int clamped = min(first_row + row, last_row);
    copy_async(dst + row * kRowStride + chunk * 8, src + clamped * row_stride + chunk * 8);
  }
}

struct Accumulators {
  uint32_t query[kKSteps][4];
  float out[kDTiles][4];
  float running_max[2];
  float denominator[2];
};

// One kBlockN-wide slice of keys and values, already in shared memory. `bias` is added to the scores in log2
// units: zero for a live key, -1e30 for a padded or already-attended one, log2(block tokens) for a summary row.
__device__ void attend(Accumulators &acc, const __nv_bfloat16 *keys, const __nv_bfloat16 *values,
                       const float (&bias)[kNTiles][2], float qk_scale, int lane) {
  float scores[kNTiles][4];
#pragma unroll
  for (int n = 0; n < kNTiles; ++n) {
#pragma unroll
    for (int i = 0; i < 4; ++i) scores[n][i] = 0.0f;
  }
  // One x4 load covers a 16x16 corner of the key tile: the B operand of two neighbouring score tiles.
#pragma unroll
  for (int pair = 0; pair < kNTiles / 2; ++pair) {
#pragma unroll
    for (int step = 0; step < kKSteps; ++step) {
      uint32_t frag[4];
      load_matrix_x4(frag, keys + (pair * 16 + (lane & 15)) * kRowStride + step * 16 + (lane >> 4) * 8);
      mma(scores[2 * pair], acc.query[step], frag[0], frag[2]);
      mma(scores[2 * pair + 1], acc.query[step], frag[1], frag[3]);
    }
  }

  float tile_max[2] = {kMasked, kMasked};
#pragma unroll
  for (int n = 0; n < kNTiles; ++n) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      scores[n][i] = fmaf(scores[n][i], qk_scale, bias[n][i & 1]);
      tile_max[i >> 1] = fmaxf(tile_max[i >> 1], scores[n][i]);
    }
  }
  tile_max[0] = fmaxf(acc.running_max[0], quad_max(tile_max[0]));
  tile_max[1] = fmaxf(acc.running_max[1], quad_max(tile_max[1]));

  const float rescale[2] = {exp2f(acc.running_max[0] - tile_max[0]), exp2f(acc.running_max[1] - tile_max[1])};
  float tile_sum[2] = {0.0f, 0.0f};
#pragma unroll
  for (int n = 0; n < kNTiles; ++n) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      scores[n][i] = exp2f(scores[n][i] - tile_max[i >> 1]);
      tile_sum[i >> 1] += scores[n][i];
    }
  }
  acc.running_max[0] = tile_max[0];
  acc.running_max[1] = tile_max[1];
  acc.denominator[0] = acc.denominator[0] * rescale[0] + quad_sum(tile_sum[0]);
  acc.denominator[1] = acc.denominator[1] * rescale[1] + quad_sum(tile_sum[1]);
#pragma unroll
  for (int d = 0; d < kDTiles; ++d) {
#pragma unroll
    for (int i = 0; i < 4; ++i) acc.out[d][i] *= rescale[i >> 1];
  }

  // The score accumulators already sit in the A-operand layout: k-step `s` of P x V is score tiles 2s and 2s+1.
  uint32_t probs[kNTiles / 2][4];
#pragma unroll
  for (int s = 0; s < kNTiles / 2; ++s) {
    probs[s][0] = pack(scores[2 * s][0], scores[2 * s][1]);
    probs[s][1] = pack(scores[2 * s][2], scores[2 * s][3]);
    probs[s][2] = pack(scores[2 * s + 1][0], scores[2 * s + 1][1]);
    probs[s][3] = pack(scores[2 * s + 1][2], scores[2 * s + 1][3]);
  }

#pragma unroll
  for (int s = 0; s < kNTiles / 2; ++s) {
#pragma unroll
    for (int pair = 0; pair < kDTiles / 2; ++pair) {
      uint32_t frag[4];
      load_matrix_x4_trans(frag, values + (s * 16 + (lane & 15)) * kRowStride + pair * 16 + (lane >> 4) * 8);
      mma(acc.out[2 * pair], probs[s], frag[0], frag[1]);
      mma(acc.out[2 * pair + 1], probs[s], frag[2], frag[3]);
    }
  }
}

__global__ __launch_bounds__(kThreads, 1) void sparse_attention_kernel(
    const __nv_bfloat16 *__restrict__ query, const __nv_bfloat16 *__restrict__ key,
    const __nv_bfloat16 *__restrict__ value, const __nv_bfloat16 *__restrict__ key_means,
    const __nv_bfloat16 *__restrict__ value_means, const int *__restrict__ indices,
    __nv_bfloat16 *__restrict__ out, int seq_len, int n_blocks, int top_k, int num_heads, float qk_scale,
    bool taylor) {
  extern __shared__ __nv_bfloat16 smem[];
  __nv_bfloat16 *const keys = smem;
  __nv_bfloat16 *const values = keys + kStages * kStageElems;
  int *const selected = reinterpret_cast<int *>(values + kStages * kStageElems);
  uint32_t *const attended = reinterpret_cast<uint32_t *>(selected + top_k);

  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int query_block = blockIdx.x;
  const int head = blockIdx.y % num_heads;
  const int64_t token_stride = static_cast<int64_t>(num_heads) * kHeadDim;
  const int64_t qkv_base = static_cast<int64_t>(blockIdx.y / num_heads) * seq_len * token_stride + head * kHeadDim;
  const int64_t means_base = static_cast<int64_t>(blockIdx.y) * n_blocks * kHeadDim;
  const int mask_words = (n_blocks + 31) / 32;

  const int *my_indices = indices + (static_cast<int64_t>(blockIdx.y) * gridDim.x + query_block) * top_k;
  for (int i = tid; i < top_k; i += kThreads) selected[i] = my_indices[i];
  if (taylor) {
    for (int i = tid; i < mask_words; i += kThreads) attended[i] = 0u;
  }
  __syncthreads();
  if (taylor) {
    for (int i = tid; i < top_k; i += kThreads) atomicOr(&attended[selected[i] >> 5], 1u << (selected[i] & 31));
  }

  // Q is read once, so it is staged over the buffers the key/value pipeline takes over afterwards.
  stage_rows(keys, query + qkv_base, token_stride, query_block * kBlockM, seq_len - 1, kBlockM, tid);
  copy_async_commit();
  copy_async_wait<0>();
  __syncthreads();

  Accumulators acc;
#pragma unroll
  for (int step = 0; step < kKSteps; ++step) {
    load_matrix_x4(acc.query[step], keys + (warp * 16 + (lane & 15)) * kRowStride + step * 16 + (lane >> 4) * 8);
  }
#pragma unroll
  for (int d = 0; d < kDTiles; ++d) {
#pragma unroll
    for (int i = 0; i < 4; ++i) acc.out[d][i] = 0.0f;
  }
  acc.running_max[0] = acc.running_max[1] = kMasked;
  acc.denominator[0] = acc.denominator[1] = 0.0f;
  __syncthreads();

  const int fine_tiles = top_k * (kBlockM / kBlockN);
  const int coarse_tiles = taylor ? (n_blocks + kBlockN - 1) / kBlockN : 0;
  const int column = (lane & 3) * 2;

  auto stage = [&](int tile, int slot) {
    if (tile < fine_tiles) {
      const int first = selected[tile / 2] * kBlockM + (tile % 2) * kBlockN;
      stage_rows(keys + slot * kStageElems, key + qkv_base, token_stride, first, seq_len - 1, kBlockN, tid);
      stage_rows(values + slot * kStageElems, value + qkv_base, token_stride, first, seq_len - 1, kBlockN, tid);
    } else {
      const int first = (tile - fine_tiles) * kBlockN;
      stage_rows(keys + slot * kStageElems, key_means + means_base, kHeadDim, first, n_blocks - 1, kBlockN, tid);
      stage_rows(values + slot * kStageElems, value_means + means_base, kHeadDim, first, n_blocks - 1, kBlockN, tid);
    }
    copy_async_commit();
  };

  const int total_tiles = fine_tiles + coarse_tiles;
  stage(0, 0);
  for (int tile = 0; tile < total_tiles; ++tile) {
    if (tile + 1 < total_tiles) {
      stage(tile + 1, (tile + 1) % kStages);
      copy_async_wait<1>();
    } else {
      copy_async_wait<0>();
    }
    __syncthreads();

    float bias[kNTiles][2];
    if (tile < fine_tiles) {
      const int first = selected[tile / 2] * kBlockM + (tile % 2) * kBlockN;
#pragma unroll
      for (int n = 0; n < kNTiles; ++n) {
#pragma unroll
        for (int j = 0; j < 2; ++j) bias[n][j] = first + n * 8 + column + j < seq_len ? 0.0f : kMasked;
      }
    } else {
      const int first = (tile - fine_tiles) * kBlockN;
#pragma unroll
      for (int n = 0; n < kNTiles; ++n) {
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          const int block = first + n * 8 + column + j;
          const bool live = block < n_blocks && !(attended[block >> 5] >> (block & 31) & 1u);
          const int tokens = block == n_blocks - 1 ? seq_len - block * kBlockM : kBlockM;
          bias[n][j] = live ? __log2f(static_cast<float>(tokens)) : kMasked;
        }
      }
    }
    attend(acc, keys + (tile % kStages) * kStageElems, values + (tile % kStages) * kStageElems, bias, qk_scale, lane);
    __syncthreads();
  }

  const float inverse[2] = {1.0f / acc.denominator[0], 1.0f / acc.denominator[1]};
  const int row = query_block * kBlockM + warp * 16 + (lane >> 2);
#pragma unroll
  for (int d = 0; d < kDTiles; ++d) {
#pragma unroll
    for (int half = 0; half < 2; ++half) {
      if (row + half * 8 >= seq_len) continue;
      const uint32_t packed = pack(acc.out[d][half * 2] * inverse[half], acc.out[d][half * 2 + 1] * inverse[half]);
      __nv_bfloat16 *dst = out + qkv_base + static_cast<int64_t>(row + half * 8) * token_stride + d * 8 + column;
      *reinterpret_cast<uint32_t *>(dst) = packed;
    }
  }
}

}  // namespace

torch::Tensor sparse_attention(const torch::Tensor &query, const torch::Tensor &key, const torch::Tensor &value,
                               const torch::Tensor &key_means, const torch::Tensor &value_means,
                               const torch::Tensor &indices, int64_t top_k, bool taylor) {
  const int batch = query.size(0);
  const int seq_len = query.size(1);
  const int heads = query.size(2);
  const int n_blocks = key_means.size(2);
  const int query_blocks = indices.size(2);

  torch::Tensor out = torch::empty_like(query);
  const size_t smem = 2 * kStages * kStageElems * sizeof(__nv_bfloat16) + top_k * sizeof(int) +
                      (taylor ? (n_blocks + 31) / 32 * sizeof(uint32_t) : 0);
  TORCH_CHECK(smem <= 101376, "block-sparse attention needs ", smem, " bytes of shared memory");
  cudaFuncSetAttribute(sparse_attention_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);

  sparse_attention_kernel<<<dim3(query_blocks, batch * heads), kThreads, smem,
                            at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const __nv_bfloat16 *>(query.data_ptr()),
      reinterpret_cast<const __nv_bfloat16 *>(key.data_ptr()),
      reinterpret_cast<const __nv_bfloat16 *>(value.data_ptr()),
      reinterpret_cast<const __nv_bfloat16 *>(key_means.data_ptr()),
      reinterpret_cast<const __nv_bfloat16 *>(value_means.data_ptr()), indices.data_ptr<int>(),
      reinterpret_cast<__nv_bfloat16 *>(out.data_ptr()), seq_len, n_blocks, static_cast<int>(top_k), heads,
      static_cast<float>(1.4426950408889634 / std::sqrt(static_cast<double>(kHeadDim))), taylor);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("sparse_attention", &sparse_attention); }
