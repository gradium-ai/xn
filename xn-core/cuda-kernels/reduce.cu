#include "cuda_utils.cuh"
#include <cmath>
#include <stdint.h>

#define WARP_SIZE 32
const int BLOCK_SIZE = 1024;

// TODO: Maybe add some fast_sum_f16_f32 variant that not only accumulate in f32
// but also expect a f32 output so that this can be used for normalization e.g.
// in softmax.

// Fast reduce sum kernel, this assumes that the dimensions to loop over are at
// the end, each block is responsible for populating one value in the output
// array. There are at most 1024 threads per block.
template <typename T>
__device__ void
fast_sum(const size_t src_numel, const size_t el_to_sum_per_block,
         const size_t num_dims, const size_t *info, const T *src, T *dst) {
  const size_t *dims = info;
  const size_t *strides = info + num_dims;

  __shared__ T shr[BLOCK_SIZE];
  size_t tid = threadIdx.x;
  size_t dst_id = blockIdx.x;

  shr[tid] = 0;
  // Elements summed in this block range from dst_id * el_to_sum_per_block
  // to (dst_id + 1) * el_to_sum_per_block.
  size_t start_idx = dst_id * el_to_sum_per_block;
  size_t stop_idx = min(start_idx + el_to_sum_per_block, src_numel);
  size_t idx = start_idx + tid;

  while (idx < stop_idx) {
    // TODO: Fast version for the contiguous case.
    size_t strided_i = get_strided_index(idx, num_dims, dims, strides);
    shr[tid] += src[strided_i];
    idx += blockDim.x;
  }

  // Parallel reduction, see the slides:
  // https://www.olcf.ornl.gov/wp-content/uploads/2019/12/05_Atomics_Reductions_Warp_Shuffle.pdf
  // https://stackoverflow.com/questions/66078814/is-cuda-atomicadd-operation-faster-than-launch-another-kernel-when-we-do-reduce
  for (int s = blockDim.x / 2; s > 0; s >>= 1) {
    __syncthreads();
    if (tid < s)
      shr[tid] += shr[tid + s];
  }

  if (tid == 0)
    dst[dst_id] = shr[0];
}

static __device__ __forceinline__ float2 warp_reduce_sum(float2 a) {
#pragma unroll
  for (int mask = 16; mask > 0; mask >>= 1) {
    a.x += __shfl_xor_sync(0xffffffff, a.x, mask, 32);
    a.y += __shfl_xor_sync(0xffffffff, a.y, mask, 32);
  }
  return a;
}

static __device__ __forceinline__ float warp_reduce_sum(float x) {
#pragma unroll
  for (int mask = 16; mask > 0; mask >>= 1) {
    x += __shfl_xor_sync(0xffffffff, x, mask, 32);
  }
  return x;
}

// LayerNorm implementation adapted from ggml, accumulation is made using f32.
// https://github.com/ggerganov/llama.cpp/blob/d59bd97065cd7ded6c4ecab54b1d5e0b1b11e318/ggml-cuda.cu#L477
template <typename T>
__device__ void layernorm(const T *x, T *dst, const T *alpha, const T *beta,
                          const int ncols, const int block_size,
                          const float eps, const int remove_mean) {
  const int row = blockIdx.x * blockDim.y + threadIdx.y;
  const int tid = threadIdx.x;

  float2 mean_var = make_float2(0.f, 0.f);

  for (int col = tid; col < ncols; col += block_size) {
    const float xi = x[row * ncols + col];
    mean_var.x += xi;
    mean_var.y += xi * xi;
  }

  // sum up partial sums
  mean_var = warp_reduce_sum(mean_var);
  if (block_size > WARP_SIZE) {
    __shared__ float2 s_sum[32];
    int warp_id = threadIdx.x / WARP_SIZE;
    int lane_id = threadIdx.x % WARP_SIZE;
    if (lane_id == 0) {
      s_sum[warp_id] = mean_var;
    }
    __syncthreads();
    mean_var = lane_id < block_size / WARP_SIZE ? s_sum[lane_id]
                                                : make_float2(0.f, 0.f);
    mean_var = warp_reduce_sum(mean_var);
  }

  const float mean = mean_var.x / ncols;
  const float var = mean_var.y / ncols - mean * mean;
  const float inv_std = rsqrtf(var + eps);
  const float mean_offset = remove_mean ? mean : 0.0f;

  if (alpha == nullptr && beta == nullptr) {
    for (int col = tid; col < ncols; col += block_size) {
      float lhs =
          (static_cast<float>(x[row * ncols + col]) - mean_offset) * inv_std;
      dst[row * ncols + col] = static_cast<T>(lhs);
    }
  } else if (alpha == nullptr && beta != nullptr) {
    for (int col = tid; col < ncols; col += block_size) {
      float b = static_cast<float>(beta[col]);
      float lhs =
          (static_cast<float>(x[row * ncols + col]) - mean_offset) * inv_std;
      dst[row * ncols + col] = static_cast<T>(lhs + b);
    }
  } else if (alpha != nullptr && beta == nullptr) {
    for (int col = tid; col < ncols; col += block_size) {
      float a = static_cast<float>(alpha[col]);
      float lhs =
          (static_cast<float>(x[row * ncols + col]) - mean_offset) * inv_std;
      dst[row * ncols + col] = static_cast<T>(lhs * a);
    }
  } else {
    for (int col = tid; col < ncols; col += block_size) {
      float a = static_cast<float>(alpha[col]);
      float b = static_cast<float>(beta[col]);
      float lhs =
          (static_cast<float>(x[row * ncols + col]) - mean_offset) * inv_std;
      dst[row * ncols + col] = static_cast<T>(lhs * a + b);
    }
  }
}

// RmsNorm implementation adapted from ggml, accumulation is made using f32.
// https://github.com/ggerganov/llama.cpp/blob/d59bd97065cd7ded6c4ecab54b1d5e0b1b11e318/ggml-cuda.cu#L523
template <typename T>
__device__ void rmsnorm(const T *x, T *dst, const T *alpha, const int ncols,
                        const int block_size, const float eps) {
  const int row = blockIdx.x * blockDim.y + threadIdx.y;
  const int tid = threadIdx.x;

  float tmp = 0.0f; // partial sum for thread in warp

  for (int col = tid; col < ncols; col += block_size) {
    const float xi = static_cast<float>(x[row * ncols + col]);
    tmp += xi * xi;
  }

  // sum up partial sums
  tmp = warp_reduce_sum(tmp);
  if (block_size > WARP_SIZE) {
    __shared__ float s_sum[32];
    int warp_id = threadIdx.x / WARP_SIZE;
    int lane_id = threadIdx.x % WARP_SIZE;
    if (lane_id == 0) {
      s_sum[warp_id] = tmp;
    }
    __syncthreads();
    tmp = lane_id < block_size / WARP_SIZE ? s_sum[lane_id] : 0.f;
    tmp = warp_reduce_sum(tmp);
  }

  const float mean = tmp / ncols;
  const float scale = rsqrtf(mean + eps);

  if (alpha == nullptr) {
    for (int col = tid; col < ncols; col += block_size) {
      dst[row * ncols + col] =
          static_cast<T>(scale * static_cast<float>(x[row * ncols + col]));
    }
  } else {
    for (int col = tid; col < ncols; col += block_size) {
      float a = static_cast<float>(alpha[col]);
      dst[row * ncols + col] =
          static_cast<T>(scale * static_cast<float>(x[row * ncols + col]) * a);
    }
  }
}

// Softmax implementation adapted from ggml.
// https://github.com/ggerganov/llama.cpp/blob/d59bd97065cd7ded6c4ecab54b1d5e0b1b11e318/ggml-cuda.cu#L4159
template <typename T, typename ACC>
__device__ void softmax(const T *x, T *dst, const int ncols) {
  const int row = blockDim.x * blockIdx.x + threadIdx.x;
  const int block_size = blockDim.y;
  const int tid = threadIdx.y;

  T max_val = -INFINITY;

  for (int col = tid; col < ncols; col += block_size) {
    const int i = row * ncols + col;
    max_val = maxg(max_val, x[i]);
  }

  // find the max value in the block
#pragma unroll
  for (int mask = 16; mask > 0; mask >>= 1) {
    max_val = maxg(max_val, __shfl_xor_sync(0xffffffff, max_val, mask, 32));
  }

  ACC tmp = 0.;

  for (int col = tid; col < ncols; col += block_size) {
    const int i = row * ncols + col;
    const T val = expg(x[i] - max_val);
    tmp += static_cast<ACC>(val);
    dst[i] = val;
  }

  // sum up partial sums
#pragma unroll
  for (int mask = 16; mask > 0; mask >>= 1) {
    tmp += __shfl_xor_sync(0xffffffff, tmp, mask, 32);
  }

  const ACC inv_tmp = 1. / tmp;

  for (int col = tid; col < ncols; col += block_size) {
    const int i = row * ncols + col;
    dst[i] *= inv_tmp;
  }
}

template <typename T>
__device__ void ropei(const T *src, const T *cos, const T *sin, T *dst,
                      const uint32_t bh, const uint32_t td,
                      const uint32_t stride_b) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (2 * idx >= bh * td)
    return;

  uint32_t rope_idx = idx % (td / 2);
  if (stride_b > 0) {
    uint32_t b_idx = (2 * idx) / stride_b;
    rope_idx += b_idx * (td / 2);
  }
  T c = cos[rope_idx];
  T s = sin[rope_idx];

  dst[2 * idx] = src[2 * idx] * c - src[2 * idx + 1] * s;
  dst[2 * idx + 1] = src[2 * idx] * s + src[2 * idx + 1] * c;
}

template <typename T>
__device__ void rope(const T *src, const T *cos, const T *sin, T *dst,
                     const uint32_t bh, const uint32_t td, const uint32_t d,
                     const uint32_t stride_b) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (2 * idx >= bh * td)
    return;

  uint32_t i_bh = idx / (td / 2);
  uint32_t i_td = idx - (td / 2) * i_bh;
  uint32_t i_t = i_td / (d / 2);
  uint32_t i_d = i_td - (d / 2) * i_t;
  uint32_t i1 = i_bh * td + i_t * d + i_d;
  uint32_t i2 = i1 + d / 2;
  uint32_t i_cs = i_t * (d / 2) + i_d;
  if (stride_b > 0) {
    uint32_t b_idx = (2 * idx) / stride_b;
    i_cs += b_idx * (td / 2);
  }
  T c = cos[i_cs];
  T s = sin[i_cs];

  dst[i1] = src[i1] * c - src[i2] * s;
  dst[i2] = src[i1] * s + src[i2] * c;
}

template <typename T>
__device__ void rope_thd(const T *src, const T *cos, const T *sin, T *dst,
                         const uint32_t b, const uint32_t t, const uint32_t h,
                         const uint32_t d, const uint32_t stride_b) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (2 * idx >= b * t * h * d)
    return;

  uint32_t i_bth = idx / (d / 2);
  uint32_t i_d = idx - (d / 2) * i_bth;
  uint32_t i_t = (i_bth / h) % t;
  uint32_t i1 = i_bth * d + i_d;
  uint32_t i2 = i1 + d / 2;
  uint32_t i_cs = i_t * (d / 2) + i_d;
  if (stride_b > 0) {
    uint32_t b_idx = (2 * idx) / stride_b;
    i_cs += b_idx * ((t * d) / 2);
  }
  T c = cos[i_cs];
  T s = sin[i_cs];

  dst[i1] = src[i1] * c - src[i2] * s;
  dst[i2] = src[i1] * s + src[i2] * c;
}

template <typename T>
__device__ void
fast_max(const size_t src_numel, const size_t el_to_sum_per_block,
         const size_t num_dims, const size_t *info, const T *src, T *dst) {
  const size_t *dims = info;
  const size_t *strides = info + num_dims;

  __shared__ T shr[BLOCK_SIZE];
  size_t tid = threadIdx.x;
  size_t dst_id = blockIdx.x;

  shr[tid] = -INFINITY;
  // Elements summed in this block range from dst_id * el_to_sum_per_block
  // to (dst_id + 1) * el_to_sum_per_block.
  size_t start_idx = dst_id * el_to_sum_per_block;
  size_t stop_idx = min(start_idx + el_to_sum_per_block, src_numel);
  size_t idx = start_idx + tid;

  while (idx < stop_idx) {
    // TODO: Fast version for the contiguous case.
    size_t strided_i = get_strided_index(idx, num_dims, dims, strides);
    shr[tid] = maxg(shr[tid], src[strided_i]);
    idx += blockDim.x;
  }

  // Parallel reduction, see the slides:
  // https://www.olcf.ornl.gov/wp-content/uploads/2019/12/05_Atomics_Reductions_Warp_Shuffle.pdf
  // https://stackoverflow.com/questions/66078814/is-cuda-atomicadd-operation-faster-than-launch-another-kernel-when-we-do-reduce
  for (int s = blockDim.x / 2; s > 0; s >>= 1) {
    __syncthreads();
    if (tid < s)
      shr[tid] = maxg(shr[tid], shr[tid + s]);
  }

  if (tid == 0)
    dst[dst_id] = shr[0];
}

template <typename T>
__device__ void
fast_min(const size_t src_numel, const size_t el_to_sum_per_block,
         const size_t num_dims, const size_t *info, const T *src, T *dst) {
  const size_t *dims = info;
  const size_t *strides = info + num_dims;

  __shared__ T shr[BLOCK_SIZE];
  size_t tid = threadIdx.x;
  size_t dst_id = blockIdx.x;

  shr[tid] = INFINITY;
  // Elements summed in this block range from dst_id * el_to_sum_per_block
  // to (dst_id + 1) * el_to_sum_per_block.
  size_t start_idx = dst_id * el_to_sum_per_block;
  size_t stop_idx = min(start_idx + el_to_sum_per_block, src_numel);
  size_t idx = start_idx + tid;

  while (idx < stop_idx) {
    // TODO: Fast version for the contiguous case.
    size_t strided_i = get_strided_index(idx, num_dims, dims, strides);
    shr[tid] = ming(shr[tid], src[strided_i]);
    idx += blockDim.x;
  }

  // Parallel reduction, see the slides:
  // https://www.olcf.ornl.gov/wp-content/uploads/2019/12/05_Atomics_Reductions_Warp_Shuffle.pdf
  // https://stackoverflow.com/questions/66078814/is-cuda-atomicadd-operation-faster-than-launch-another-kernel-when-we-do-reduce
  for (int s = blockDim.x / 2; s > 0; s >>= 1) {
    __syncthreads();
    if (tid < s)
      shr[tid] = ming(shr[tid], shr[tid + s]);
  }

  if (tid == 0)
    dst[dst_id] = shr[0];
}

template <typename T>
__device__ void fast_argmin(const size_t src_numel,
                            const size_t el_to_sum_per_block,
                            const size_t num_dims, const size_t *info,
                            const T *src, int64_t *dst) {
  const size_t *dims = info;
  const size_t *strides = info + num_dims;

  __shared__ T shr[BLOCK_SIZE];
  __shared__ int64_t shr_index[BLOCK_SIZE];
  size_t tid = threadIdx.x;
  size_t dst_id = blockIdx.x;

  // Not sure how that works on uint32_t and uint8_t but it seems to do ok.
  shr[tid] = INFINITY;
  shr_index[tid] = -1;
  bool not_set = true;
  // Elements summed in this block range from dst_id * el_to_sum_per_block
  // to (dst_id + 1) * el_to_sum_per_block.
  size_t start_idx = dst_id * el_to_sum_per_block;
  size_t stop_idx = min(start_idx + el_to_sum_per_block, src_numel);
  size_t idx = start_idx + tid;

  while (idx < stop_idx) {
    // TODO: Fast version for the contiguous case.
    size_t strided_i = get_strided_index(idx, num_dims, dims, strides);
    if (not_set || src[strided_i] < shr[tid]) {
      shr[tid] = src[strided_i];
      // Assume that the reduction takes place over the last dimension which is
      // contiguous.
      shr_index[tid] = idx % dims[num_dims - 1];
      not_set = false;
    }
    idx += blockDim.x;
  }

  // Parallel reduction, see the slides:
  // https://www.olcf.ornl.gov/wp-content/uploads/2019/12/05_Atomics_Reductions_Warp_Shuffle.pdf
  // https://stackoverflow.com/questions/66078814/is-cuda-atomicadd-operation-faster-than-launch-another-kernel-when-we-do-reduce
  for (int s = blockDim.x / 2; s > 0; s >>= 1) {
    __syncthreads();
    if (tid < s && shr[tid + s] < shr[tid]) {
      shr[tid] = shr[tid + s];
      shr_index[tid] = shr_index[tid + s];
    }
  }

  if (tid == 0)
    dst[dst_id] = shr_index[0];
}

template <typename T>
__device__ void fast_argmax(const size_t src_numel,
                            const size_t el_to_sum_per_block,
                            const size_t num_dims, const size_t *info,
                            const T *src, int64_t *dst) {
  const size_t *dims = info;
  const size_t *strides = info + num_dims;

  __shared__ T shr[BLOCK_SIZE];
  __shared__ int64_t shr_index[BLOCK_SIZE];
  size_t tid = threadIdx.x;
  size_t dst_id = blockIdx.x;

  shr[tid] = -INFINITY;
  shr_index[tid] = -1;
  bool not_set = true;
  // Elements summed in this block range from dst_id * el_to_sum_per_block
  // to (dst_id + 1) * el_to_sum_per_block.
  size_t start_idx = dst_id * el_to_sum_per_block;
  size_t stop_idx = min(start_idx + el_to_sum_per_block, src_numel);
  size_t idx = start_idx + tid;

  while (idx < stop_idx) {
    // TODO: Fast version for the contiguous case.
    size_t strided_i = get_strided_index(idx, num_dims, dims, strides);
    if (not_set || src[strided_i] > shr[tid]) {
      shr[tid] = src[strided_i];
      // Assume that the reduction takes place over the last dimension which is
      // contiguous.
      shr_index[tid] = idx % dims[num_dims - 1];
      not_set = false;
    }
    idx += blockDim.x;
  }

  // Parallel reduction, see the slides:
  // https://www.olcf.ornl.gov/wp-content/uploads/2019/12/05_Atomics_Reductions_Warp_Shuffle.pdf
  // https://stackoverflow.com/questions/66078814/is-cuda-atomicadd-operation-faster-than-launch-another-kernel-when-we-do-reduce
  for (int s = blockDim.x / 2; s > 0; s >>= 1) {
    __syncthreads();
    if (tid < s && shr[tid + s] > shr[tid]) {
      shr[tid] = shr[tid + s];
      shr_index[tid] = shr_index[tid + s];
    }
  }

  if (tid == 0)
    dst[dst_id] = shr_index[0];
}

#define FAST_OP(TYPENAME, MIN_NAME, MAX_NAME, ARGMIN_NAME, ARGMAX_NAME,        \
                SUM_NAME)                                                      \
  extern "C" __global__ void ARGMIN_NAME(                                      \
      const size_t src_numel, const size_t el_to_sum_per_block,                \
      const size_t num_dims, const size_t *info, const TYPENAME *src,          \
      int64_t *dst) {                                                          \
    fast_argmin(src_numel, el_to_sum_per_block, num_dims, info, src, dst);     \
  }                                                                            \
  extern "C" __global__ void ARGMAX_NAME(                                      \
      const size_t src_numel, const size_t el_to_sum_per_block,                \
      const size_t num_dims, const size_t *info, const TYPENAME *src,          \
      int64_t *dst) {                                                          \
    fast_argmax(src_numel, el_to_sum_per_block, num_dims, info, src, dst);     \
  }                                                                            \
  extern "C" __global__ void MIN_NAME(                                         \
      const size_t src_numel, const size_t el_to_sum_per_block,                \
      const size_t num_dims, const size_t *info, const TYPENAME *src,          \
      TYPENAME *dst) {                                                         \
    fast_min(src_numel, el_to_sum_per_block, num_dims, info, src, dst);        \
  }                                                                            \
  extern "C" __global__ void MAX_NAME(                                         \
      const size_t src_numel, const size_t el_to_sum_per_block,                \
      const size_t num_dims, const size_t *info, const TYPENAME *src,          \
      TYPENAME *dst) {                                                         \
    fast_max(src_numel, el_to_sum_per_block, num_dims, info, src, dst);        \
  }                                                                            \
  extern "C" __global__ void SUM_NAME(                                         \
      const size_t src_numel, const size_t el_to_sum_per_block,                \
      const size_t num_dims, const size_t *info, const TYPENAME *src,          \
      TYPENAME *dst) {                                                         \
    fast_sum(src_numel, el_to_sum_per_block, num_dims, info, src, dst);        \
  }

#define SUM_OP(TYPENAME, FN_NAME)                                              \
  extern "C" __global__ void FN_NAME(                                          \
      const size_t numel, const size_t num_dims, const size_t num_sum_dims,    \
      const size_t *info, const TYPENAME *inp, TYPENAME *out) {                \
    const size_t *dims = info;                                                 \
    const size_t *strides = info + num_dims;                                   \
    const size_t *sum_dims_l = info + 2 * num_dims;                            \
    const size_t *sum_dims_s = info + 2 * num_dims + num_sum_dims;             \
    if (is_contiguous(num_dims, dims, strides)) {                              \
      for (unsigned int i = blockIdx.x * blockDim.x + threadIdx.x; i < numel;  \
           i += blockDim.x * gridDim.x) {                                      \
        size_t dst_index = i;                                                  \
        for (unsigned int nd = 0; nd < num_sum_dims; ++nd) {                   \
          size_t stride = sum_dims_s[nd];                                      \
          size_t pre = dst_index / stride;                                     \
          size_t post = dst_index % stride;                                    \
          dst_index = (pre / sum_dims_l[nd]) * stride + post;                  \
        }                                                                      \
        atomicAdd(out + dst_index, inp[i]);                                    \
      }                                                                        \
    } else {                                                                   \
      for (unsigned int i = blockIdx.x * blockDim.x + threadIdx.x; i < numel;  \
           i += blockDim.x * gridDim.x) {                                      \
        unsigned strided_i = get_strided_index(i, num_dims, dims, strides);    \
        size_t dst_index = i;                                                  \
        for (unsigned int nd = 0; nd < num_sum_dims; ++nd) {                   \
          size_t stride = sum_dims_s[nd];                                      \
          size_t pre = dst_index / stride;                                     \
          size_t post = dst_index % stride;                                    \
          dst_index = (pre / sum_dims_l[nd]) * stride + post;                  \
        }                                                                      \
        atomicAdd(out + dst_index, inp[strided_i]);                            \
      }                                                                        \
    }                                                                          \
  }


static __device__ __forceinline__ float warp_reduce_max(float x) {
#pragma unroll
  for (int mask = 16; mask > 0; mask >>= 1) {
    x = fmaxf(x, __shfl_xor_sync(0xffffffff, x, mask, 32));
  }
  return x;
}

// Reduce over the whole block, every thread getting the result. `red` holds
// one float per warp.
static __device__ __forceinline__ float block_reduce_sum_all(float x,
                                                             float *red) {
  x = warp_reduce_sum(x);
  if (threadIdx.x % WARP_SIZE == 0)
    red[threadIdx.x / WARP_SIZE] = x;
  __syncthreads();
  float r = 0.f;
  for (int w = 0; w < blockDim.x / WARP_SIZE; ++w)
    r += red[w];
  __syncthreads();
  return r;
}

static __device__ __forceinline__ float block_reduce_max_all(float x,
                                                             float *red) {
  x = warp_reduce_max(x);
  if (threadIdx.x % WARP_SIZE == 0)
    red[threadIdx.x / WARP_SIZE] = x;
  __syncthreads();
  float r = -INFINITY;
  for (int w = 0; w < blockDim.x / WARP_SIZE; ++w)
    r = fmaxf(r, red[w]);
  __syncthreads();
  return r;
}

#define SDPA_THREADS 512
#define SDPA_CHUNK 1024
#define SDPA_MAX_D 256

// Attention for one query position, see `Backend::sdpa_decode`. One block per
// (head, batch entry). The keys are taken in chunks: each chunk's scores go to
// shared memory, and the chunks are combined with an online softmax, so any
// number of keys fits. Keys whose mask term is -inf are not read at all.
template <typename T>
__device__ void sdpa_decode(const T *q, const T *k, const T *v, const T *mask,
                            T *dst, const int h, const int d, const int kv,
                            const size_t kv_batch_stride,
                            const size_t mask_batch_stride,
                            const int has_mask, const float scale) {
  __shared__ float qs[SDPA_MAX_D];
  __shared__ float scores[SDPA_CHUNK];
  __shared__ float red[SDPA_THREADS / WARP_SIZE];
  __shared__ float accs[SDPA_THREADS];
  const int hh = blockIdx.x;
  const int bi = blockIdx.y;
  const int tid = threadIdx.x;
  const size_t hd = (size_t)h * d;
  const T *kb = k + bi * kv_batch_stride + (size_t)hh * d;
  const T *vb = v + bi * kv_batch_stride + (size_t)hh * d;
  const T *mrow = has_mask ? mask + bi * mask_batch_stride : nullptr;
  for (int i = tid; i < d; i += SDPA_THREADS)
    qs[i] = static_cast<float>(q[bi * hd + (size_t)hh * d + i]) * scale;
  __syncthreads();

  // The weighted sum of the values splits the keys into `groups` interleaved
  // sets, thread (g, i) summing dimension i over set g.
  const int groups = SDPA_THREADS / d;
  const int g = tid / d;
  const int i = tid % d;
  const bool sums = g < groups;
  float m = -INFINITY, l = 0.f, acc = 0.f;
  for (int c0 = 0; c0 < kv; c0 += SDPA_CHUNK) {
    const int n = min(SDPA_CHUNK, kv - c0);
    float cmax = -INFINITY;
    for (int j = tid; j < n; j += SDPA_THREADS) {
      float s = has_mask ? static_cast<float>(mrow[c0 + j]) : 0.f;
      if (s != -INFINITY) {
        const T *kr = kb + (size_t)(c0 + j) * hd;
        float dot = 0.f;
        for (int e = 0; e < d; ++e)
          dot += qs[e] * static_cast<float>(kr[e]);
        s += dot;
      }
      scores[j] = s;
      cmax = fmaxf(cmax, s);
    }
    cmax = block_reduce_max_all(cmax, red);
    const float m_new = fmaxf(m, cmax);
    // A fully masked chunk changes nothing. The test is uniform over the block.
    if (m_new == -INFINITY)
      continue;
    const float corr = expf(m - m_new);
    float csum = 0.f;
    for (int j = tid; j < n; j += SDPA_THREADS) {
      const float p = expf(scores[j] - m_new);
      scores[j] = p;
      csum += p;
    }
    csum = block_reduce_sum_all(csum, red);
    l = l * corr + csum;
    if (sums) {
      float a = 0.f;
#pragma unroll 4
      for (int j = g; j < n; j += groups) {
        const float p = scores[j];
        if (p != 0.f)
          a += p * static_cast<float>(vb[(size_t)(c0 + j) * hd + i]);
      }
      acc = acc * corr + a;
    }
    m = m_new;
    __syncthreads();
  }
  accs[tid] = sums ? acc : 0.f;
  __syncthreads();
  if (tid < d) {
    float a = 0.f;
    for (int gg = 0; gg < groups; ++gg)
      a += accs[gg * d + tid];
    dst[bi * hd + (size_t)hh * d + tid] =
        static_cast<T>(l > 0.f ? a / l : 0.f);
  }
}

// 16 bytes of T, widened to floats.
template <typename T> struct Vec16;
template <> struct Vec16<float> {
  static constexpr int N = 4;
  static __device__ __forceinline__ void load(const float *p, float *out) {
    const float4 v = *reinterpret_cast<const float4 *>(p);
    out[0] = v.x;
    out[1] = v.y;
    out[2] = v.z;
    out[3] = v.w;
  }
};
#if __CUDA_ARCH__ >= 530
template <> struct Vec16<__half> {
  static constexpr int N = 8;
  static __device__ __forceinline__ void load(const __half *p, float *out) {
    const uint4 u = *reinterpret_cast<const uint4 *>(p);
    const __half2 *h = reinterpret_cast<const __half2 *>(&u);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const float2 f = __half22float2(h[k]);
      out[2 * k] = f.x;
      out[2 * k + 1] = f.y;
    }
  }
};
#endif
#if __CUDA_ARCH__ >= 800
template <> struct Vec16<__nv_bfloat16> {
  static constexpr int N = 8;
  static __device__ __forceinline__ void load(const __nv_bfloat16 *p,
                                              float *out) {
    const uint4 u = *reinterpret_cast<const uint4 *>(p);
    const __nv_bfloat162 *h = reinterpret_cast<const __nv_bfloat162 *>(&u);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const float2 f = __bfloat1622float2(h[k]);
      out[2 * k] = f.x;
      out[2 * k + 1] = f.y;
    }
  }
};
#endif

// The keys a query attends to, `lo..hi`.
struct Window {
  int lo, hi;
};

// MT queries of a head against the same `kv` rows of keys and values, `stride`
// apart, each row read once for all of them, 16 bytes at a time: a key row per
// thread for the scores, and for the weighted sum a 16-byte slice of a value
// row per thread, `d / N` threads to a row, so that whole rows fit in a warp.
// Runs on SDPA_THREADS threads, with `d` a power of two of at most 32 * N and
// rows aligned to 16 bytes. `qs` holds the scaled queries, `[MT, d]`, in shared
// memory and aligned to 16 bytes, and the outputs go to `out`, `out_stride`
// apart. Otherwise as sdpa_decode. SCRATCH holds MT * SDPA_CHUNK scores, then d
// sums of every warp for each query.
template <typename T, int MT, int SCRATCH>
__device__ void sdpa_rows(const float *qs, const T *kb, const T *vb,
                          const size_t stride, const T *mrow,
                          const Window *win, T *out, const size_t out_stride,
                          const int m, const int d, const int kv) {
  constexpr int N = Vec16<T>::N;
  constexpr int WARPS = SDPA_THREADS / WARP_SIZE;
  // Overlaps the loads of a lone query; several leave no registers for it.
  constexpr int UNROLL = MT == 1 ? 4 : 1;
  __shared__ float scratch[SCRATCH];
  __shared__ float red[MT][WARPS];
  const int tid = threadIdx.x;
  const int warp = tid / WARP_SIZE;
  const int lane = tid % WARP_SIZE;
  const int slots = d / N;
  const int groups = SDPA_THREADS / slots;
  const int g = tid / slots;
  const int sl = tid % slots;

  float acc[MT][N], top[MT], l[MT];
#pragma unroll
  for (int r = 0; r < MT; ++r) {
#pragma unroll
    for (int e = 0; e < N; ++e)
      acc[r][e] = 0.f;
    top[r] = -INFINITY;
    l[r] = 0.f;
  }
  for (int c0 = 0; c0 < kv; c0 += SDPA_CHUNK) {
    const int n = min(SDPA_CHUNK, kv - c0);
    float x[MT];
#pragma unroll
    for (int r = 0; r < MT; ++r)
      x[r] = -INFINITY;
    for (int j = tid; j < n; j += SDPA_THREADS) {
      const T *kr = kb + (size_t)(c0 + j) * stride;
      float dot[MT];
#pragma unroll
      for (int r = 0; r < MT; ++r)
        dot[r] = 0.f;
#pragma unroll UNROLL
      for (int e0 = 0; e0 < d; e0 += N) {
        float kf[N];
        Vec16<T>::load(kr + e0, kf);
#pragma unroll
        for (int r = 0; r < MT; ++r)
#pragma unroll
          for (int e = 0; e < N; e += 4) {
            float qf[4];
            Vec16<float>::load(qs + r * d + e0 + e, qf);
#pragma unroll
            for (int f = 0; f < 4; ++f)
              dot[r] += qf[f] * kf[e + f];
          }
      }
      const float add = mrow ? static_cast<float>(mrow[c0 + j]) : 0.f;
#pragma unroll
      for (int r = 0; r < MT; ++r) {
        const bool seen = c0 + j >= win[r].lo && c0 + j < win[r].hi;
        const float s = seen && add != -INFINITY ? dot[r] + add : -INFINITY;
        scratch[r * SDPA_CHUNK + j] = s;
        x[r] = fmaxf(x[r], s);
      }
    }
#pragma unroll
    for (int r = 0; r < MT; ++r) {
      x[r] = warp_reduce_max(x[r]);
      if (lane == 0)
        red[r][warp] = x[r];
    }
    __syncthreads();
    float corr[MT];
#pragma unroll
    for (int r = 0; r < MT; ++r) {
      float t = top[r];
#pragma unroll
      for (int w = 0; w < WARPS; ++w)
        t = fmaxf(t, red[r][w]);
      // A chunk without a key to see changes nothing.
      corr[r] = t == -INFINITY ? 0.f : expf(top[r] - t);
      top[r] = t;
      x[r] = 0.f;
    }
    __syncthreads();
    for (int j = tid; j < n; j += SDPA_THREADS)
#pragma unroll
      for (int r = 0; r < MT; ++r) {
        const float s = scratch[r * SDPA_CHUNK + j];
        const float p = s == -INFINITY ? 0.f : expf(s - top[r]);
        scratch[r * SDPA_CHUNK + j] = p;
        x[r] += p;
      }
#pragma unroll
    for (int r = 0; r < MT; ++r) {
      x[r] = warp_reduce_sum(x[r]);
      if (lane == 0)
        red[r][warp] = x[r];
    }
    __syncthreads();
#pragma unroll
    for (int r = 0; r < MT; ++r) {
      l[r] *= corr[r];
#pragma unroll
      for (int w = 0; w < WARPS; ++w)
        l[r] += red[r][w];
#pragma unroll
      for (int e = 0; e < N; ++e)
        acc[r][e] *= corr[r];
    }
#pragma unroll UNROLL
    for (int j = g; j < n; j += groups) {
      float vf[N];
      Vec16<T>::load(vb + (size_t)(c0 + j) * stride + sl * N, vf);
#pragma unroll
      for (int r = 0; r < MT; ++r) {
        const float p = scratch[r * SDPA_CHUNK + j];
        // What a masked row holds may not be a number.
#pragma unroll
        for (int e = 0; e < N; ++e)
          acc[r][e] += mrow && p == 0.f ? 0.f : p * vf[e];
      }
    }
    __syncthreads();
  }
  // Sum the rows of a warp, then the warps.
  for (int step = slots; step < WARP_SIZE; step *= 2)
#pragma unroll
    for (int r = 0; r < MT; ++r)
#pragma unroll
      for (int e = 0; e < N; ++e)
        acc[r][e] += __shfl_xor_sync(0xffffffff, acc[r][e], step);
  if (lane < slots)
#pragma unroll
    for (int r = 0; r < MT; ++r)
#pragma unroll
      for (int e = 0; e < N; ++e)
        scratch[(r * WARPS + warp) * d + lane * N + e] = acc[r][e];
  __syncthreads();
  for (int o = tid; o < m * d; o += SDPA_THREADS) {
    const int r = o / d;
    const int i = o % d;
    float a = 0.f;
#pragma unroll
    for (int w = 0; w < WARPS; ++w)
      a += scratch[(r * WARPS + w) * d + i];
    float norm = 0.f;
#pragma unroll
    for (int f = 0; f < MT; ++f)
      norm = f == r ? l[f] : norm;
    out[r * out_stride + i] = static_cast<T>(norm > 0.f ? a / norm : 0.f);
  }
}

// As sdpa_decode, one block per (head, batch entry).
template <typename T>
__device__ void sdpa_decode_vec(const float *qs, const T *k, const T *v,
                                const T *mask, T *dst, const int h,
                                const int d, const int kv,
                                const size_t kv_batch_stride,
                                const size_t mask_batch_stride,
                                const int has_mask) {
  const size_t hd = (size_t)h * d;
  const size_t head = (size_t)blockIdx.x * d;
  const size_t row0 = blockIdx.y * kv_batch_stride + head;
  const Window all = {0, kv};
  sdpa_rows<T, 1, 4096>(
      qs, k + row0, v + row0, hd,
      has_mask ? mask + blockIdx.y * mask_batch_stride : nullptr, &all,
      dst + blockIdx.y * hd + head, d, 1, d, kv);
}

#define SDPA_WINDOW_MAX_D 64

// Causal attention for `t` queries at the end of `kv` positions, each over the
// last `context` positions up to its own, see `Backend::sdpa_window`. A block
// takes MT neighbouring queries of a (batch entry, head), whose windows are
// almost the same rows: as many as a thread has registers for.
template <typename T>
__device__ void sdpa_window(const T *q, const T *k, const T *v, T *dst,
                            const int h, const int t, const int d,
                            const int kv, const int context,
                            const size_t batch_stride, const size_t head_stride,
                            const float scale) {
  constexpr int MT = 32 / Vec16<T>::N;
  __shared__ __align__(16) float qs[MT * SDPA_WINDOW_MAX_D];
  const int i0 = blockIdx.x * MT;
  const int hh = blockIdx.y;
  const size_t bi = blockIdx.z;
  const int m = min(MT, t - i0);
  const T *qr = q + ((bi * h + hh) * t + i0) * d;
  for (int i = threadIdx.x; i < MT * d; i += SDPA_THREADS)
    qs[i] = i < m * d ? static_cast<float>(qr[i]) * scale : 0.f;
  __syncthreads();
  const int end = kv - t + i0 + 1;
  const int start = max(0, end - context);
  Window win[MT];
#pragma unroll
  for (int r = 0; r < MT; ++r) {
    win[r].lo = max(0, end + r - context) - start;
    win[r].hi = r < m ? end + r - start : 0;
  }
  const size_t row0 = bi * batch_stride + hh * head_stride + (size_t)start * d;
  sdpa_rows<T, MT, MT * SDPA_CHUNK>(
      qs, k + row0, v + row0, d, nullptr, win,
      dst + ((bi * t + i0) * h + hh) * d, (size_t)h * d, m, d,
      end + m - 1 - start);
}

// A decode step's attention from the packed projection, `[b, 3 * h * d]`: the
// block of a head rotates its query and key as `ropei` does, writes its key and
// value into the caches at `past`, then attends up to and including them.
template <typename T>
__device__ void qkv_sdpa_decode(const T *qkv, const T *cos, const T *sin, T *k,
                                T *v, T *dst, const int h, const int d,
                                const int past, const size_t kv_batch_stride,
                                const float scale) {
  __shared__ __align__(16) float qs[SDPA_MAX_D];
  const size_t hd = (size_t)h * d;
  const T *src = qkv + blockIdx.y * 3 * hd + (size_t)blockIdx.x * d;
  const size_t at = blockIdx.y * kv_batch_stride + past * hd +
                    (size_t)blockIdx.x * d;
  const int i = 2 * threadIdx.x;
  if (i < d) {
    const float c = static_cast<float>(cos[i / 2]);
    const float s = static_cast<float>(sin[i / 2]);
    const float qa = static_cast<float>(src[i]);
    const float qb = static_cast<float>(src[i + 1]);
    const float ka = static_cast<float>(src[hd + i]);
    const float kb = static_cast<float>(src[hd + i + 1]);
    qs[i] = (qa * c - qb * s) * scale;
    qs[i + 1] = (qa * s + qb * c) * scale;
    k[at + i] = static_cast<T>(ka * c - kb * s);
    k[at + i + 1] = static_cast<T>(ka * s + kb * c);
    v[at + i] = src[2 * hd + i];
    v[at + i + 1] = src[2 * hd + i + 1];
  }
  __syncthreads();
  sdpa_decode_vec<T>(qs, k, v, nullptr, dst, h, d, past + 1, kv_batch_stride, 0,
                     0);
}

#define SDPA_DECODE_OP(TYPENAME, FN_NAME)                                      \
  extern "C" __global__ void FN_NAME(                                          \
      const TYPENAME *q, const TYPENAME *k, const TYPENAME *v,                 \
      const TYPENAME *mask, TYPENAME *dst, const int h, const int d,           \
      const int kv, const size_t kv_batch_stride,                              \
      const size_t mask_batch_stride, const int has_mask, const float scale) { \
    sdpa_decode<TYPENAME>(q, k, v, mask, dst, h, d, kv, kv_batch_stride,       \
                          mask_batch_stride, has_mask, scale);                 \
  }                                                                            \
  extern "C" __global__ void FN_NAME##_vec(                                    \
      const TYPENAME *q, const TYPENAME *k, const TYPENAME *v,                 \
      const TYPENAME *mask, TYPENAME *dst, const int h, const int d,           \
      const int kv, const size_t kv_batch_stride,                              \
      const size_t mask_batch_stride, const int has_mask, const float scale) { \
    __shared__ __align__(16) float qs[SDPA_MAX_D];                             \
    const size_t row = (blockIdx.y * (size_t)h + blockIdx.x) * d;              \
    for (int i = threadIdx.x; i < d; i += SDPA_THREADS)                        \
      qs[i] = static_cast<float>(q[row + i]) * scale;                          \
    __syncthreads();                                                           \
    sdpa_decode_vec<TYPENAME>(qs, k, v, mask, dst, h, d, kv, kv_batch_stride,  \
                              mask_batch_stride, has_mask);                    \
  }                                                                            \
  extern "C" __global__ void FN_NAME##_window(                                 \
      const TYPENAME *q, const TYPENAME *k, const TYPENAME *v, TYPENAME *dst,  \
      const int h, const int t, const int d, const int kv, const int context,  \
      const size_t batch_stride, const size_t head_stride,                     \
      const float scale) {                                                     \
    sdpa_window<TYPENAME>(q, k, v, dst, h, t, d, kv, context, batch_stride,    \
                          head_stride, scale);                                 \
  }                                                                            \
  extern "C" __global__ void qkv_##FN_NAME(                                    \
      const TYPENAME *qkv, const TYPENAME *cos, const TYPENAME *sin,           \
      TYPENAME *k, TYPENAME *v, TYPENAME *dst, const int64_t *pos,             \
      const int h, const int d, const int past, const size_t kv_batch_stride,  \
      const float scale) {                                                     \
    qkv_sdpa_decode<TYPENAME>(qkv, cos, sin, k, v, dst, h, d,                  \
                              past < 0 ? (int)*pos : past, kv_batch_stride,    \
                              scale);                                          \
  }

// y = x @ w^T for the m <= MT rows of x, with w in q8_0: int8 quants row-major
// [n, k] and one f16 scale per 32 quants of a row, [n, k / 32]. Each warp takes
// NPW rows of w against every row of x, so w is read once. Each lane takes 16
// quants, half a block, at a time; they are scaled as they are read and summed
// in f32. Needs k a multiple of 32 and x's rows 16-byte aligned.
template <typename T, int MT, int NPW>
__device__ void matmul_q8(const T *x, const int8_t *wq, const __half *ws, T *y,
                          const int m, const int n, const int k,
                          const int ldx) {
  constexpr int Q = 16;
  const int lane = threadIdx.x % WARP_SIZE;
  const int col0 =
      (blockIdx.x * (blockDim.x / WARP_SIZE) + threadIdx.x / WARP_SIZE) * NPW;
  if (col0 >= n)
    return;
  const int kb = k / 32;
  float acc[NPW][MT];
#pragma unroll
  for (int c = 0; c < NPW; ++c)
#pragma unroll
    for (int r = 0; r < MT; ++r)
      acc[c][r] = 0.f;
  for (int i0 = lane * Q; i0 < k; i0 += WARP_SIZE * Q) {
    float wf[NPW][Q];
#pragma unroll
    for (int c = 0; c < NPW; ++c) {
      if (col0 + c < n) {
        const int4 q =
            *reinterpret_cast<const int4 *>(wq + (size_t)(col0 + c) * k + i0);
        const int8_t *qb = reinterpret_cast<const int8_t *>(&q);
        const float sc = __half2float(ws[(size_t)(col0 + c) * kb + i0 / 32]);
#pragma unroll
        for (int e = 0; e < Q; ++e)
          wf[c][e] = sc * static_cast<float>(qb[e]);
      } else {
#pragma unroll
        for (int e = 0; e < Q; ++e)
          wf[c][e] = 0.f;
      }
    }
#pragma unroll
    for (int r = 0; r < MT; ++r) {
      if (r < m) {
        float xf[Q];
#pragma unroll
        for (int h = 0; h < Q; h += Vec16<T>::N)
          Vec16<T>::load(x + (size_t)r * ldx + i0 + h, xf + h);
#pragma unroll
        for (int c = 0; c < NPW; ++c)
#pragma unroll
          for (int e = 0; e < Q; ++e)
            acc[c][r] += wf[c][e] * xf[e];
      }
    }
  }
#pragma unroll
  for (int c = 0; c < NPW; ++c)
#pragma unroll
    for (int r = 0; r < MT; ++r)
      acc[c][r] = warp_reduce_sum(acc[c][r]);
  if (lane == 0) {
#pragma unroll
    for (int c = 0; c < NPW; ++c)
#pragma unroll
      for (int r = 0; r < MT; ++r)
        if (r < m && col0 + c < n)
          y[(size_t)r * n + col0 + c] = static_cast<T>(acc[c][r]);
  }
}

// 16 values of a weight's row, for gemv_around.
template <typename W> struct WeightRow {
  static __device__ __forceinline__ void load(const W *w, const __half *,
                                              float *wf) {
    constexpr int N = Vec16<W>::N;
#pragma unroll
    for (int e = 0; e < 16; e += N)
      Vec16<W>::load(w + e, wf + e);
  }
};
template <> struct WeightRow<int8_t> {
  static __device__ __forceinline__ void load(const int8_t *w, const __half *ws,
                                              float *wf) {
    const int4 q = *reinterpret_cast<const int4 *>(w);
    const int8_t *qb = reinterpret_cast<const int8_t *>(&q);
    const float scale = __half2float(*ws);
#pragma unroll
    for (int e = 0; e < 16; ++e)
      wf[e] = static_cast<float>(qb[e]) * scale;
  }
};

// The operations of gemv_around that its flags turn on.
#define GA_MODULATE 1
#define GA_BIAS 2
#define GA_RESIDUAL 4
#define GA_GATE 8
#define GA_GELU_ERF 16
#define GA_SILU 32

// What follows the product in gemv_around, for output `c` of the row whose
// residual and gate are at `res` and `gat`.
template <typename T>
static __device__ __forceinline__ float
around_output(float y, const T *bias, const T *residual, const T *gate,
              const size_t c, const size_t res, const size_t gat,
              const int flags) {
  if (flags & GA_BIAS)
    y += static_cast<float>(bias[c]);
  if (flags & GA_GELU_ERF)
    y = 0.5f * y * (1.f + erff(y * 0.7071067811865476f));
  if (flags & GA_SILU)
    y = y / (1.f + expf(-y));
  if (flags & GA_GATE)
    y *= static_cast<float>(gate[gat]);
  if (flags & GA_RESIDUAL)
    y += static_cast<float>(residual[res]);
  return y;
}

// One row through an [n, k] weight, fused with the operations around the
// product, see `Backend::gemv_around`:
//
//   x' = norm(x) * (1 + ada[k..]) + ada[..k]
//   y = residual + gate * act(w @ x' + bias)
//
// Everything is computed in f32 and rounded once, on the store. Each warp takes
// two rows of w, a lane reading 16 values at a time. A lane normalizes the
// values of x it multiplies, which costs a warp two sums and spares the block
// a barrier; it holds R rounds of them, so a normalized row is at most R * 512
// wide. R is 0 without a norm, for a row of any width.
//
// The weight is dense, or q8_0 laid out as for matmul_q8 with `ws` its scales.
// k is a multiple of 16, of 32 in q8_0, and the rows are 16-byte aligned.
template <typename T, typename W, int R>
__device__ void gemv_around(const T *x, const W *w, const __half *ws,
                            const T *ln_w, const T *ln_b, const T *ada,
                            const T *bias, const T *residual, const T *gate,
                            T *dst, const int n, const int k, const int flags,
                            const float eps) {
  constexpr int Q = 16;
  constexpr int NPW = 2;
  constexpr int N = Vec16<T>::N;
  const int lane = threadIdx.x % WARP_SIZE;
  const int row0 =
      (blockIdx.x * (blockDim.x / WARP_SIZE) + threadIdx.x / WARP_SIZE) * NPW;
  if (row0 >= n)
    return;

  float xs[R > 0 ? R : 1][Q];
  if (R > 0) {
    float sum = 0.f;
#pragma unroll
    for (int r = 0; r < R; ++r) {
      const int i0 = (r * WARP_SIZE + lane) * Q;
#pragma unroll
      for (int e = 0; e < Q; e += N) {
        if (i0 < k) {
          Vec16<T>::load(x + i0 + e, xs[r] + e);
        } else {
#pragma unroll
          for (int f = 0; f < N; ++f)
            xs[r][e + f] = 0.f;
        }
      }
#pragma unroll
      for (int e = 0; e < Q; ++e)
        sum += xs[r][e];
    }
    const float mean = warp_reduce_sum(sum) / k;
    float sum_sq = 0.f;
#pragma unroll
    for (int r = 0; r < R; ++r)
      if ((r * WARP_SIZE + lane) * Q < k)
#pragma unroll
        for (int e = 0; e < Q; ++e) {
          xs[r][e] -= mean;
          sum_sq += xs[r][e] * xs[r][e];
        }
    const float inv_std = rsqrtf(warp_reduce_sum(sum_sq) / k + eps);
#pragma unroll
    for (int r = 0; r < R; ++r) {
      const int i0 = (r * WARP_SIZE + lane) * Q;
      if (i0 < k)
#pragma unroll
        for (int e = 0; e < Q; e += N) {
          float a[N], b[N];
          Vec16<T>::load(ln_w + i0 + e, a);
          Vec16<T>::load(ln_b + i0 + e, b);
#pragma unroll
          for (int f = 0; f < N; ++f)
            xs[r][e + f] = xs[r][e + f] * inv_std * a[f] + b[f];
          if (flags & GA_MODULATE) {
            Vec16<T>::load(ada + k + i0 + e, a);
            Vec16<T>::load(ada + i0 + e, b);
#pragma unroll
            for (int f = 0; f < N; ++f)
              xs[r][e + f] = xs[r][e + f] * (1.f + a[f]) + b[f];
          }
        }
    }
  }

  float acc[NPW] = {0.f, 0.f};
  const int rounds = R > 0 ? R : (k + WARP_SIZE * Q - 1) / (WARP_SIZE * Q);
#pragma unroll (R > 0 ? R : 1)
  for (int r = 0; r < rounds; ++r) {
    const int i0 = (r * WARP_SIZE + lane) * Q;
    if (i0 >= k)
      break;
    float xf[Q];
#pragma unroll
    for (int e = 0; e < Q; e += N) {
      if (R > 0) {
#pragma unroll
        for (int f = 0; f < N; ++f)
          xf[e + f] = xs[r][e + f];
      } else {
        Vec16<T>::load(x + i0 + e, xf + e);
      }
    }
    float wf[NPW][Q];
#pragma unroll
    for (int c = 0; c < NPW; ++c) {
      const size_t at = (size_t)min(row0 + c, n - 1) * k + i0;
      WeightRow<W>::load(w + at, ws + at / 32, wf[c]);
    }
#pragma unroll
    for (int c = 0; c < NPW; ++c)
#pragma unroll
      for (int e = 0; e < Q; ++e)
        acc[c] += wf[c][e] * xf[e];
  }
#pragma unroll
  for (int c = 0; c < NPW; ++c)
    acc[c] = warp_reduce_sum(acc[c]);
  if (lane >= NPW || row0 + lane >= n)
    return;
  const int row = row0 + lane;
  const float y =
      around_output(acc[lane], bias, residual, gate, row, row, row, flags);
  dst[row] = static_cast<T>(y);
}

// As gemv_around for `m` rows, through a dense weight. A block takes MT rows of
// x: each warp normalizes one of them into shared memory, `[MT, k]` floats, then
// takes NPW rows of w against all of them, a lane reading 16 bytes at a time.
template <typename T>
__device__ void gemm_around(const T *x, const T *w, const T *ln_w,
                            const T *ln_b, const T *ada, const T *bias,
                            const T *residual, const T *gate, T *dst,
                            const int m, const int n, const int k,
                            const size_t ada_stride, const int has_norm,
                            const int flags, const float eps) {
  constexpr int MT = 8;
  constexpr int NPW = 2;
  constexpr int N = Vec16<T>::N;
  extern __shared__ __align__(16) float xs[];
  const int lane = threadIdx.x % WARP_SIZE;
  const int warp = threadIdx.x / WARP_SIZE;
  const int m0 = blockIdx.y * MT;

  if (warp < MT) {
    const int r = m0 + warp;
    float *xr = xs + warp * k;
    float sum = 0.f;
    for (int i = lane * N; i < k; i += WARP_SIZE * N) {
      float v[N];
#pragma unroll
      for (int e = 0; e < N; ++e)
        v[e] = 0.f;
      if (r < m)
        Vec16<T>::load(x + (size_t)r * k + i, v);
#pragma unroll
      for (int e = 0; e < N; ++e) {
        xr[i + e] = v[e];
        sum += v[e];
      }
    }
    if (has_norm && r < m) {
      const float mean = warp_reduce_sum(sum) / k;
      float sum_sq = 0.f;
      for (int i = lane * N; i < k; i += WARP_SIZE * N)
#pragma unroll
        for (int e = 0; e < N; ++e) {
          const float v = xr[i + e] - mean;
          sum_sq += v * v;
        }
      const float inv_std = rsqrtf(warp_reduce_sum(sum_sq) / k + eps);
      const T *ar = ada + r * ada_stride;
      for (int i = lane * N; i < k; i += WARP_SIZE * N) {
        float a[N], b[N];
        Vec16<T>::load(ln_w + i, a);
        Vec16<T>::load(ln_b + i, b);
#pragma unroll
        for (int e = 0; e < N; ++e) {
          float v = (xr[i + e] - mean) * inv_std * a[e] + b[e];
          if (flags & GA_MODULATE)
            v = v * (1.f + static_cast<float>(ar[k + i + e])) +
                static_cast<float>(ar[i + e]);
          xr[i + e] = v;
        }
      }
    }
  }
  __syncthreads();

  const int row0 = (blockIdx.x * (blockDim.x / WARP_SIZE) + warp) * NPW;
  if (row0 >= n)
    return;
  float acc[NPW][MT];
#pragma unroll
  for (int c = 0; c < NPW; ++c)
#pragma unroll
    for (int r = 0; r < MT; ++r)
      acc[c][r] = 0.f;
  for (int i = lane * N; i < k; i += WARP_SIZE * N) {
    float wf[NPW][N];
#pragma unroll
    for (int c = 0; c < NPW; ++c)
      Vec16<T>::load(w + (size_t)min(row0 + c, n - 1) * k + i, wf[c]);
#pragma unroll
    for (int r = 0; r < MT; ++r)
#pragma unroll
      for (int e = 0; e < N; e += 4) {
        float xf[4];
        Vec16<float>::load(xs + r * k + i + e, xf);
#pragma unroll
        for (int c = 0; c < NPW; ++c)
#pragma unroll
          for (int f = 0; f < 4; ++f)
            acc[c][r] += wf[c][e + f] * xf[f];
      }
  }
  float y = 0.f;
#pragma unroll
  for (int c = 0; c < NPW; ++c)
#pragma unroll
    for (int r = 0; r < MT; ++r) {
      const float a = warp_reduce_sum(acc[c][r]);
      y = lane == c * MT + r ? a : y;
    }
  const int c = row0 + lane / MT;
  const size_t r = m0 + lane % MT;
  if (lane >= NPW * MT || c >= n || r >= m)
    return;
  dst[r * n + c] = static_cast<T>(around_output(y, bias, residual, gate, c,
                                                r * n + c, r * ada_stride + c,
                                                flags));
}

// q8_0 weights, laid out as for matmul_q8, to a dense [n, k] matrix.
template <typename T>
__device__ void dequant_q8(const int8_t *wq, const __half *ws, T *out,
                           const size_t numel, const int k) {
  const size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
  if (i >= numel)
    return;
  const size_t row = i / k;
  const int col = i % k;
  const float sc = __half2float(ws[row * (k / 32) + col / 32]);
  out[i] = static_cast<T>(sc * static_cast<float>(wq[i]));
}

#define MATMUL_Q8_OP_M(TYPENAME, FN_NAME, MT)                                  \
  extern "C" __global__ void FN_NAME##_m##MT(                                  \
      const TYPENAME *x, const int8_t *wq, const __half *ws, TYPENAME *y,      \
      const int m, const int n, const int k, const int ldx) {                  \
    matmul_q8<TYPENAME, MT, 2>(x, wq, ws, y, m, n, k, ldx);                    \
  }
#define MATMUL_Q8_OP(TYPENAME, FN_NAME, DEQUANT_NAME)                          \
  MATMUL_Q8_OP_M(TYPENAME, FN_NAME, 1)                                         \
  MATMUL_Q8_OP_M(TYPENAME, FN_NAME, 2)                                         \
  MATMUL_Q8_OP_M(TYPENAME, FN_NAME, 4)                                         \
  MATMUL_Q8_OP_M(TYPENAME, FN_NAME, 8)                                         \
  MATMUL_Q8_OP_M(TYPENAME, FN_NAME, 16)                                        \
  extern "C" __global__ void DEQUANT_NAME(const int8_t *wq, const __half *ws,  \
                                          TYPENAME *out, const size_t numel,   \
                                          const int k) {                       \
    dequant_q8<TYPENAME>(wq, ws, out, numel, k);                               \
  }

#define GEMV_AROUND_OP_R(TYPENAME, WEIGHT, FN_NAME, R)                         \
  extern "C" __global__ void FN_NAME##_r##R(                                   \
      const TYPENAME *x, const WEIGHT *w, const __half *ws,                    \
      const TYPENAME *ln_w, const TYPENAME *ln_b, const TYPENAME *ada,         \
      const TYPENAME *bias, const TYPENAME *residual, const TYPENAME *gate,    \
      TYPENAME *dst, const int n, const int k, const int flags,                \
      const float eps) {                                                       \
    gemv_around<TYPENAME, WEIGHT, R>(x, w, ws, ln_w, ln_b, ada, bias,          \
                                     residual, gate, dst, n, k, flags, eps);   \
  }
#define GEMV_AROUND_OP(TYPENAME, WEIGHT, FN_NAME)                              \
  GEMV_AROUND_OP_R(TYPENAME, WEIGHT, FN_NAME, 0)                               \
  GEMV_AROUND_OP_R(TYPENAME, WEIGHT, FN_NAME, 1)                               \
  GEMV_AROUND_OP_R(TYPENAME, WEIGHT, FN_NAME, 2)                               \
  GEMV_AROUND_OP_R(TYPENAME, WEIGHT, FN_NAME, 4)

#define GEMM_AROUND_OP(TYPENAME, FN_NAME)                                      \
  extern "C" __global__ void FN_NAME(                                          \
      const TYPENAME *x, const TYPENAME *w, const TYPENAME *ln_w,              \
      const TYPENAME *ln_b, const TYPENAME *ada, const TYPENAME *bias,         \
      const TYPENAME *residual, const TYPENAME *gate, TYPENAME *dst,           \
      const int m, const int n, const int k, const size_t ada_stride,          \
      const int has_norm, const int flags, const float eps) {                  \
    gemm_around<TYPENAME>(x, w, ln_w, ln_b, ada, bias, residual, gate, dst, m, \
                          n, k, ada_stride, has_norm, flags, eps);             \
  }

#define SOFTMAX_OP(TYPENAME, ACC_TYPENAME, FN_NAME)                            \
  extern "C" __global__ void FN_NAME(const TYPENAME *src, TYPENAME *dst,       \
                                     const int n_cols) {                       \
    softmax<TYPENAME, ACC_TYPENAME>(src, dst, n_cols);                         \
  }

#define RMSNORM_OP(TYPENAME, FN_NAME)                                          \
  extern "C" __global__ void FN_NAME(const TYPENAME *src, TYPENAME *dst,       \
                                     const TYPENAME *alpha, const int n_cols,  \
                                     const int block_size, const float eps) {  \
    rmsnorm<TYPENAME>(src, dst, alpha, n_cols, block_size, eps);               \
  }

#define LAYERNORM_OP(TYPENAME, FN_NAME)                                        \
  extern "C" __global__ void FN_NAME(                                          \
      const TYPENAME *src, TYPENAME *dst, const TYPENAME *alpha,               \
      const TYPENAME *beta, const int n_cols, const int block_size,            \
      const float eps, const int remove_mean) {                                \
    layernorm<TYPENAME>(src, dst, alpha, beta, n_cols, block_size, eps,        \
                        remove_mean);                                          \
  }

#define ROPE_OP(TYPENAME, FN_NAME, FN_NAME_I, FN_NAME_THD)                     \
  extern "C" __global__ void FN_NAME_I(                                        \
      const TYPENAME *src, const TYPENAME *cos, const TYPENAME *sin,           \
      TYPENAME *dst, const uint32_t bh, const uint32_t td,                     \
      const uint32_t stride_b) {                                               \
    ropei<TYPENAME>(src, cos, sin, dst, bh, td, stride_b);                     \
  }                                                                            \
  extern "C" __global__ void FN_NAME(                                          \
      const TYPENAME *src, const TYPENAME *cos, const TYPENAME *sin,           \
      TYPENAME *dst, const uint32_t bh, const uint32_t td, const uint32_t d,   \
      const uint32_t stride_b) {                                               \
    rope<TYPENAME>(src, cos, sin, dst, bh, td, d, stride_b);                   \
  }                                                                            \
  extern "C" __global__ void FN_NAME_THD(                                      \
      const TYPENAME *src, const TYPENAME *cos, const TYPENAME *sin,           \
      TYPENAME *dst, const uint32_t b, const uint32_t t, const uint32_t h,     \
      const uint32_t d, const uint32_t stride_b) {                             \
    rope_thd<TYPENAME>(src, cos, sin, dst, b, t, h, d, stride_b);              \
  }

#if __CUDA_ARCH__ >= 800
SOFTMAX_OP(__nv_bfloat16, float, softmax_bf16)
SDPA_DECODE_OP(__nv_bfloat16, sdpa_decode_bf16)
MATMUL_Q8_OP(__nv_bfloat16, matmul_q8_bf16, dequant_q8_bf16)
GEMV_AROUND_OP(__nv_bfloat16, __nv_bfloat16, gemv_around_bf16)
GEMM_AROUND_OP(__nv_bfloat16, gemm_around_bf16)
GEMV_AROUND_OP(__nv_bfloat16, int8_t, gemv_around_q8_bf16)
RMSNORM_OP(__nv_bfloat16, rmsnorm_bf16)
LAYERNORM_OP(__nv_bfloat16, layernorm_bf16)
ROPE_OP(__nv_bfloat16, rope_bf16, rope_i_bf16, rope_thd_bf16)
SUM_OP(__nv_bfloat16, sum_bf16)
FAST_OP(__nv_bfloat16, fast_min_bf16, fast_max_bf16, fast_argmin_bf16,
        fast_argmax_bf16, fast_sum_bf16)
#endif

#if __CUDA_ARCH__ >= 530
SOFTMAX_OP(__half, float, softmax_f16)
SDPA_DECODE_OP(__half, sdpa_decode_f16)
MATMUL_Q8_OP(__half, matmul_q8_f16, dequant_q8_f16)
GEMV_AROUND_OP(__half, __half, gemv_around_f16)
GEMM_AROUND_OP(__half, gemm_around_f16)
GEMV_AROUND_OP(__half, int8_t, gemv_around_q8_f16)
RMSNORM_OP(__half, rmsnorm_f16)
LAYERNORM_OP(__half, layernorm_f16)
ROPE_OP(__half, rope_f16, rope_i_f16, rope_thd_f16)
SUM_OP(__half, sum_f16)
FAST_OP(__half, fast_min_f16, fast_max_f16, fast_argmin_f16, fast_argmax_f16,
        fast_sum_f16)
#endif

SUM_OP(float, sum_f32)
SUM_OP(double, sum_f64)
SUM_OP(uint32_t, sum_u32)
SOFTMAX_OP(float, float, softmax_f32)
SDPA_DECODE_OP(float, sdpa_decode_f32)
MATMUL_Q8_OP(float, matmul_q8_f32, dequant_q8_f32)
GEMV_AROUND_OP(float, float, gemv_around_f32)
GEMM_AROUND_OP(float, gemm_around_f32)
GEMV_AROUND_OP(float, int8_t, gemv_around_q8_f32)
SOFTMAX_OP(double, double, softmax_f64)
RMSNORM_OP(float, rmsnorm_f32)
RMSNORM_OP(double, rmsnorm_f64)
LAYERNORM_OP(float, layernorm_f32)
LAYERNORM_OP(double, layernorm_f64)
ROPE_OP(float, rope_f32, rope_i_f32, rope_thd_f32)
ROPE_OP(double, rope_f64, rope_i_f64, rope_thd_f64)

FAST_OP(float, fast_min_f32, fast_max_f32, fast_argmin_f32, fast_argmax_f32,
        fast_sum_f32)
FAST_OP(double, fast_min_f64, fast_max_f64, fast_argmin_f64, fast_argmax_f64,
        fast_sum_f64)
FAST_OP(uint32_t, fast_min_u32, fast_max_u32, fast_argmin_u32, fast_argmax_u32,
        fast_sum_u32)
FAST_OP(int64_t, fast_min_i64, fast_max_i64, fast_argmin_i64, fast_argmax_i64,
        fast_sum_i64)
FAST_OP(uint8_t, fast_min_u8, fast_max_u8, fast_argmin_u8, fast_argmax_u8,
        fast_sum_u8)
