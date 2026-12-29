#include "cuda_fp16.h"
#include "cuda_bf16.h"
#include<stdint.h>

template <typename T>
__device__ void ropei(const T * cos, const T * sin, const T * src, T * dst, const uint32_t bh, const uint32_t td, const uint32_t h, const uint32_t cs_stride_b) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (2 * idx >= bh * td) return;

    uint32_t i_bh = idx / (td / 2);
    uint32_t rope_idx = idx % (td / 2);
    uint32_t cos_idx = rope_idx;
    if (cs_stride_b > 0) {
        cos_idx += (i_bh / h) * cs_stride_b;
    }
    T c = cos[cos_idx];
    T s = sin[cos_idx];

    T src1 = src[2 * idx];
    T src2 = src[2 * idx + 1];

    dst[2 * idx] = src1 * c - src2 * s;
    dst[2 * idx + 1] = src1 * s + src2 * c;
}

template <typename T>
__device__ void rope(const T * cos, const T * sin, const T * src, T * dst, const uint32_t bh, const uint32_t td, const uint32_t d, const uint32_t h, const uint32_t cs_stride_b) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (2 * idx >= bh * td) return;

    uint32_t i_bh = idx / (td / 2);
    uint32_t i_td = idx - (td / 2) * i_bh;
    uint32_t i_t = i_td / (d / 2);
    uint32_t i_d = i_td - (d / 2) * i_t;
    uint32_t i1 = i_bh * td + i_t * d + i_d;
    uint32_t i2 = i1 + d / 2;
    uint32_t i_cs = i_t * (d / 2) + i_d;
    if (cs_stride_b > 0) {
        i_cs += (i_bh / h) * cs_stride_b;
    }
    T c = cos[i_cs];
    T s = sin[i_cs];
    T src1 = src[i1];
    T src2 = src[i2];

    dst[i1] = src1 * c - src2 * s;
    dst[i2] = src1 * s + src2 * c;
}

template <typename T>
__device__ void rope_thd(
    const T * cos,
    const T * sin,
    const T * src,
    T * dst,
    const uint32_t b,
    const uint32_t t,
    const uint32_t h,
    const uint32_t d,
    const uint32_t cs_stride_b
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (2 * idx >= b * t * h * d) return;

    uint32_t i_bth = idx / (d / 2);
    uint32_t i_d = idx - (d / 2) * i_bth;
    uint32_t i_b = i_bth / (t * h);
    uint32_t i_t = (i_bth / h) % t;
    uint32_t i1 = i_bth * d + i_d;
    uint32_t i2 = i1 + d / 2;
    uint32_t i_cs = i_t * (d / 2) + i_d;
    if (cs_stride_b > 0) {
        i_cs += i_b * cs_stride_b;
    }
    T c = cos[i_cs];
    T s = sin[i_cs];
    T src1 = src[i1];
    T src2 = src[i2];

    dst[i1] = src1 * c - src2 * s;
    dst[i2] = src1 * s + src2 * c;
}

#define ROPE_OP(TYPENAME, FN_NAME, FN_NAME_I, FN_NAME_THD) \
  extern "C" __global__ void FN_NAME_I( \
      const TYPENAME *cos, \
      const TYPENAME *sin, \
      const TYPENAME *src, \
      TYPENAME *dst, \
      const uint32_t bh, \
      const uint32_t td, \
      const uint32_t h, \
      const uint32_t cs_stride_b) { \
    ropei<TYPENAME>(cos, sin, src, dst, bh, td, h, cs_stride_b); \
  } \
  extern "C" __global__ void FN_NAME( \
      const TYPENAME *cos, \
      const TYPENAME *sin, \
      const TYPENAME *src, \
      TYPENAME *dst, \
      const uint32_t bh, \
      const uint32_t td, \
      const uint32_t d, \
      const uint32_t h, \
      const uint32_t cs_stride_b) { \
    rope<TYPENAME>(cos, sin, src, dst, bh, td, d, h, cs_stride_b); \
  } \
  extern "C" __global__ void FN_NAME_THD( \
      const TYPENAME *cos, \
      const TYPENAME *sin, \
      const TYPENAME *src, \
      TYPENAME *dst, \
      const uint32_t b, \
      const uint32_t t, \
      const uint32_t h, \
      const uint32_t d, \
      const uint32_t cs_stride_b) { \
    rope_thd<TYPENAME>(cos, sin, src, dst, b, t, h, d, cs_stride_b); \
  } \

#if __CUDA_ARCH__ >= 800
ROPE_OP(__nv_bfloat16, rope_bf16, rope_i_bf16, rope_thd_bf16)
#endif

#if __CUDA_ARCH__ >= 530
ROPE_OP(__half, rope_f16, rope_i_f16, rope_thd_f16)
#endif

ROPE_OP(float, rope_f32, rope_i_f32, rope_thd_f32)
ROPE_OP(double, rope_f64, rope_i_f64, rope_thd_f64)

// Split packed QKV once. Rotate adjacent pairs as in ropei, writing K and V
// directly to their final positions in either cache layout.
template <typename T>
__device__ void qkv_rope_cache(
    const T *qkv, const T *cos, const T *sin,
    T *q, T *k, T *v, unsigned pairs, unsigned t, unsigned h,
    unsigned d, unsigned cap, unsigned offset, unsigned bhtd) {
    unsigned idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= pairs) return;
    unsigned p = idx % (d / 2);
    unsigned row = idx / (d / 2);
    unsigned head = row % h;
    unsigned token = row / h;
    unsigned ti = token % t, bi = token / t;
    unsigned hd = h * d;
    unsigned src = token * (3 * hd) + head * d + 2 * p;
    unsigned dst = bhtd ? ((bi * h + head) * t + ti) * d + 2 * p : 2 * idx;
    unsigned kv = (bhtd ? (bi * h + head) * cap + offset + ti
                        : (bi * cap + offset + ti) * h + head) * d + 2 * p;
    unsigned cs = ti * (d / 2) + p;
    T c = cos[cs], s = sin[cs];
    T qa = qkv[src], qb = qkv[src + 1];
    T ka = qkv[src + hd], kb = qkv[src + hd + 1];
    q[dst] = qa * c - qb * s;
    q[dst + 1] = qa * s + qb * c;
    k[kv] = ka * c - kb * s;
    k[kv + 1] = ka * s + kb * c;
    v[kv] = qkv[src + 2 * hd];
    v[kv + 1] = qkv[src + 2 * hd + 1];
}

extern "C" __global__ void qkv_rope_cache_f32(
    const float *qkv, const float *cos, const float *sin,
    float *q, float *k, float *v, unsigned pairs, unsigned t, unsigned h,
    unsigned d, unsigned cap, unsigned offset, unsigned bhtd) {
    qkv_rope_cache(qkv, cos, sin, q, k, v, pairs, t, h, d, cap, offset, bhtd);
}

#if __CUDA_ARCH__ >= 800

extern "C" __global__ void qkv_rope_cache_bf16(
    const __nv_bfloat16 *qkv, const __nv_bfloat16 *cos, const __nv_bfloat16 *sin,
    __nv_bfloat16 *q, __nv_bfloat16 *k, __nv_bfloat16 *v, unsigned pairs, unsigned t, unsigned h,
    unsigned d, unsigned cap, unsigned offset, unsigned bhtd) {
    qkv_rope_cache(qkv, cos, sin, q, k, v, pairs, t, h, d, cap, offset, bhtd);
}
#endif
