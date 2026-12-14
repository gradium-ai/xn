// Fused LayerNorm + adaLN modulate:
//   dst[r, c] = (ln(src[r])[c] * weight[c] + bias[c]) * (1 + ada[r * ada_stride + cols + c])
//             + ada[r * ada_stride + c]
//
// One threadgroup of 256 threads (8 simdgroups) per row.

struct LayerNormModulatePc {
    uint rows;
    uint cols;
    uint ada_stride;
    float eps;
};

kernel void layernorm_modulate(
    device const SCALAR *src [[buffer(0)]],
    device const SCALAR *weight [[buffer(1)]],
    device const SCALAR *bias [[buffer(2)]],
    device const SCALAR *ada [[buffer(3)]],
    device SCALAR *dst [[buffer(4)]],
    constant LayerNormModulatePc &pc [[buffer(5)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    if (row >= pc.rows) return;
    uint base = row * pc.cols;
    uint ada_base = row * pc.ada_stride;

    threadgroup float sh_sum[8];
    threadgroup float sh_var[8];

    float sum = 0.0f;
    for (uint i = tid; i < pc.cols; i += 256u) {
        sum += LOAD(src[base + i]);
    }
    sum = simd_sum(sum);
    if (lane == 0u) sh_sum[sg_id] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mean = 0.0f;
    for (uint s = 0u; s < 8u; s++) mean += sh_sum[s];
    mean /= float(pc.cols);

    float sum_sq = 0.0f;
    for (uint i = tid; i < pc.cols; i += 256u) {
        float d = LOAD(src[base + i]) - mean;
        sum_sq = fma(d, d, sum_sq);
    }
    sum_sq = simd_sum(sum_sq);
    if (lane == 0u) sh_var[sg_id] = sum_sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total_sq = 0.0f;
    for (uint s = 0u; s < 8u; s++) total_sq += sh_var[s];
    float inv_std = rsqrt(total_sq / float(pc.cols) + pc.eps);

    for (uint i = tid; i < pc.cols; i += 256u) {
        float ln = (LOAD(src[base + i]) - mean) * inv_std * LOAD(weight[i]) + LOAD(bias[i]);
        float ln_q = LOAD(STORE(ln));
        float shift = LOAD(ada[ada_base + i]);
        float scale = LOAD(ada[ada_base + pc.cols + i]);
        float one_plus_scale = LOAD(STORE(scale + 1.0f));
        float prod = LOAD(STORE(ln_q * one_plus_scale));
        dst[base + i] = STORE(prod + shift);
    }
}
