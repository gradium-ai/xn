// Row-wise LayerNorm, f32 accumulation. One threadgroup (256 threads = 8 simdgroups) per row.
// remove_mean == 1: y = (x - mean) / sqrt(var + eps) * weight + bias
// remove_mean == 0: y =  x        / sqrt(var + eps) * weight + bias

struct LayerNormPc {
    uint ncols;
    float eps;
    uint remove_mean;
};

kernel void layernorm(
    device const SCALAR *src [[buffer(0)]],
    device SCALAR *dst [[buffer(1)]],
    device const SCALAR *weight [[buffer(2)]],
    device const SCALAR *bias [[buffer(3)]],
    constant LayerNormPc &pc [[buffer(4)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float sh_sum[8];
    threadgroup float sh_sq[8];
    uint base = row * pc.ncols;

    float s1 = 0.0;
    float s2 = 0.0;
    for (uint c = tid; c < pc.ncols; c += 256u) {
        float x = LOAD(src[base + c]);
        s1 += x;
        s2 = fma(x, x, s2);
    }
    s1 = simd_sum(s1);
    s2 = simd_sum(s2);
    if (lane == 0u) {
        sh_sum[sg_id] = s1;
        sh_sq[sg_id] = s2;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float tot1 = lane < 8u ? sh_sum[lane] : 0.0f;
    float tot2 = lane < 8u ? sh_sq[lane] : 0.0f;
    float mean = simd_sum(tot1) / float(pc.ncols);
    float var = simd_sum(tot2) / float(pc.ncols) - mean * mean;
    float inv_std = rsqrt(max(var, 0.0f) + pc.eps);
    float mean_off = pc.remove_mean != 0u ? mean : 0.0f;

    for (uint c = tid; c < pc.ncols; c += 256u) {
        float lhs = (LOAD(src[base + c]) - mean_off) * inv_std;
        dst[base + c] = STORE(fma(lhs, LOAD(weight[c]), LOAD(bias[c])));
    }
}
