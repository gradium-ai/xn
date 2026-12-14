// Row-wise RMSNorm, f32 accumulation. One threadgroup (256 threads = 8 simdgroups) per row.
// dst = x * rsqrt(mean(x^2) + eps) * alpha

struct RmsNormPc {
    uint ncols;
    float eps;
};

kernel void rmsnorm(
    device const SCALAR *src [[buffer(0)]],
    device SCALAR *dst [[buffer(1)]],
    device const SCALAR *alpha [[buffer(2)]],
    constant RmsNormPc &pc [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float sh[8];
    uint base = row * pc.ncols;

    float acc = 0.0;
    for (uint c = tid; c < pc.ncols; c += 256u) {
        float x = LOAD(src[base + c]);
        acc = fma(x, x, acc);
    }
    acc = simd_sum(acc);
    if (lane == 0u) sh[sg_id] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float tot = simd_sum(lane < 8u ? sh[lane] : 0.0f);
    float scale = rsqrt(tot / float(pc.ncols) + pc.eps);

    for (uint c = tid; c < pc.ncols; c += 256u) {
        dst[base + c] = STORE(scale * LOAD(src[base + c]) * LOAD(alpha[c]));
    }
}
