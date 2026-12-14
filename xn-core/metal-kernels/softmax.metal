// Row-wise softmax. One threadgroup (256 threads = 8 simdgroups) per row.
// Reductions accumulate in f32 using simd_max / simd_sum (2 barriers total instead of 19).

struct SoftmaxPc {
    uint ncols;
};

kernel void softmax(
    device const SCALAR *src [[buffer(0)]],
    device SCALAR *dst [[buffer(1)]],
    constant SoftmaxPc &pc [[buffer(2)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float sh_max[8];
    threadgroup float sh_sum[8];
    uint base = row * pc.ncols;

    float m = -INFINITY;
    for (uint c = tid; c < pc.ncols; c += 256u) m = max(m, LOAD(src[base + c]));
    m = simd_max(m);
    if (lane == 0u) sh_max[sg_id] = m;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float maxv = simd_max(lane < 8u ? sh_max[lane] : -INFINITY);

    float sum = 0.0f;
    for (uint c = tid; c < pc.ncols; c += 256u) {
        float e = exp(LOAD(src[base + c]) - maxv);
        dst[base + c] = STORE(e);
        sum += e;
    }
    sum = simd_sum(sum);
    if (lane == 0u) sh_sum[sg_id] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float inv = 1.0f / simd_sum(lane < 8u ? sh_sum[lane] : 0.0f);

    for (uint c = tid; c < pc.ncols; c += 256u) {
        dst[base + c] = STORE(LOAD(dst[base + c]) * inv);
    }
}
