// Split-K partial-sum reduction for f32 GEMM:
//   src:  [split_k, mn] (contiguous f32 partial products)
//   bias: [n] or [m]    (optional; dummy buffer when has_bias == 0)
//   dst:  [mn]
//   bias_mode: 0 = none, 1 = col bias (bias[i % n]), 2 = row bias (bias[i / n])

struct SplitkReducePc {
    uint mn;
    uint n;
    uint split_k;
    uint bias_mode;
};

kernel void splitk_reduce(
    device const float *src [[buffer(0)]],
    device const float *bias [[buffer(1)]],
    device float *dst [[buffer(2)]],
    constant SplitkReducePc &pc [[buffer(3)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid >= pc.mn) {
        return;
    }
    float acc = 0.0f;
    for (uint s = 0u; s < pc.split_k; s++) {
        acc += src[s * pc.mn + tid];
    }
    if (pc.bias_mode == 1u) {
        acc += bias[tid % pc.n];
    } else if (pc.bias_mode == 2u) {
        acc += bias[tid / pc.n];
    }
    dst[tid] = acc;
}
