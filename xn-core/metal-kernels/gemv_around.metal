// A matrix-vector product fused with the operations around it:
//
//   x' = norm ? ln(x) * ln_w + ln_b : x,  then x' = x' * (1 + scale) + shift with ada
//   y  = act(W x' + bias)
//   dst = residual ? residual + (gate ? gate * y : y) : y
//
// A decode step runs one row through many small layers, where starting a kernel and waiting for
// the one before it costs as much as its arithmetic. Everything is computed in f32 and rounded
// once, on the store.
//
// Each simdgroup owns one output row. Lane j holds the input quads j, j + 32, ... and reads the
// same quads of the weight's row, so that with a LayerNorm the quads a lane normalizes are those
// it multiplies: the mean and variance are two sums over the simdgroup, computed again in each
// one, which is cheaper than sharing them across a barrier.
//
// The weight is dense, `n * k` SCALARs, or q8_0: `n * k` quants and one f16 scale per 32.

// Input quads a lane can hold for the LayerNorm: the largest normalized row is 128 times this.
#define GA_MAX_ROUNDS 16u

constant uint GA_K [[function_constant(0)]];
constant bool GA_NORM [[function_constant(1)]];
constant bool GA_MODULATE [[function_constant(2)]];
constant bool GA_BIAS [[function_constant(3)]];
constant uint GA_ACT [[function_constant(4)]];
constant bool GA_RESIDUAL [[function_constant(5)]];
constant bool GA_GATE [[function_constant(6)]];
constant bool GA_Q8 [[function_constant(7)]];

constant bool GA_DENSE = !GA_Q8;
constant bool GA_ADA = GA_MODULATE || GA_GATE;
constant uint GA_QUADS = GA_K / 4u;
constant uint GA_ROUNDS = (GA_QUADS + 31u) / 32u;

struct GemvAroundPc {
    uint n;
    uint ada_stride;
    uint gate_offset;
    float eps;
};

kernel void gemv_around(
    device const SCALAR4 *x [[buffer(0)]],
    device const SCALAR4 *w [[buffer(1), function_constant(GA_DENSE)]],
    device const char4 *qs [[buffer(1), function_constant(GA_Q8)]],
    device const SCALAR4 *ln_w [[buffer(2), function_constant(GA_NORM)]],
    device const SCALAR4 *ln_b [[buffer(3), function_constant(GA_NORM)]],
    device const SCALAR *ada [[buffer(4), function_constant(GA_ADA)]],
    device const SCALAR *bias [[buffer(5), function_constant(GA_BIAS)]],
    device const SCALAR *residual [[buffer(6), function_constant(GA_RESIDUAL)]],
    device SCALAR *dst [[buffer(7)]],
    device const half *scales [[buffer(8), function_constant(GA_Q8)]],
    constant GemvAroundPc &pc [[buffer(9)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint sgs [[simdgroups_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint row = group.x * sgs + sg_id;
    if (row >= pc.n) return;
    device const SCALAR4 *xr = x + group.y * GA_QUADS;

    float4 xs[GA_MAX_ROUNDS];
    if (GA_NORM) {
        float sum = 0.0f;
        for (uint i = 0u; i < GA_ROUNDS; i++) {
            uint q = lane + 32u * i;
            xs[i] = q < GA_QUADS ? LOAD4(xr[q]) : float4(0.0f);
            sum += dot(xs[i], float4(1.0f));
        }
        float mean = simd_sum(sum) / float(GA_K);
        float sum_sq = 0.0f;
        for (uint i = 0u; i < GA_ROUNDS; i++) {
            if (lane + 32u * i < GA_QUADS) {
                xs[i] -= mean;
                sum_sq += dot(xs[i], xs[i]);
            }
        }
        float inv_std = rsqrt(simd_sum(sum_sq) / float(GA_K) + pc.eps);
        for (uint i = 0u; i < GA_ROUNDS; i++) {
            uint q = lane + 32u * i;
            if (q < GA_QUADS) {
                xs[i] = xs[i] * inv_std * LOAD4(ln_w[q]) + LOAD4(ln_b[q]);
                if (GA_MODULATE) {
                    device const SCALAR4 *shift =
                        (device const SCALAR4 *)(ada + group.y * pc.ada_stride);
                    xs[i] = xs[i] * (1.0f + LOAD4(shift[GA_QUADS + q])) + LOAD4(shift[q]);
                }
            }
        }
    }

    float acc = 0.0f;
    for (uint i = 0u; i < GA_ROUNDS; i++) {
        uint q = lane + 32u * i;
        if (q < GA_QUADS) {
            float4 xq = GA_NORM ? xs[i] : LOAD4(xr[q]);
            uint at = row * GA_QUADS + q;
            acc += GA_Q8 ? float(scales[at / 8u]) * dot(float4(qs[at]), xq)
                         : dot(LOAD4(w[at]), xq);
        }
    }
    float y = simd_sum(acc);

    if (lane != 0u) return;
    if (GA_BIAS) y += LOAD(bias[row]);
    if (GA_ACT == 1u) y = y * 0.5f * (1.0f + erf_approx(y * 0.7071067811865476f));
    if (GA_ACT == 2u) y = y / (1.0f + exp(-y));
    if (GA_GATE) y *= LOAD(ada[group.y * pc.ada_stride + pc.gate_offset + row]);
    uint at = group.y * pc.n + row;
    if (GA_RESIDUAL) y += LOAD(residual[at]);
    dst[at] = STORE(y);
}
