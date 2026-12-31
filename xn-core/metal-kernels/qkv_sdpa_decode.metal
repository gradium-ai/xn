// One decode step of attention, from the packed projection to the attention output:
// `qkv_rope_cache` for a single position, then `sdpa_decode` over the cache.
//
//   qkv:             [b, 3 * h * D]
//   cos/sin:         [D / 2], the rotation of this position
//   k_cache/v_cache: [b, cache_cap, h, D], filled up to `past`; this position is written there
//   dst:             [b, h * D]
//
// One threadgroup per (batch, head). Each stream of D / 4 lanes, a quad of the head's
// dimensions a lane, runs its share of the positions, and the streams are merged at the end.
// The new position is taken from registers, as nothing orders a write to the cache with the
// reads of the other lanes.

struct QkvSdpaDecodePc {
    uint h;
    uint cache_cap;
    uint past;
    float scale;
};

// The running softmax of one stream: `acc / denom` is its attention, with scores relative to
// `top`.
struct AttentionStream {
    float4 acc;
    float denom;
    float top;

    void add(float score, float4 value) {
        if (score > top) {
            float c = exp(top - score);
            acc *= c;
            denom *= c;
            top = score;
        }
        float p = exp(score - top);
        acc += p * value;
        denom += p;
    }
};

template <uint L>
inline float stream_sum(float x) {
    #pragma unroll
    for (uint step = L / 2u; step > 0u; step /= 2u) x += simd_shuffle_xor(x, step);
    return x;
}

template <uint D>
kernel void qkv_sdpa_decode(
    device const SCALAR4 *qkv [[buffer(0)]],
    device const SCALAR *cosb [[buffer(1)]],
    device const SCALAR *sinb [[buffer(2)]],
    device SCALAR4 *k_cache [[buffer(3)]],
    device SCALAR4 *v_cache [[buffer(4)]],
    device SCALAR4 *dst [[buffer(5)]],
    constant QkvSdpaDecodePc &pc [[buffer(6)]],
    uint head [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    const uint L = D / 4u;
    const uint STREAMS = 256u / L;
    uint l = tid % L;
    uint stream = tid / L;
    // In quads: this head's row of the projection and of the cache.
    uint hq = pc.h * L;
    uint at = (head % pc.h) * L + l;
    uint row = (head / pc.h) * 3u * hq + at;
    uint cache = (head / pc.h) * pc.cache_cap * hq + at;

    float2 c = float2(LOAD(cosb[2u * l]), LOAD(cosb[2u * l + 1u]));
    float2 s = float2(LOAD(sinb[2u * l]), LOAD(sinb[2u * l + 1u]));
    float4 q = LOAD4(qkv[row]);
    float4 k = LOAD4(qkv[row + hq]);
    q = q * c.xxyy + float4(-q.y, q.x, -q.w, q.z) * s.xxyy;
    k = k * c.xxyy + float4(-k.y, k.x, -k.w, k.z) * s.xxyy;
    float4 v = LOAD4(qkv[row + 2u * hq]);

    AttentionStream a = {float4(0.0f), 0.0f, -INFINITY};
    for (uint j = stream; j < pc.past; j += STREAMS) {
        float score = stream_sum<L>(dot(q, LOAD4(k_cache[cache + j * hq]))) * pc.scale;
        a.add(score, LOAD4(v_cache[cache + j * hq]));
    }
    if (stream == pc.past % STREAMS) {
        a.add(stream_sum<L>(dot(q, k)) * pc.scale, v);
        k_cache[cache + pc.past * hq] =
            SCALAR4(STORE(k.x), STORE(k.y), STORE(k.z), STORE(k.w));
        v_cache[cache + pc.past * hq] = qkv[row + 2u * hq];
    }

    threadgroup float4 sh_acc[256];
    threadgroup float2 sh_top[STREAMS];
    sh_acc[tid] = a.acc;
    if (l == 0u) sh_top[stream] = float2(a.top, a.denom);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (stream != 0u) return;
    float top = -INFINITY;
    #pragma unroll
    for (uint i = 0u; i < STREAMS; i++) top = max(top, sh_top[i].x);
    float4 acc = float4(0.0f);
    float denom = 0.0f;
    #pragma unroll
    for (uint i = 0u; i < STREAMS; i++) {
        float p = exp(sh_top[i].x - top);
        acc += p * sh_acc[i * L + l];
        denom += p * sh_top[i].y;
    }
    acc /= denom;
    dst[(head / pc.h) * hq + at] = SCALAR4(STORE(acc.x), STORE(acc.y), STORE(acc.z), STORE(acc.w));
}

template [[host_name("qkv_sdpa_decode_d32")]] kernel decltype(qkv_sdpa_decode<32>) qkv_sdpa_decode<32>;
template [[host_name("qkv_sdpa_decode_d64")]] kernel decltype(qkv_sdpa_decode<64>) qkv_sdpa_decode<64>;
template [[host_name("qkv_sdpa_decode_d128")]] kernel decltype(qkv_sdpa_decode<128>) qkv_sdpa_decode<128>;
