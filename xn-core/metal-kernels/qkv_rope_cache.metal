// Fused packed-QKV split + interleaved RoPE on Q and K + direct KV-cache write.
//
// Input:
//   qkv:     [b, t, 3 * h * d]
//   cos/sin: [t, d / 2] (row ti holds the rotation for query position offset + ti)
// Outputs:
//   bhtd == 0: q_out [b, t, h, d], k_cache/v_cache [b, cache_cap, h, d]
//   bhtd != 0: q_out [b, h, t, d], k_cache/v_cache [b, h, cache_cap, d]

struct QkvRopeCachePc {
    uint total_pairs;
    uint t;
    uint h;
    uint d;
    uint cache_cap;
    uint offset;
    uint bhtd;
};

kernel void qkv_rope_cache(
    device const SCALAR *qkv [[buffer(0)]],
    device const SCALAR *cosb [[buffer(1)]],
    device const SCALAR *sinb [[buffer(2)]],
    device SCALAR *q_out [[buffer(3)]],
    device SCALAR *k_cache [[buffer(4)]],
    device SCALAR *v_cache [[buffer(5)]],
    constant QkvRopeCachePc &pc [[buffer(6)]],
    uint idx [[thread_position_in_grid]]
) {
    if (idx >= pc.total_pairs) return;

    uint half_d = pc.d >> 1;
    uint p = idx % half_d;
    uint tmp = idx / half_d;
    uint hi = tmp % pc.h;
    tmp /= pc.h;
    uint ti = tmp % pc.t;
    uint bi = tmp / pc.t;

    uint hd = pc.h * pc.d;
    uint qkv_base = (bi * pc.t + ti) * (3u * hd) + hi * pc.d + (p << 1);

    uint cs_idx = ti * half_d + p;
    float c = LOAD(cosb[cs_idx]);
    float s = LOAD(sinb[cs_idx]);

    float qa = LOAD(qkv[qkv_base]);
    float qb = LOAD(qkv[qkv_base + 1u]);
    float ka = LOAD(qkv[qkv_base + hd]);
    float kb = LOAD(qkv[qkv_base + hd + 1u]);
    SCALAR va = qkv[qkv_base + 2u * hd];
    SCALAR vb = qkv[qkv_base + 2u * hd + 1u];

    uint q_off;
    uint kv_off;
    if (pc.bhtd == 0u) {
        q_off = ((bi * pc.t + ti) * pc.h + hi) * pc.d + (p << 1);
        kv_off = ((bi * pc.cache_cap + (pc.offset + ti)) * pc.h + hi) * pc.d + (p << 1);
    } else {
        q_off = ((bi * pc.h + hi) * pc.t + ti) * pc.d + (p << 1);
        kv_off = ((bi * pc.h + hi) * pc.cache_cap + (pc.offset + ti)) * pc.d + (p << 1);
    }

    q_out[q_off]          = STORE(qa * c - qb * s);
    q_out[q_off + 1u]     = STORE(qa * s + qb * c);
    k_cache[kv_off]       = STORE(ka * c - kb * s);
    k_cache[kv_off + 1u]  = STORE(ka * s + kb * c);
    v_cache[kv_off]       = va;
    v_cache[kv_off + 1u]  = vb;
}
