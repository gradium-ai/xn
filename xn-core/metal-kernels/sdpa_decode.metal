// Fused single-query scaled dot-product attention (decode step).
//
// Operands stay in the KV cache's [B, pos, H, D] layout with D innermost and contiguous:
//   q:   [B, H, D]           (at q_off)
//   k:   [B, KV, H, D]       (at k_off, batch stride kv_batch_stride)
//   v:   [B, KV, H, D]       (at v_off, batch stride kv_batch_stride)
//   dst: [B, H, D]
//   mask (optional): [B_m, KV] (at mask_off, batch stride mask_batch_stride; 0 = shared)
//
// One threadgroup of 256 threads (8 simdgroups of 32 lanes) per (batch, head).
// - D == 64 fast path: each simdgroup splits into two 16-lane sub-groups (16 parallel
//   KV streams per head), holding Q and V accumulators purely in scalar registers
//   (zero dynamic array indexing / stack spills) with 4-element contiguous loads.
// - D == 128 fast path: 8 simdgroups (8 parallel KV streams), 4 elements per lane in
//   scalar registers.
// - Generic D <= 256 path: 4 simdgroups with fully unrolled static bounds so registers
//   never spill to thread-local memory.

struct SdpaDecodePc {
    uint q_off;
    uint k_off;
    uint v_off;
    uint mask_off;
    uint mask_batch_stride;
    uint has_mask;
    uint kv_batch_stride;
    uint h;
    uint d;
    uint kv;
    float scale;
};

kernel void sdpa_decode(
    device const SCALAR *q [[buffer(0)]],
    device const SCALAR *k [[buffer(1)]],
    device const SCALAR *v [[buffer(2)]],
    device const SCALAR *mask [[buffer(3)]],
    device SCALAR *dst [[buffer(4)]],
    constant SdpaDecodePc &pc [[buffer(5)]],
    uint bh_idx [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint bi = bh_idx / pc.h;
    uint hh = bh_idx % pc.h;
    uint hd = pc.h * pc.d;
    uint qo = pc.q_off + bi * hd + hh * pc.d;
    uint kb = pc.k_off + bi * pc.kv_batch_stride + hh * pc.d;
    uint vb = pc.v_off + bi * pc.kv_batch_stride + hh * pc.d;
    uint mb = pc.mask_off + bi * pc.mask_batch_stride;
    uint tid = (sg_id << 5) | lane;

    // Shared reduction workspace (1072 floats = 4.28 KB):
    //   D == 64:  16 streams x 64 dims  = 1024 floats
    //   D == 128:  8 streams x 128 dims = 1024 floats
    //   generic:   4 streams x 256 dims = 1024 floats
    threadgroup float sh_max[16];
    threadgroup float sh_denom[16];
    threadgroup float sh_w[16];
    threadgroup float sh_acc[1024];

    if (pc.d == 64u) {
        uint half_id = lane >> 4;
        uint sl = lane & 15u;
        uint g_id = (sg_id << 1) | half_id;
        uint base = sl << 2;

        float q0 = LOAD(q[qo + base]);
        float q1 = LOAD(q[qo + base + 1u]);
        float q2 = LOAD(q[qo + base + 2u]);
        float q3 = LOAD(q[qo + base + 3u]);

        float a0 = 0.0f;
        float a1 = 0.0f;
        float a2 = 0.0f;
        float a3 = 0.0f;
        float max_v = -INFINITY;
        float denom = 0.0f;

        for (uint j = g_id; j < pc.kv; j += 16u) {
            uint ko = kb + j * hd + base;
            float partial = fma(q0, LOAD(k[ko]),
                            fma(q1, LOAD(k[ko + 1u]),
                            fma(q2, LOAD(k[ko + 2u]),
                                q3 * LOAD(k[ko + 3u]))));
            partial += simd_shuffle_xor(partial, 8u);
            partial += simd_shuffle_xor(partial, 4u);
            partial += simd_shuffle_xor(partial, 2u);
            partial += simd_shuffle_xor(partial, 1u);

            float score = partial * pc.scale;
            if (pc.has_mask != 0u) {
                score += LOAD(mask[mb + j]);
            }
            if (score == -INFINITY) {
                continue;
            }
            if (score > max_v) {
                float c = exp(max_v - score);
                denom *= c;
                a0 *= c;
                a1 *= c;
                a2 *= c;
                a3 *= c;
                max_v = score;
            }
            float p = exp(score - max_v);
            denom += p;
            uint vo = vb + j * hd + base;
            a0 = fma(p, LOAD(v[vo]), a0);
            a1 = fma(p, LOAD(v[vo + 1u]), a1);
            a2 = fma(p, LOAD(v[vo + 2u]), a2);
            a3 = fma(p, LOAD(v[vo + 3u]), a3);
        }

        if (sl == 0u) {
            sh_max[g_id] = max_v;
            sh_denom[g_id] = denom;
        }
        uint acc_off = (g_id << 6) + base;
        sh_acc[acc_off]      = a0;
        sh_acc[acc_off + 1u] = a1;
        sh_acc[acc_off + 2u] = a2;
        sh_acc[acc_off + 3u] = a3;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg_id == 0u) {
            float m_val = lane < 16u ? sh_max[lane] : -INFINITY;
            float g_max = simd_max(m_val);
            float w = (lane < 16u && sh_denom[lane] > 0.0f) ? exp(m_val - g_max) : 0.0f;
            float d_val = lane < 16u ? sh_denom[lane] * w : 0.0f;
            float g_denom = simd_sum(d_val);
            if (lane < 16u) {
                sh_w[lane] = w / g_denom;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid < 64u) {
            float val = 0.0f;
            #pragma unroll
            for (uint g = 0u; g < 16u; g++) {
                val = fma(sh_acc[(g << 6) + tid], sh_w[g], val);
            }
            uint doff = bi * hd + hh * 64u;
            dst[doff + tid] = STORE(val);
        }
        return;
    }

    if (pc.d == 128u) {
        uint base = lane << 2;

        float q0 = LOAD(q[qo + base]);
        float q1 = LOAD(q[qo + base + 1u]);
        float q2 = LOAD(q[qo + base + 2u]);
        float q3 = LOAD(q[qo + base + 3u]);

        float a0 = 0.0f;
        float a1 = 0.0f;
        float a2 = 0.0f;
        float a3 = 0.0f;
        float max_v = -INFINITY;
        float denom = 0.0f;

        for (uint j = sg_id; j < pc.kv; j += 8u) {
            uint ko = kb + j * hd + base;
            float partial = fma(q0, LOAD(k[ko]),
                            fma(q1, LOAD(k[ko + 1u]),
                            fma(q2, LOAD(k[ko + 2u]),
                                q3 * LOAD(k[ko + 3u]))));
            float score = simd_sum(partial) * pc.scale;
            if (pc.has_mask != 0u) {
                score += LOAD(mask[mb + j]);
            }
            if (score == -INFINITY) {
                continue;
            }
            if (score > max_v) {
                float c = exp(max_v - score);
                denom *= c;
                a0 *= c;
                a1 *= c;
                a2 *= c;
                a3 *= c;
                max_v = score;
            }
            float p = exp(score - max_v);
            denom += p;
            uint vo = vb + j * hd + base;
            a0 = fma(p, LOAD(v[vo]), a0);
            a1 = fma(p, LOAD(v[vo + 1u]), a1);
            a2 = fma(p, LOAD(v[vo + 2u]), a2);
            a3 = fma(p, LOAD(v[vo + 3u]), a3);
        }

        if (lane == 0u) {
            sh_max[sg_id] = max_v;
            sh_denom[sg_id] = denom;
        }
        uint acc_off = (sg_id << 7) + base;
        sh_acc[acc_off]      = a0;
        sh_acc[acc_off + 1u] = a1;
        sh_acc[acc_off + 2u] = a2;
        sh_acc[acc_off + 3u] = a3;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg_id == 0u) {
            float m_val = lane < 8u ? sh_max[lane] : -INFINITY;
            float g_max = simd_max(m_val);
            float w = (lane < 8u && sh_denom[lane] > 0.0f) ? exp(m_val - g_max) : 0.0f;
            float d_val = lane < 8u ? sh_denom[lane] * w : 0.0f;
            float g_denom = simd_sum(d_val);
            if (lane < 8u) {
                sh_w[lane] = w / g_denom;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid < 128u) {
            float val = 0.0f;
            #pragma unroll
            for (uint g = 0u; g < 8u; g++) {
                val = fma(sh_acc[(g << 7) + tid], sh_w[g], val);
            }
            uint doff = bi * hd + hh * 128u;
            dst[doff + tid] = STORE(val);
        }
        return;
    }

    // Generic path for arbitrary d <= 256 using 4 simdgroups with static unrolling
    // (compile-time array indices keep q_reg and acc in registers).
    if (sg_id < 4u) {
        float q_reg[8];
        float acc[8];
        #pragma unroll
        for (uint r = 0u; r < 8u; r++) {
            uint idx = lane + r * 32u;
            q_reg[r] = idx < pc.d ? LOAD(q[qo + idx]) : 0.0f;
            acc[r] = 0.0f;
        }

        float max_v = -INFINITY;
        float denom = 0.0f;

        for (uint j = sg_id; j < pc.kv; j += 4u) {
            uint ko = kb + j * hd;
            float partial = 0.0f;
            #pragma unroll
            for (uint r = 0u; r < 8u; r++) {
                uint idx = lane + r * 32u;
                if (idx < pc.d) {
                    partial = fma(q_reg[r], LOAD(k[ko + idx]), partial);
                }
            }
            float score = simd_sum(partial) * pc.scale;
            if (pc.has_mask != 0u) {
                score += LOAD(mask[mb + j]);
            }
            if (score == -INFINITY) {
                continue;
            }
            if (score > max_v) {
                float c = exp(max_v - score);
                denom *= c;
                #pragma unroll
                for (uint r = 0u; r < 8u; r++) {
                    acc[r] *= c;
                }
                max_v = score;
            }
            float p = exp(score - max_v);
            denom += p;
            uint vo = vb + j * hd;
            #pragma unroll
            for (uint r = 0u; r < 8u; r++) {
                uint idx = lane + r * 32u;
                if (idx < pc.d) {
                    acc[r] = fma(p, LOAD(v[vo + idx]), acc[r]);
                }
            }
        }

        if (lane == 0u) {
            sh_max[sg_id] = max_v;
            sh_denom[sg_id] = denom;
        }
        uint base_off = sg_id << 8;
        #pragma unroll
        for (uint r = 0u; r < 8u; r++) {
            uint idx = lane + r * 32u;
            if (idx < pc.d) {
                sh_acc[base_off + idx] = acc[r];
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_id == 0u) {
        float m_val = lane < 4u ? sh_max[lane] : -INFINITY;
        float g_max = simd_max(m_val);
        float w = (lane < 4u && sh_denom[lane] > 0.0f) ? exp(m_val - g_max) : 0.0f;
        float d_val = lane < 4u ? sh_denom[lane] * w : 0.0f;
        float g_denom = simd_sum(d_val);
        if (lane < 4u) {
            sh_w[lane] = w / g_denom;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < pc.d) {
        float val = sh_acc[tid] * sh_w[0]
                  + sh_acc[256u + tid] * sh_w[1]
                  + sh_acc[512u + tid] * sh_w[2]
                  + sh_acc[768u + tid] * sh_w[3];
        uint doff = bi * hd + hh * pc.d;
        dst[doff + tid] = STORE(val);
    }
}
