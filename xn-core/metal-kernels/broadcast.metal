// General strided broadcast binary op with inline push-constant metadata (zero scratch buffer).
// Dimensions should be collapsed on the host before dispatch so `num_dims` is minimal (<= 8).

struct BroadcastPc {
    uint numel;
    uint num_dims;
    uint op;
    uint dims[8];
    uint lhs_strides[8];
    uint rhs_strides[8];
};

kernel void broadcast(
    device const SCALAR *lhs [[buffer(0)]],
    device const SCALAR *rhs [[buffer(1)]],
    device SCALAR *dst [[buffer(2)]],
    constant BroadcastPc &pc [[buffer(3)]],
    uint idx [[thread_position_in_grid]]
) {
    if (idx >= pc.numel) return;
    uint li = 0u;
    uint ri = 0u;
    uint nd = pc.num_dims;
    if (nd == 1u) {
        li = idx * pc.lhs_strides[0];
        ri = idx * pc.rhs_strides[0];
    } else if (nd == 2u) {
        uint d1 = pc.dims[1];
        uint c1 = idx % d1;
        uint c0 = idx / d1;
        li = c0 * pc.lhs_strides[0] + c1 * pc.lhs_strides[1];
        ri = c0 * pc.rhs_strides[0] + c1 * pc.rhs_strides[1];
    } else if (nd > 2u) {
        uint rem = idx;
        for (uint d = 0u; d < nd; d++) {
            uint di = nd - 1u - d;
            uint dimv = pc.dims[di];
            uint coord = rem % dimv;
            rem /= dimv;
            li += coord * pc.lhs_strides[di];
            ri += coord * pc.rhs_strides[di];
        }
    }
    ACC a = LOAD(lhs[li]);
    ACC b = LOAD(rhs[ri]);
    ACC r;
    switch (pc.op) {
        case 0u: r = a + b; break;
        case 1u: r = a - b; break;
        case 2u: r = a * b; break;
        case 3u: r = a / b; break;
        case 4u: r = max(a, b); break;
        case 5u: r = min(a, b); break;
        default: r = a;
    }
    dst[idx] = STORE(r);
}
