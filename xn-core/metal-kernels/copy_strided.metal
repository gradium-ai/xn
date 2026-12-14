// Copy from a strided source to a contiguous destination, with inline push-constant metadata
// (zero scratch buffer allocation). Dimensions are collapsed on the host (<= 8).

struct CopyStridedPc {
    uint numel;
    uint num_dims;
    uint src_offset;
    uint dims[8];
    uint src_strides[8];
};

kernel void copy_strided(
    device const SCALAR *src [[buffer(0)]],
    device SCALAR *dst [[buffer(1)]],
    constant CopyStridedPc &pc [[buffer(2)]],
    uint idx [[thread_position_in_grid]]
) {
    if (idx >= pc.numel) return;
    uint nd = pc.num_dims;
    uint si = 0u;
    if (nd == 1u) {
        si = idx * pc.src_strides[0];
    } else if (nd == 2u) {
        uint d1 = pc.dims[1];
        uint c1 = idx % d1;
        uint c0 = idx / d1;
        si = c0 * pc.src_strides[0] + c1 * pc.src_strides[1];
    } else if (nd == 3u) {
        uint d2 = pc.dims[2];
        uint c2 = idx % d2;
        uint tmp = idx / d2;
        uint d1 = pc.dims[1];
        uint c1 = tmp % d1;
        uint c0 = tmp / d1;
        si = c0 * pc.src_strides[0] + c1 * pc.src_strides[1] + c2 * pc.src_strides[2];
    } else if (nd > 3u) {
        uint rem = idx;
        for (uint d = 0u; d < nd; d++) {
            uint di = nd - 1u - d;
            uint dimv = pc.dims[di];
            si += (rem % dimv) * pc.src_strides[di];
            rem /= dimv;
        }
    }
    dst[idx] = src[pc.src_offset + si];
}
