// Fused adaLN gated residual:
//   dst[r, c] = x[r, c] + h[r, c] * ada[r * ada_stride + gate_offset + c]

struct GatedResidualPc {
    uint total;
    uint cols;
    uint ada_stride;
    uint gate_offset;
};

kernel void gated_residual(
    device const SCALAR *x [[buffer(0)]],
    device const SCALAR *h [[buffer(1)]],
    device const SCALAR *ada [[buffer(2)]],
    device SCALAR *dst [[buffer(3)]],
    constant GatedResidualPc &pc [[buffer(4)]],
    uint idx [[thread_position_in_grid]]
) {
    if (idx >= pc.total) return;
    uint r = idx / pc.cols;
    uint c = idx % pc.cols;
    float gate = LOAD(ada[r * pc.ada_stride + pc.gate_offset + c]);
    float prod = LOAD(STORE(gate * LOAD(h[idx])));
    dst[idx] = STORE(prod + LOAD(x[idx]));
}
