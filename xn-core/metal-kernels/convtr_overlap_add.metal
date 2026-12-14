// Fused streaming ConvTranspose1d finalize:
//   y:            [batch, channels, out_len + pt]
//   prev_partial: [batch, channels, pt]
//   bias:         [channels] (dummy buffer when has_bias == 0)
// Outputs (requires pt <= out_len):
//   out[row, i]         = y[row, i] + (i < pt ? prev_partial[row, i] : 0) + (has_bias ? bias[ch] : 0)
//   new_partial[row, i] = y[row, out_len + i]  for i < pt

struct ConvTrOverlapAddPc {
    uint total;
    uint channels;
    uint out_len;
    uint pt;
    uint has_bias;
};

kernel void convtr_overlap_add(
    device const SCALAR *y [[buffer(0)]],
    device const SCALAR *prev_partial [[buffer(1)]],
    device const SCALAR *bias [[buffer(2)]],
    device SCALAR *out [[buffer(3)]],
    device SCALAR *new_partial [[buffer(4)]],
    constant ConvTrOverlapAddPc &pc [[buffer(5)]],
    uint idx [[thread_position_in_grid]]
) {
    if (idx >= pc.total) return;

    uint row = idx / pc.out_len;
    uint i = idx % pc.out_len;
    uint y_len = pc.out_len + pc.pt;
    uint y_row = row * y_len;

    float val = LOAD(y[y_row + i]);
    if (i < pc.pt) {
        uint p_idx = row * pc.pt + i;
        val += LOAD(prev_partial[p_idx]);
        new_partial[p_idx] = y[y_row + pc.out_len + i];
    }
    if (pc.has_bias != 0u) {
        val += LOAD(bias[row % pc.channels]);
    }
    out[idx] = STORE(val);
}
