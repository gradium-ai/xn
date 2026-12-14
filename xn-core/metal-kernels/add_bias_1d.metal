// In-place 1D convolution bias addition: dst[b, c, l] += bias[c]
// for dst shaped [batch, channels, length].

struct AddBias1dPc {
    uint numel;
    uint channels;
    uint length;
};

kernel void add_bias_1d(
    device SCALAR *dst [[buffer(0)]],
    device const SCALAR *bias [[buffer(1)]],
    constant AddBias1dPc &pc [[buffer(2)]],
    uint idx [[thread_position_in_grid]]
) {
    if (idx >= pc.numel) return;
    uint c = (idx / pc.length) % pc.channels;
    dst[idx] = STORE(LOAD(dst[idx]) + LOAD(bias[c]));
}
