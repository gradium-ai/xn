// A q8_0 weight as a dense one: `dst[i] = scales[i / 32] * quants[i]`.

kernel void dequant_q8(
    device const char *quants [[buffer(0)]],
    device const half *scales [[buffer(1)]],
    device SCALAR *dst [[buffer(2)]],
    constant uint &n [[buffer(3)]],
    uint i [[thread_position_in_grid]]
) {
    if (i < n) dst[i] = STORE(float(scales[i / 32u]) * float(quants[i]));
}
