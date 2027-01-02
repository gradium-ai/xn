use crate::Result;
use crate::{BinaryOp, UnaryOp};

/// `Send + Sync` on native; no bound in a browser.
///
/// WebGPU objects in a browser belong to the JS context that created them and are
/// neither `Send` nor `Sync` -- wgpu models that faithfully, wrapping them in
/// `RefCell` and raw pointers. Requiring those bounds unconditionally makes a
/// wasm build of any GPU backend impossible. A browser build is single-threaded,
/// so dropping them there costs nothing, and native keeps them exactly as before.
#[cfg(not(target_arch = "wasm32"))]
pub trait ThreadSafe: Send + Sync {}
#[cfg(not(target_arch = "wasm32"))]
impl<T: Send + Sync + ?Sized> ThreadSafe for T {}
#[cfg(target_arch = "wasm32")]
pub trait ThreadSafe {}
#[cfg(target_arch = "wasm32")]
impl<T: ?Sized> ThreadSafe for T {}

/// Waits for a copy to the host queued by [`Backend::start_read`] and returns it.
pub type Read<T> = Box<dyn FnOnce() -> Result<Vec<T>> + Send>;

pub trait Backend: Sized + Clone + 'static + ThreadSafe + std::fmt::Debug {
    type Storage<T: crate::WithDType>: Sized + ThreadSafe + 'static;

    fn name(&self) -> String;
    fn synchronize(&self) -> Result<()>;

    /// Whether this backend executes commands asynchronously on a separate device queue.
    fn is_async(&self) -> bool {
        false
    }

    /// Submit any recorded, uncommitted commands to the device queue without waiting for completion.
    fn flush_async(&self) {}

    fn storage_len<T: crate::WithDType>(storage: &Self::Storage<T>) -> usize;

    fn storage_is_empty<T: crate::WithDType>(storage: &Self::Storage<T>) -> bool {
        Self::storage_len::<T>(storage) == 0
    }

    /// # Safety
    /// This function allocates an unitialized block of memory. It is the responsibility of the
    /// caller to set the memory before using or returning the block.
    unsafe fn alloc_uninit<T: crate::WithDType>(len: usize, dev: &Self)
    -> Result<Self::Storage<T>>;

    // TODO(laurent): Add a from_slice variant.
    fn from_vec<T: crate::WithDType>(v: Vec<T>, dev: &Self) -> Result<Self::Storage<T>>;

    fn cst<T: crate::WithDType>(v: T, len: usize, dev: &Self) -> Result<Self::Storage<T>> {
        let mut res = unsafe { Self::alloc_uninit(len, dev)? };
        Self::fill(&mut res, v, len)?;
        Ok(res)
    }

    fn fill<T: crate::WithDType>(dst: &mut Self::Storage<T>, elem: T, len: usize) -> Result<()>;

    fn rand_uniform(dst: &mut Self::Storage<f32>, len: usize, lo: f32, up: f32) -> Result<()>;

    fn randn(dst: &mut Self::Storage<f32>, len: usize, mean: f32, std: f32) -> Result<()>;

    fn copy<T: crate::WithDType>(
        dst: &mut Self::Storage<T>,
        src: &Self::Storage<T>,
        len: usize,
    ) -> Result<()>;

    fn to_dtype<T: crate::WithDType, U: crate::WithDType>(
        dst: &mut Self::Storage<U>,
        src: &Self::Storage<T>,
        len: usize,
    ) -> Result<()>;

    fn data<T: crate::WithDType>(
        src: &Self::Storage<T>,
        len: usize,
    ) -> Result<std::borrow::Cow<'_, [T]>>;

    /// Queue a copy of the first `len` values to the host, for the returned closure to wait for,
    /// so work queued in the meantime does not delay it. `None` when the backend has no such
    /// copy, and [`Backend::data`] is the way.
    fn start_read<T: crate::WithDType>(
        _src: &Self::Storage<T>,
        _len: usize,
    ) -> Result<Option<Read<T>>> {
        Ok(None)
    }

    fn inplace_unary<T: crate::WithDTypeF>(
        dst: &mut Self::Storage<T>,
        len: usize,
        op: UnaryOp,
    ) -> Result<()>;

    fn bin_assign<T: crate::WithDType>(
        dst: &mut Self::Storage<T>,
        s: &Self::Storage<T>,
        len: usize,
        op: BinaryOp,
    ) -> Result<()>;

    fn unary<T: crate::WithDTypeF>(
        dst: &mut Self::Storage<T>,
        src: &Self::Storage<T>,
        len: usize,
        op: UnaryOp,
    ) -> Result<()>;

    fn binary<T: crate::WithDType>(
        dst: &mut Self::Storage<T>,
        lhs: &Self::Storage<T>,
        rhs: &Self::Storage<T>,
        len: usize,
        op: BinaryOp,
    ) -> Result<()>;

    fn scale_add<T: crate::WithDType>(
        dst: &mut Self::Storage<T>,
        src: &Self::Storage<T>,
        scale: T,
        add: T,
        len: usize,
    ) -> Result<()>;

    fn transpose<T: crate::WithDType>(
        dst: &mut Self::Storage<T>,
        s: &Self::Storage<T>,
        dim1: usize,
        dim2: usize,
        dims: &[usize],
    ) -> Result<()>;

    #[allow(clippy::too_many_arguments)]
    fn copy2d<T: crate::WithDType>(
        dst: &mut Self::Storage<T>,
        src: &Self::Storage<T>,
        d1: usize,
        d2: usize,
        dst_s: usize,
        src_s: usize,
        dst_o: usize,
        src_o: usize,
    ) -> Result<()>;

    #[allow(clippy::too_many_arguments)]
    fn rope<T: crate::WithDTypeF>(
        dst: &mut Self::Storage<T>,
        src: &Self::Storage<T>,
        cos: &Self::Storage<T>,
        sin: &Self::Storage<T>,
        b: usize,
        h: usize,
        t: usize,
        d: usize,
        pos: usize,
        unbatched_rope: bool,
    ) -> Result<()>;

    #[allow(clippy::too_many_arguments)]
    fn rope_i<T: crate::WithDTypeF>(
        dst: &mut Self::Storage<T>,
        src: &Self::Storage<T>,
        cos: &Self::Storage<T>,
        sin: &Self::Storage<T>,
        b: usize,
        h: usize,
        t: usize,
        d: usize,
        pos: usize,
        unbatched_rope: bool,
    ) -> Result<()>;

    #[allow(clippy::too_many_arguments)]
    fn gemm<T: crate::WithDType>(
        dst: &mut Self::Storage<T>,
        lhs: (&Self::Storage<T>, usize),
        rhs: (&Self::Storage<T>, usize),
        m: usize,
        n: usize,
        k: usize,
        lhs_b: usize,
        lhs_b_stride: usize,
        rhs_b_stride: usize,
        dst_strides: (usize, usize),
        lhs_strides: (usize, usize),
        rhs_strides: (usize, usize),
    ) -> Result<()>;

    /// Optional fused GEMM + 1D column bias (`dst[..., i, j] = (lhs @ rhs)[..., i, j] + bias[j]`).
    /// Returns `Ok(true)` when handled in one pass; `Ok(false)` falls back to `gemm` + `broadcast_add`.
    #[allow(clippy::too_many_arguments)]
    fn gemm_bias<T: crate::WithDType>(
        _dst: &mut Self::Storage<T>,
        _lhs: (&Self::Storage<T>, usize),
        _rhs: (&Self::Storage<T>, usize),
        _bias: &Self::Storage<T>,
        _m: usize,
        _n: usize,
        _k: usize,
        _lhs_b: usize,
        _lhs_b_stride: usize,
        _rhs_b_stride: usize,
        _dst_strides: (usize, usize),
        _lhs_strides: (usize, usize),
        _rhs_strides: (usize, usize),
    ) -> Result<bool> {
        Ok(false)
    }

    fn index_select<T: crate::WithDType>(
        dst: &mut Self::Storage<T>,
        src: &Self::Storage<T>,
        ids: &Self::Storage<i64>,
        num_ids: usize,
        dim: usize,
        dims: &[usize],
    ) -> Result<()>;

    fn apply_causality_mask<T: crate::WithDTypeF>(
        dst: &mut Self::Storage<T>,
        bh: usize,
        t1: usize,
        t2: usize,
        offset: usize,
    ) -> Result<()>;

    fn softmax<T: crate::WithDTypeF>(
        dst: &mut Self::Storage<T>,
        src: &Self::Storage<T>,
        dim_m1: usize,
        d: usize,
    ) -> Result<()>;

    fn rms_norm<T: crate::WithDTypeF>(
        dst: &mut Self::Storage<T>,
        src: &Self::Storage<T>,
        alpha: &Self::Storage<T>,
        dim_m1: usize,
        d: usize,
        eps: f32,
    ) -> Result<()>;

    /// Layer normalization.
    /// Normalizes over the last dimension using mean and variance.
    /// When `remove_mean` is true: y = (x - mean) / sqrt(variance + eps) * weight + bias
    /// When `remove_mean` is false: y = x / sqrt(variance + eps) * weight + bias
    /// The mean is always used when computing the variance.
    #[allow(clippy::too_many_arguments)]
    fn layer_norm<T: crate::WithDTypeF>(
        dst: &mut Self::Storage<T>,
        src: &Self::Storage<T>,
        weight: &Self::Storage<T>,
        bias: &Self::Storage<T>,
        dim_m1: usize,
        d: usize,
        eps: f32,
        remove_mean: bool,
    ) -> Result<()>;

    /// Reduce max along a dimension.
    /// dst has shape with the reduced dimension removed.
    /// dim_size is the size of the dimension being reduced.
    /// outer_size is the product of dimensions before the reduced dim.
    /// inner_size is the product of dimensions after the reduced dim.
    fn reduce_max<T: crate::WithDTypeF>(
        dst: &mut Self::Storage<T>,
        src: &Self::Storage<T>,
        dim_size: usize,
        outer_size: usize,
        inner_size: usize,
    ) -> Result<()>;

    /// Reduce min along a dimension.
    fn reduce_min<T: crate::WithDTypeF>(
        dst: &mut Self::Storage<T>,
        src: &Self::Storage<T>,
        dim_size: usize,
        outer_size: usize,
        inner_size: usize,
    ) -> Result<()>;

    /// Reduce argmin along a dimension.
    /// Returns i64 indices.
    fn reduce_argmin<T: crate::WithDTypeF>(
        dst: &mut Self::Storage<i64>,
        src: &Self::Storage<T>,
        dim_size: usize,
        outer_size: usize,
        inner_size: usize,
    ) -> Result<()>;

    /// Reduce argmax along a dimension.
    /// Returns i64 indices.
    fn reduce_argmax<T: crate::WithDTypeF>(
        dst: &mut Self::Storage<i64>,
        src: &Self::Storage<T>,
        dim_size: usize,
        outer_size: usize,
        inner_size: usize,
    ) -> Result<()>;

    /// Reduce sum along a dimension.
    fn reduce_sum<T: crate::WithDTypeF>(
        dst: &mut Self::Storage<T>,
        src: &Self::Storage<T>,
        dim_size: usize,
        outer_size: usize,
        inner_size: usize,
    ) -> Result<()>;

    /// Scatter set operation.
    /// For each element position in src/ids (which share the same shape `src_dims`):
    ///   dst[..., ids[pos], ...] = src[pos]
    /// where the ids value replaces the coordinate at dimension `dim`.
    /// Copy from strided source to contiguous destination.
    /// `src_offset` is the starting offset in the source storage.
    /// `dims` is the shape, `src_strides` are the strides of the source layout.
    fn copy_strided<T: crate::WithDType>(
        dst: &mut Self::Storage<T>,
        src: &Self::Storage<T>,
        src_offset: usize,
        dims: &[usize],
        src_strides: &[usize],
    ) -> Result<()>;

    fn scatter_set<T: crate::WithDType>(
        dst: &mut Self::Storage<T>,
        src: &Self::Storage<T>,
        ids: &Self::Storage<i64>,
        dim: usize,
        dst_dims: &[usize],
        src_dims: &[usize],
    ) -> Result<()>;

    /// Broadcast binary operation
    /// lhs_strides and rhs_strides have 0 for broadcast dimensions.
    fn broadcast_binary<T: crate::WithDType>(
        dst: &mut Self::Storage<T>,
        lhs: &Self::Storage<T>,
        rhs: &Self::Storage<T>,
        dst_shape: &[usize],
        lhs_strides: &[usize],
        rhs_strides: &[usize],
        op: BinaryOp,
    ) -> Result<()>;

    /// 1D convolution.
    /// src: (batch, in_channels, length)
    /// kernel: (out_channels, in_channels/groups, kernel_size)
    /// dst: (batch, out_channels, out_length)
    #[allow(clippy::too_many_arguments)]
    fn conv1d<T: crate::WithDTypeF>(
        dst: &mut Self::Storage<T>,
        src: &Self::Storage<T>,
        kernel: &Self::Storage<T>,
        batch: usize,
        in_channels: usize,
        out_channels: usize,
        length: usize,
        out_length: usize,
        kernel_size: usize,
        stride: usize,
        padding: usize,
        dilation: usize,
        groups: usize,
    ) -> Result<()>;

    /// 1D transposed convolution.
    /// src: (batch, in_channels, length)
    /// kernel: (in_channels, out_channels/groups, kernel_size)
    /// dst: (batch, out_channels, out_length)
    #[allow(clippy::too_many_arguments)]
    fn conv_transpose1d<T: crate::WithDTypeF>(
        dst: &mut Self::Storage<T>,
        src: &Self::Storage<T>,
        kernel: &Self::Storage<T>,
        batch: usize,
        in_channels: usize,
        out_channels: usize,
        length: usize,
        out_length: usize,
        kernel_size: usize,
        stride: usize,
        padding: usize,
        output_padding: usize,
        groups: usize,
    ) -> Result<()>;

    /// Optional in-place bias add for 1D convolutions: adds `bias[c]` to `dst[b, c, l]`
    /// for `dst` shaped `[batch, channels, length]`. Returns `Ok(true)` if applied in-place,
    /// or `Ok(false)` to let callers fall back to `broadcast_add`.
    fn add_bias_1d_inplace<T: crate::WithDTypeF>(
        _dst: &mut Self::Storage<T>,
        _bias: &Self::Storage<T>,
        _batch: usize,
        _channels: usize,
        _length: usize,
    ) -> Result<bool> {
        Ok(false)
    }

    /// Whether this backend implements [`Backend::sdpa_decode`]. When false, callers compose
    /// the operation from transpose/matmul/softmax instead.
    const FUSED_SDPA_DECODE: bool = false;

    /// Largest head dim [`Backend::sdpa_decode`] accepts. Callers fall back to the composed
    /// form above it, so a backend may cap this at whatever its kernel is sized for.
    const SDPA_MAX_HEAD_DIM: usize = 0;

    /// Fused scaled-dot-product attention for a single query position, i.e. one step of
    /// autoregressive decode.
    ///
    /// Operands keep the `(batch, pos, head, dim)` layout the attention cache is written in,
    /// with `dim` innermost and contiguous, so no transposes are needed:
    ///   `q[q_off + bi * h * d + hh * d + i]`
    ///   `k[k_off + bi * kv_batch_stride + j * h * d + hh * d + i]` (same for `v`)
    /// `dst` is contiguous `(b, h * d)`.
    ///
    /// `mask`, when given, is `(storage, offset, batch stride)`: `kv` contiguous additive
    /// terms per batch entry (`0` to keep a position, `-inf` to drop it), applied to every
    /// head, with entry `bi` reading `mask[offset + bi * batch_stride + j]`. A batch stride of
    /// `0` shares one row of terms across the batch; `kv` gives every entry its own row, which
    /// is how a batch of sequences padded to a common length hides each one's padding.
    ///
    /// Fusing matters here because the composed form is a batch of `h` tiny matmuls per
    /// projection plus a separate softmax pass, which is dominated by per-call overhead rather
    /// than arithmetic.
    #[allow(clippy::too_many_arguments)]
    fn sdpa_decode<T: crate::WithDTypeF>(
        _dst: &mut Self::Storage<T>,
        _q: (&Self::Storage<T>, usize),
        _k: (&Self::Storage<T>, usize),
        _v: (&Self::Storage<T>, usize),
        _mask: Option<(&Self::Storage<T>, usize, usize)>,
        _kv_batch_stride: usize,
        _b: usize,
        _h: usize,
        _d: usize,
        _kv: usize,
        _scale: f32,
    ) -> Result<()> {
        crate::bail!("sdpa_decode is not implemented for this backend")
    }

    /// Optional fused LayerNorm + adaLN modulate:
    /// `dst[r, c] = (ln(src[r])[c] * weight[c] + bias[c]) * (1 + ada[r * ada_stride + cols + c]) + ada[r * ada_stride + c]`.
    #[allow(clippy::too_many_arguments)]
    fn layer_norm_modulate<T: crate::WithDTypeF>(
        _dst: &mut Self::Storage<T>,
        _src: &Self::Storage<T>,
        _weight: &Self::Storage<T>,
        _bias: &Self::Storage<T>,
        _ada: &Self::Storage<T>,
        _rows: usize,
        _cols: usize,
        _ada_stride: usize,
        _eps: f32,
    ) -> Result<bool> {
        Ok(false)
    }

    /// Optional fused adaLN gated residual:
    /// `dst[r, c] = x[r, c] + h[r, c] * ada[r * ada_stride + gate_offset + c]`.
    #[allow(clippy::too_many_arguments)]
    fn gated_residual<T: crate::WithDTypeF>(
        _dst: &mut Self::Storage<T>,
        _x: &Self::Storage<T>,
        _h: &Self::Storage<T>,
        _ada: &Self::Storage<T>,
        _rows: usize,
        _cols: usize,
        _ada_stride: usize,
        _gate_offset: usize,
    ) -> Result<bool> {
        Ok(false)
    }

    /// Optional `m` rows through a dense `[n, k]` weight, fused with the operations around the
    /// product: see [`GemvAround`]. `x` and `dst` are contiguous, `m * k` and `m * n`.
    fn gemv_around<T: crate::WithDTypeF>(
        _dst: &mut Self::Storage<T>,
        _x: &Self::Storage<T>,
        _weight: &Self::Storage<T>,
        _around: &GemvAround<'_, Self::Storage<T>>,
        _m: usize,
        _n: usize,
        _k: usize,
    ) -> Result<bool> {
        Ok(false)
    }

    /// Optional fused packed-QKV split + interleaved RoPE on Q and K + direct KV-cache write.
    /// `qkv` is `[b, t, 3 * h * d]`, `cos`/`sin` are `[t, d / 2]`.
    /// When `bhtd == false`: `q_out` is `[b, t, h, d]`, caches are `[b, cache_cap, h, d]`.
    /// When `bhtd == true`:  `q_out` is `[b, h, t, d]`, caches are `[b, h, cache_cap, d]`.
    #[allow(clippy::too_many_arguments)]
    fn qkv_rope_cache<T: crate::WithDTypeF>(
        _q_out: &mut Self::Storage<T>,
        _k_cache: &mut Self::Storage<T>,
        _v_cache: &mut Self::Storage<T>,
        _qkv: &Self::Storage<T>,
        _cos: &Self::Storage<T>,
        _sin: &Self::Storage<T>,
        _b: usize,
        _t: usize,
        _h: usize,
        _d: usize,
        _cache_cap: usize,
        _offset: usize,
        _bhtd: bool,
    ) -> Result<bool> {
        Ok(false)
    }

    /// Optional causal attention of `t` queries at the end of `kv` positions, each over the last
    /// `context` positions up to and including its own.
    ///   `q[((bi * h + hh) * t + j) * d + i]`
    ///   `k[k_off + bi * strides.0 + hh * strides.1 + j * d + i]` (same for `v`)
    /// `dst` is contiguous `(b, t, h * d)`.
    #[allow(clippy::too_many_arguments)]
    fn sdpa_window<T: crate::WithDTypeF>(
        _dst: &mut Self::Storage<T>,
        _q: &Self::Storage<T>,
        _k: (&Self::Storage<T>, usize),
        _v: (&Self::Storage<T>, usize),
        _strides: (usize, usize),
        _b: usize,
        _h: usize,
        _t: usize,
        _d: usize,
        _kv: usize,
        _context: usize,
        _scale: f32,
    ) -> Result<bool> {
        Ok(false)
    }

    /// Optional [`Backend::qkv_rope_cache`] for one position (`t == 1`, `bhtd == false`) fused
    /// with [`Backend::sdpa_decode`] over the `past` positions before it and itself. `dst` is
    /// `[b, h * d]`.
    #[allow(clippy::too_many_arguments)]
    fn qkv_sdpa_decode<T: crate::WithDTypeF>(
        _dst: &mut Self::Storage<T>,
        _k_cache: &mut Self::Storage<T>,
        _v_cache: &mut Self::Storage<T>,
        _qkv: &Self::Storage<T>,
        _cos: &Self::Storage<T>,
        _sin: &Self::Storage<T>,
        _b: usize,
        _h: usize,
        _d: usize,
        _cache_cap: usize,
        _past: usize,
        _scale: f32,
    ) -> Result<bool> {
        Ok(false)
    }

    /// [`Backend::qkv_sdpa_decode`] with `past`, one value, on the device: nothing about the
    /// launch depends on the position, so a recorded one can be replayed at another.
    #[allow(clippy::too_many_arguments)]
    fn qkv_sdpa_decode_at<T: crate::WithDTypeF>(
        _dst: &mut Self::Storage<T>,
        _k_cache: &mut Self::Storage<T>,
        _v_cache: &mut Self::Storage<T>,
        _qkv: &Self::Storage<T>,
        _cos: &Self::Storage<T>,
        _sin: &Self::Storage<T>,
        _past: &Self::Storage<i64>,
        _b: usize,
        _h: usize,
        _d: usize,
        _cache_cap: usize,
        _scale: f32,
    ) -> Result<bool> {
        Ok(false)
    }

    /// Optional fused streaming ConvTranspose1d finalize (`pt <= out_len`):
    /// `out[row, i] = y[row, i] + (i < pt ? prev_partial[row, i] : 0) + (bias ? bias[ch] : 0)`
    /// `new_partial[row, i] = y[row, out_len + i]` for `i < pt`.
    #[allow(clippy::too_many_arguments)]
    fn conv_transpose1d_overlap_add<T: crate::WithDTypeF>(
        _out: &mut Self::Storage<T>,
        _new_partial: &mut Self::Storage<T>,
        _y: &Self::Storage<T>,
        _prev_partial: &Self::Storage<T>,
        _bias: Option<&Self::Storage<T>>,
        _batch: usize,
        _channels: usize,
        _out_len: usize,
        _pt: usize,
    ) -> Result<bool> {
        Ok(false)
    }
}

/// The operations around the product of [`Backend::gemv_around`]:
/// `residual + gate * activation(weight * modulate(norm(x)) + bias)`, each part optional.
pub struct GemvAround<'a, S> {
    /// LayerNorm of the input: `(weight, bias, eps)`.
    pub norm: Option<(&'a S, &'a S, f32)>,
    /// `x * (1 + ada[r * ada_stride + k + c]) + ada[r * ada_stride + c]`, after the norm.
    pub modulate: Option<&'a S>,
    pub bias: Option<&'a S>,
    pub activation: Option<UnaryOp>,
    /// Added to the output, laid out as it is.
    pub residual: Option<&'a S>,
    /// `(ada, offset)`: the output is scaled by `ada[r * ada_stride + offset + c]` before
    /// `residual` is added.
    pub gate: Option<(&'a S, usize)>,
    /// 0 when one row of `ada` serves them all.
    pub ada_stride: usize,
}
