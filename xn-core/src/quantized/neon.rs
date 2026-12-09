use super::k_quants::{
    BlockQ2K, BlockQ3K, BlockQ4_0, BlockQ4K, BlockQ5K, BlockQ6K, BlockQ8_0, BlockQ8K, QK_K, QK8_0,
};
use crate::Result;
use byteorder::{ByteOrder, LittleEndian};

#[allow(unused_imports)]
#[cfg(target_arch = "arm")]
use core::arch::arm::*;

#[allow(unused_imports)]
#[cfg(target_arch = "aarch64")]
use core::arch::aarch64::*;

/// Whether the kernels here take their int8 dot products with `sdot`. A build that was given
/// the dot product extension always does. Any other asks the CPU when the program runs, so a
/// build for the baseline architecture still uses the instruction where there is one; there,
/// `XN_DOTPROD=0` keeps the kernels for the CPUs without it, which is how they are tested on a
/// CPU that has it.
#[inline]
pub fn dotprod() -> bool {
    #[cfg(target_feature = "dotprod")]
    return true;
    #[cfg(all(target_arch = "aarch64", not(target_feature = "dotprod")))]
    {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| {
            std::env::var("XN_DOTPROD").as_deref() != Ok("0")
                && std::arch::is_aarch64_feature_detected!("dotprod")
        })
    }
    #[cfg(not(target_arch = "aarch64"))]
    false
}

/// An f16 as an f32, with the `fcvt` every aarch64 CPU has. `half` compiles to that only in a
/// build that was given `fp16`: in any other it looks the feature up and makes a call, for
/// every scale of every block.
#[inline(always)]
pub(super) fn f16_to_f32(x: half::f16) -> f32 {
    #[cfg(all(target_arch = "aarch64", not(target_feature = "fp16")))]
    {
        let out: f32;
        // SAFETY: converting between half and single precision is part of the base
        // architecture; only arithmetic on halves needs `fp16`.
        unsafe {
            core::arch::asm!(
                "fcvt {o:s}, {i:h}",
                o = lateout(vreg) out,
                i = in(vreg) x.to_bits(),
                options(pure, nomem, nostack),
            )
        };
        out
    }
    #[cfg(not(all(target_arch = "aarch64", not(target_feature = "fp16"))))]
    x.to_f32()
}

/// `acc + dot(a, b)` as one `sdot`: lane `i` of the result adds the products of bytes
/// `4i..4i + 4`. Rust's `vdotq_s32` intrinsic is nightly-only, so the instruction is written
/// out. It carries the feature itself, and so does every kernel entry point that reaches it:
/// the kernels in between are `#[inline(always)]`, which puts the instruction in a function
/// that may use it whatever features the build was given.
///
/// # Safety
/// The CPU must have the dot product extension: see [`dotprod`].
#[cfg(target_arch = "aarch64")]
#[inline]
#[target_feature(enable = "dotprod")]
pub(super) unsafe fn sdot(acc: int32x4_t, a: int8x16_t, b: int8x16_t) -> int32x4_t {
    let mut acc = acc;
    unsafe {
        core::arch::asm!(
            "sdot {acc:v}.4s, {a:v}.16b, {b:v}.16b",
            acc = inout(vreg) acc,
            a = in(vreg) a,
            b = in(vreg) b,
            options(pure, nomem, nostack),
        )
    };
    acc
}

/// 32-bit Arm has no kernel with `sdot`, and [`dotprod`] is false there.
#[cfg(not(target_arch = "aarch64"))]
#[inline(always)]
pub(super) unsafe fn sdot(_acc: int32x4_t, _a: int8x16_t, _b: int8x16_t) -> int32x4_t {
    unreachable!("sdot on a target without it")
}

/// `acc + dot(a, b)` without the dot product extension, from widening multiplies, with the
/// lanes [`sdot`] gives, at several times the work.
#[inline(always)]
pub(super) unsafe fn widening_dot(acc: int32x4_t, a: int8x16_t, b: int8x16_t) -> int32x4_t {
    unsafe {
        let p0 = vmull_s8(vget_low_s8(a), vget_low_s8(b));
        let p1 = vmull_s8(vget_high_s8(a), vget_high_s8(b));
        vaddq_s32(acc, vpaddq_s32(vpaddlq_s16(p0), vpaddlq_s16(p1)))
    }
}

/// The int8x16 dot product, four products to a lane. Every kernel below is written once and
/// built twice, with `SDOT` saying which of the two this is.
///
/// # Safety
/// With `SDOT`, the CPU must have the dot product extension.
#[inline(always)]
unsafe fn vdotq_s32<const SDOT: bool>(a: int8x16_t, b: int8x16_t) -> int32x4_t {
    unsafe { vdotq_acc_s32::<SDOT>(vdupq_n_s32(0), a, b) }
}

/// `acc + dot(a, b)`, as the three-argument `vdotq_s32` of the C reference.
///
/// # Safety
/// With `SDOT`, the CPU must have the dot product extension.
#[inline(always)]
unsafe fn vdotq_acc_s32<const SDOT: bool>(acc: int32x4_t, a: int8x16_t, b: int8x16_t) -> int32x4_t {
    unsafe { if SDOT { sdot(acc, a, b) } else { widening_dot(acc, a, b) } }
}

/// A dot product kernel under its plain name: `$with` built with `sdot` when the CPU has it,
/// and with widening multiplies when it does not.
///
/// A build that may use `sdot` everywhere inlines the kernel into its caller's loop. Any other
/// build reaches the `sdot` kernel through a call, since only a function that carries the
/// feature may hold the instruction.
///
/// The kernels are `unsafe` for one reason: with `SDOT`, the CPU must have the dot product
/// extension.
macro_rules! choose_dot {
    ($name:ident = $with:ident($x:ty, $y:ty)) => {
        #[inline(always)]
        pub(crate) fn $name(n: usize, xs: &[$x], ys: &[$y]) -> Result<f32> {
            // SAFETY: the build was given the dot product extension.
            #[cfg(target_feature = "dotprod")]
            return unsafe { $with::<true>(n, xs, ys) };
            #[cfg(not(target_feature = "dotprod"))]
            {
                #[cfg(target_arch = "aarch64")]
                {
                    #[target_feature(enable = "dotprod")]
                    unsafe fn with_sdot(n: usize, xs: &[$x], ys: &[$y]) -> Result<f32> {
                        unsafe { $with::<true>(n, xs, ys) }
                    }
                    if dotprod() {
                        // SAFETY: the CPU has the dot product extension.
                        return unsafe { with_sdot(n, xs, ys) };
                    }
                }
                // SAFETY: without `SDOT` the kernel needs nothing of the CPU.
                unsafe { $with::<false>(n, xs, ys) }
            }
        }
    };
}

choose_dot!(vec_dot_q4_0_q8_0 = vec_dot_q4_0_q8_0_with(BlockQ4_0, BlockQ8_0));
choose_dot!(vec_dot_q8_0_q8_0 = vec_dot_q8_0_q8_0_with(BlockQ8_0, BlockQ8_0));
choose_dot!(vec_dot_q8k_q8k = vec_dot_q8k_q8k_with(BlockQ8K, BlockQ8K));
choose_dot!(vec_dot_q6k_q8k = vec_dot_q6k_q8k_with(BlockQ6K, BlockQ8K));
choose_dot!(vec_dot_q5k_q8k = vec_dot_q5k_q8k_with(BlockQ5K, BlockQ8K));
choose_dot!(vec_dot_q4k_q8k = vec_dot_q4k_q8k_with(BlockQ4K, BlockQ8K));
choose_dot!(vec_dot_q3k_q8k = vec_dot_q3k_q8k_with(BlockQ3K, BlockQ8K));
choose_dot!(vec_dot_q2k_q8k = vec_dot_q2k_q8k_with(BlockQ2K, BlockQ8K));

#[inline(always)]
unsafe fn vec_dot_q4_0_q8_0_with<const SDOT: bool>(
    n: usize,
    xs: &[BlockQ4_0],
    ys: &[BlockQ8_0],
) -> Result<f32> {
    let qk = QK8_0;
    let nb = n / qk;
    if !n.is_multiple_of(QK8_0) {
        crate::bail!("vec_dot_q4_0_q8_0: {n} is not divisible by {qk}")
    }

    unsafe {
        let mut sumv0 = vdupq_n_f32(0.0f32);
        for i in 0..nb {
            let x0 = &xs[i];
            let y0 = &ys[i];

            let m4b = vdupq_n_u8(0x0F);
            let s8b = vdupq_n_s8(0x8);

            let v0_0 = vld1q_u8(x0.qs.as_ptr());

            // 4-bit -> 8-bit
            let v0_0l = vreinterpretq_s8_u8(vandq_u8(v0_0, m4b));
            let v0_0h = vreinterpretq_s8_u8(vshrq_n_u8(v0_0, 4));

            // sub 8
            let v0_0ls = vsubq_s8(v0_0l, s8b);
            let v0_0hs = vsubq_s8(v0_0h, s8b);

            // load y
            let v1_0l = vld1q_s8(y0.qs.as_ptr());
            let v1_0h = vld1q_s8(y0.qs.as_ptr().add(16));

            let pl0 = vdotq_s32::<SDOT>(v0_0ls, v1_0l);
            let ph0 = vdotq_s32::<SDOT>(v0_0hs, v1_0h);
            sumv0 = vfmaq_n_f32(
                sumv0,
                vcvtq_f32_s32(vaddq_s32(pl0, ph0)),
                f16_to_f32(x0.d) * f16_to_f32(y0.d),
            );
        }
        Ok(vaddvq_f32(sumv0))
    }
}

#[inline(always)]
unsafe fn vec_dot_q8_0_q8_0_with<const SDOT: bool>(
    n: usize,
    xs: &[BlockQ8_0],
    ys: &[BlockQ8_0],
) -> Result<f32> {
    let qk = QK8_0;
    if !n.is_multiple_of(QK8_0) {
        crate::bail!("vec_dot_q8_0_q8_0: {n} is not divisible by {qk}")
    }
    let nb = n / QK8_0;
    unsafe {
        let mut sumv0 = vdupq_n_f32(0.0f32);
        for i in 0..nb {
            let x0 = &xs[i];
            let y0 = &ys[i];

            let x0_0 = vld1q_s8(x0.qs.as_ptr());
            let x0_1 = vld1q_s8(x0.qs.as_ptr().add(16));

            // load y
            let y0_0 = vld1q_s8(y0.qs.as_ptr());
            let y0_1 = vld1q_s8(y0.qs.as_ptr().add(16));

            let p0 = vdotq_s32::<SDOT>(x0_0, y0_0);
            let p1 = vdotq_s32::<SDOT>(x0_1, y0_1);

            sumv0 = vfmaq_n_f32(
                sumv0,
                vcvtq_f32_s32(vaddq_s32(p0, p1)),
                f16_to_f32(x0.d) * f16_to_f32(y0.d),
            );
        }
        Ok(vaddvq_f32(sumv0))
    }
}

// Quantized matrix multiplication, mirroring `tinyBLAS_Q0_ARM` from
// llama.cpp/ggml/src/ggml-cpu/llamafile/sgemm.cpp. Both lhs and rhs are
// `BlockQ8_0`; the rhs result is float. `lda`/`ldb` are leading dimensions
// expressed in `BlockQ8_0` units (one block covers QK8_0 = 32 elements),
// `ldc` is in f32 units. Output layout matches the C++ version: the
// element at row `i`, column `j` is stored at `c[ldc * j + i]`.
//
// `ith`/`nth` partition the work across `nth` threads (single-threaded:
// `ith = 0, nth = 1`). The inner kernel chains through `vdotq_acc_s32`
// (3-arg sdot) on dotprod-capable cores and falls back to vdotq + vaddq
// otherwise — see the helpers at the top of this file.
//
// Tile sizes go up to 4×4, one step beyond cpp's 3×3 cap; this still fits
// inside the 32 NEON Q-registers without spilling.
#[allow(clippy::too_many_arguments)]
pub fn sgemm_q8_0_q8_0(
    m: usize,
    n: usize,
    k: usize,
    a: &[BlockQ8_0],
    lda: usize,
    b: &[BlockQ8_0],
    ldb: usize,
    c: &mut [f32],
    ldc: usize,
    ith: usize,
    nth: usize,
) -> Result<()> {
    if nth == 0 {
        crate::bail!("sgemm_q8_0_q8_0: nth must be > 0")
    }
    if ith >= nth {
        crate::bail!("sgemm_q8_0_q8_0: ith {ith} >= nth {nth}")
    }
    if m == 0 || n == 0 {
        return Ok(());
    }
    if k > 0 {
        if a.len() < lda * (m - 1) + k {
            crate::bail!("sgemm_q8_0_q8_0: a slice too small ({} < {})", a.len(), lda * (m - 1) + k)
        }
        if b.len() < ldb * (n - 1) + k {
            crate::bail!("sgemm_q8_0_q8_0: b slice too small ({} < {})", b.len(), ldb * (n - 1) + k)
        }
    }
    if c.len() < ldc * (n - 1) + m {
        crate::bail!("sgemm_q8_0_q8_0: c slice too small ({} < {})", c.len(), ldc * (n - 1) + m)
    }
    unsafe {
        sgemm_q8_0_q8_0_raw(
            m,
            n,
            k,
            a.as_ptr(),
            lda,
            b.as_ptr(),
            ldb,
            c.as_mut_ptr(),
            ldc,
            ith,
            nth,
        )
    };
    Ok(())
}

/// Raw-pointer entry point for `sgemm_q8_0_q8_0` used by the parallel
/// `BlockQ8_0::matmul` override. The caller is responsible for bounds and
/// for ensuring different `ith` values write to disjoint output tiles.
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn sgemm_q8_0_q8_0_raw(
    m: usize,
    n: usize,
    k: usize,
    a: *const BlockQ8_0,
    lda: usize,
    b: *const BlockQ8_0,
    ldb: usize,
    c: *mut f32,
    ldc: usize,
    ith: usize,
    nth: usize,
) {
    let blas = TinyBlasQ0Arm { k, a, lda, b, ldb, c, ldc, ith, nth };
    if dotprod() {
        unsafe { blas.mnpack::<Sdot>(0, m, 0, n) }
    } else {
        unsafe { blas.mnpack::<Widening>(0, m, 0, n) }
    }
}

/// The tiles of [`TinyBlasQ0Arm`] with one of the two dot products. Each tile shape stays a
/// function of its own.
trait Tiles {
    /// # Safety
    /// The bounds of [`sgemm_q8_0_q8_0_raw`].
    unsafe fn gemm<const RM: usize, const RN: usize>(
        blas: &TinyBlasQ0Arm,
        m0: usize,
        m: usize,
        n0: usize,
        n: usize,
    );
}

struct Sdot;
struct Widening;

impl Tiles for Sdot {
    /// # Safety
    /// As the trait's, and the CPU must have the dot product extension.
    #[inline(never)]
    #[cfg_attr(target_arch = "aarch64", target_feature(enable = "dotprod"))]
    unsafe fn gemm<const RM: usize, const RN: usize>(
        blas: &TinyBlasQ0Arm,
        m0: usize,
        m: usize,
        n0: usize,
        n: usize,
    ) {
        unsafe { blas.gemm::<RM, RN, true>(m0, m, n0, n) }
    }
}

impl Tiles for Widening {
    #[inline(never)]
    unsafe fn gemm<const RM: usize, const RN: usize>(
        blas: &TinyBlasQ0Arm,
        m0: usize,
        m: usize,
        n0: usize,
        n: usize,
    ) {
        unsafe { blas.gemm::<RM, RN, false>(m0, m, n0, n) }
    }
}

struct TinyBlasQ0Arm {
    k: usize,
    a: *const BlockQ8_0,
    lda: usize,
    b: *const BlockQ8_0,
    ldb: usize,
    c: *mut f32,
    ldc: usize,
    ith: usize,
    nth: usize,
}

impl TinyBlasQ0Arm {
    #[inline(never)]
    unsafe fn mnpack<T: Tiles>(&self, m0: usize, m: usize, n0: usize, n: usize) {
        let mr = (m - m0).min(4);
        let nr = (n - n0).min(4);
        let (mc, nc) = match (mr << 4) | nr {
            0x44 => {
                T::gemm::<4, 4>(self, m0, m, n0, n);
                (4, 4)
            }
            0x43 => {
                T::gemm::<4, 3>(self, m0, m, n0, n);
                (4, 3)
            }
            0x34 => {
                T::gemm::<3, 4>(self, m0, m, n0, n);
                (3, 4)
            }
            0x42 => {
                T::gemm::<4, 2>(self, m0, m, n0, n);
                (4, 2)
            }
            0x24 => {
                T::gemm::<2, 4>(self, m0, m, n0, n);
                (2, 4)
            }
            0x41 => {
                T::gemm::<4, 1>(self, m0, m, n0, n);
                (4, 1)
            }
            0x14 => {
                T::gemm::<1, 4>(self, m0, m, n0, n);
                (1, 4)
            }
            0x33 => {
                T::gemm::<3, 3>(self, m0, m, n0, n);
                (3, 3)
            }
            0x32 => {
                T::gemm::<3, 2>(self, m0, m, n0, n);
                (3, 2)
            }
            0x23 => {
                T::gemm::<2, 3>(self, m0, m, n0, n);
                (2, 3)
            }
            0x22 => {
                T::gemm::<2, 2>(self, m0, m, n0, n);
                (2, 2)
            }
            0x31 => {
                T::gemm::<3, 1>(self, m0, m, n0, n);
                (3, 1)
            }
            0x13 => {
                T::gemm::<1, 3>(self, m0, m, n0, n);
                (1, 3)
            }
            0x21 => {
                T::gemm::<2, 1>(self, m0, m, n0, n);
                (2, 1)
            }
            0x12 => {
                T::gemm::<1, 2>(self, m0, m, n0, n);
                (1, 2)
            }
            0x11 => {
                T::gemm::<1, 1>(self, m0, m, n0, n);
                (1, 1)
            }
            _ => return,
        };
        let mp = m0 + (m - m0) / mc * mc;
        let np = n0 + (n - n0) / nc * nc;
        self.mnpack::<T>(mp, m, n0, np);
        self.mnpack::<T>(m0, m, np, n);
    }

    #[inline(always)]
    unsafe fn gemm<const RM: usize, const RN: usize, const SDOT: bool>(
        &self,
        m0: usize,
        m: usize,
        n0: usize,
        n: usize,
    ) {
        let ytiles = (m - m0) / RM;
        let xtiles = (n - n0) / RN;
        let tiles = xtiles * ytiles;
        if tiles == 0 {
            return;
        }
        let duty = tiles.div_ceil(self.nth);
        let start = duty * self.ith;
        let end = (start + duty).min(tiles);
        let zero = vdupq_n_f32(0.0);
        for job in start..end {
            let ii = m0 + job / xtiles * RM;
            let jj = n0 + job % xtiles * RN;
            let mut cv = [[zero; RM]; RN];
            for l in 0..self.k {
                for (j, cv) in cv.iter_mut().enumerate() {
                    for (i, cv) in cv.iter_mut().enumerate() {
                        let a = &*self.a.add(self.lda * (ii + i) + l);
                        let b = &*self.b.add(self.ldb * (jj + j) + l);
                        let a_lo = vld1q_s8(a.qs.as_ptr());
                        let a_hi = vld1q_s8(a.qs.as_ptr().add(16));
                        let b_lo = vld1q_s8(b.qs.as_ptr());
                        let b_hi = vld1q_s8(b.qs.as_ptr().add(16));
                        // Chain 3-arg `vdotq_acc_s32`: with dotprod this is
                        // two `sdot` instructions (one zeroing, one
                        // accumulating); without it the helper falls back to
                        // vdotq + vaddq. Use `vfmaq_n_f32` (not `vmlaq_n_f32`)
                        // so the multiply-add fuses into a single `fmla`
                        // rather than separate `fmul`/`fadd`.
                        let p = vdotq_acc_s32::<SDOT>(vdotq_s32::<SDOT>(a_lo, b_lo), a_hi, b_hi);
                        let scale = f16_to_f32(a.d) * f16_to_f32(b.d);
                        *cv = vfmaq_n_f32(*cv, vcvtq_f32_s32(p), scale);
                    }
                }
            }
            for (j, cv) in cv.iter().enumerate() {
                for (i, cv) in cv.iter().enumerate() {
                    *self.c.add(self.ldc * (jj + j) + (ii + i)) = vaddvq_f32(*cv);
                }
            }
        }
    }
}

#[inline(always)]
unsafe fn vec_dot_q8k_q8k_with<const SDOT: bool>(
    n: usize,
    xs: &[BlockQ8K],
    ys: &[BlockQ8K],
) -> Result<f32> {
    let qk = QK_K;
    if !n.is_multiple_of(QK_K) {
        crate::bail!("vec_dot_q8k_q8k: {n} is not divisible by {qk}")
    }

    let mut sumf = 0f32;
    for (xs, ys) in xs.iter().zip(ys.iter()) {
        unsafe {
            let mut sum_i = vdupq_n_s32(0);
            let scale = xs.d * ys.d;
            let xs = xs.qs.as_ptr();
            let ys = ys.qs.as_ptr();
            for i in (0..QK_K).step_by(16) {
                let xs = vld1q_s8(xs.add(i));
                let ys = vld1q_s8(ys.add(i));
                let xy = vdotq_s32::<SDOT>(xs, ys);
                sum_i = vaddq_s32(sum_i, xy)
            }
            sumf += vaddvq_s32(sum_i) as f32 * scale
        }
    }
    Ok(sumf)
}

#[inline(always)]
unsafe fn vec_dot_q6k_q8k_with<const SDOT: bool>(
    n: usize,
    xs: &[BlockQ6K],
    ys: &[BlockQ8K],
) -> Result<f32> {
    if !n.is_multiple_of(QK_K) {
        crate::bail!("vec_dot_q6k_q8k: {n} is not divisible by {QK_K}")
    }
    let mut sum = 0f32;
    unsafe {
        let m4b = vdupq_n_u8(0xF);

        let mone = vdupq_n_u8(3);

        for (x, y) in xs.iter().zip(ys.iter()) {
            let d_all = f16_to_f32(x.d);

            let mut q6 = x.ql.as_ptr();
            let mut qh = x.qh.as_ptr();
            let mut q8 = y.qs.as_ptr();

            let mut scale = x.scales.as_ptr();

            let q8sums = vld1q_s16_x2(y.bsums.as_ptr());
            let scales = vld1q_s8(scale);
            let q6scales =
                int16x8x2_t(vmovl_s8(vget_low_s8(scales)), vmovl_s8(vget_high_s8(scales)));

            let prod = vaddq_s32(
                vaddq_s32(
                    vmull_s16(vget_low_s16(q8sums.0), vget_low_s16(q6scales.0)),
                    vmull_s16(vget_high_s16(q8sums.0), vget_high_s16(q6scales.0)),
                ),
                vaddq_s32(
                    vmull_s16(vget_low_s16(q8sums.1), vget_low_s16(q6scales.1)),
                    vmull_s16(vget_high_s16(q8sums.1), vget_high_s16(q6scales.1)),
                ),
            );
            let isum_mins = vaddvq_s32(prod);

            let mut isum = 0i32;

            for _j in 0..QK_K / 128 {
                let qhbits = vld1q_u8_x2(qh);
                qh = qh.add(32);
                let q6bits = vld1q_u8_x4(q6);
                q6 = q6.add(64);
                let q8bytes = vld1q_s8_x4(q8);
                q8 = q8.add(64);

                let q6h_0 = vshlq_n_u8(vandq_u8(mone, qhbits.0), 4);
                let q6h_1 = vshlq_n_u8(vandq_u8(mone, qhbits.1), 4);
                let shifted = vshrq_n_u8(qhbits.0, 2);
                let q6h_2 = vshlq_n_u8(vandq_u8(mone, shifted), 4);
                let shifted = vshrq_n_u8(qhbits.1, 2);
                let q6h_3 = vshlq_n_u8(vandq_u8(mone, shifted), 4);

                let q6bytes_0 = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(q6bits.0, m4b), q6h_0));
                let q6bytes_1 = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(q6bits.1, m4b), q6h_1));
                let q6bytes_2 = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(q6bits.2, m4b), q6h_2));
                let q6bytes_3 = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(q6bits.3, m4b), q6h_3));

                let p0 = vdotq_s32::<SDOT>(q6bytes_0, q8bytes.0);
                let p1 = vdotq_s32::<SDOT>(q6bytes_1, q8bytes.1);
                let (scale0, scale1) = (*scale as i32, *scale.add(1) as i32);
                isum += vaddvq_s32(p0) * scale0 + vaddvq_s32(p1) * scale1;
                scale = scale.add(2);

                let p2 = vdotq_s32::<SDOT>(q6bytes_2, q8bytes.2);
                let p3 = vdotq_s32::<SDOT>(q6bytes_3, q8bytes.3);
                let (scale0, scale1) = (*scale as i32, *scale.add(1) as i32);
                isum += vaddvq_s32(p2) * scale0 + vaddvq_s32(p3) * scale1;
                scale = scale.add(2);

                let q8bytes = vld1q_s8_x4(q8);
                q8 = q8.add(64);

                let shifted = vshrq_n_u8(qhbits.0, 4);
                let q6h_0 = vshlq_n_u8(vandq_u8(mone, shifted), 4);
                let shifted = vshrq_n_u8(qhbits.1, 4);
                let q6h_1 = vshlq_n_u8(vandq_u8(mone, shifted), 4);
                let shifted = vshrq_n_u8(qhbits.0, 6);
                let q6h_2 = vshlq_n_u8(vandq_u8(mone, shifted), 4);
                let shifted = vshrq_n_u8(qhbits.1, 6);
                let q6h_3 = vshlq_n_u8(vandq_u8(mone, shifted), 4);

                let q6bytes_0 = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(q6bits.0, 4), q6h_0));
                let q6bytes_1 = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(q6bits.1, 4), q6h_1));
                let q6bytes_2 = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(q6bits.2, 4), q6h_2));
                let q6bytes_3 = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(q6bits.3, 4), q6h_3));

                let p0 = vdotq_s32::<SDOT>(q6bytes_0, q8bytes.0);
                let p1 = vdotq_s32::<SDOT>(q6bytes_1, q8bytes.1);
                let (scale0, scale1) = (*scale as i32, *scale.add(1) as i32);
                isum += vaddvq_s32(p0) * scale0 + vaddvq_s32(p1) * scale1;
                scale = scale.add(2);

                let p2 = vdotq_s32::<SDOT>(q6bytes_2, q8bytes.2);
                let p3 = vdotq_s32::<SDOT>(q6bytes_3, q8bytes.3);
                let (scale0, scale1) = (*scale as i32, *scale.add(1) as i32);
                isum += vaddvq_s32(p2) * scale0 + vaddvq_s32(p3) * scale1;
                scale = scale.add(2);
            }
            sum += d_all * y.d * ((isum - 32 * isum_mins) as f32);
        }
    }
    Ok(sum)
}

#[inline(always)]
unsafe fn vec_dot_q5k_q8k_with<const SDOT: bool>(
    n: usize,
    xs: &[BlockQ5K],
    ys: &[BlockQ8K],
) -> Result<f32> {
    if !n.is_multiple_of(QK_K) {
        crate::bail!("vec_dot_q5k_q8k: {n} is not divisible by {QK_K}")
    }
    let mut sumf = 0f32;
    let mut utmp = [0u32; 4];
    const KMASK1: u32 = 0x3f3f3f3f;
    const KMASK2: u32 = 0x0f0f0f0f;
    const KMASK3: u32 = 0x03030303;

    unsafe {
        let m4b = vdupq_n_u8(0xF);
        let mone = vdupq_n_u8(1);
        let mtwo = vdupq_n_u8(2);

        for (x, y) in xs.iter().zip(ys.iter()) {
            let d = y.d * f16_to_f32(x.d);
            let dmin = y.d * f16_to_f32(x.dmin);

            let q8sums =
                vpaddq_s16(vld1q_s16(y.bsums.as_ptr()), vld1q_s16(y.bsums.as_ptr().add(8)));

            LittleEndian::read_u32_into(&x.scales, &mut utmp[0..3]);

            utmp[3] = ((utmp[2] >> 4) & KMASK2) | (((utmp[1] >> 6) & KMASK3) << 4);
            let uaux = utmp[1] & KMASK1;
            utmp[1] = (utmp[2] & KMASK2) | (((utmp[0] >> 6) & KMASK3) << 4);
            utmp[2] = uaux;
            utmp[0] &= KMASK1;

            let mins8 = vld1_u8((utmp.as_ptr() as *const u8).add(8));
            let mins = vreinterpretq_s16_u16(vmovl_u8(mins8));
            let prod = vaddq_s32(
                vmull_s16(vget_low_s16(q8sums), vget_low_s16(mins)),
                vmull_s16(vget_high_s16(q8sums), vget_high_s16(mins)),
            );
            let sumi_mins = vaddvq_s32(prod);

            let mut scales = utmp.as_ptr() as *const u8;

            let mut q5 = x.qs.as_ptr();
            let mut q8 = y.qs.as_ptr();

            let mut qhbits = vld1q_u8_x2(x.qh.as_ptr());

            let mut sumi = 0i32;

            for _j in 0..QK_K / 64 {
                let q5bits = vld1q_u8_x2(q5);
                q5 = q5.add(32);
                let q8bytes = vld1q_s8_x4(q8);
                q8 = q8.add(64);

                let q5h_0 = vshlq_n_u8(vandq_u8(mone, qhbits.0), 4);
                let q5h_1 = vshlq_n_u8(vandq_u8(mone, qhbits.1), 4);
                let q5h_2 = vshlq_n_u8(vandq_u8(mtwo, qhbits.0), 3);
                let q5h_3 = vshlq_n_u8(vandq_u8(mtwo, qhbits.1), 3);
                qhbits.0 = vshrq_n_u8(qhbits.0, 2);
                qhbits.1 = vshrq_n_u8(qhbits.1, 2);

                let q5bytes_0 = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(q5bits.0, m4b), q5h_0));
                let q5bytes_1 = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(q5bits.1, m4b), q5h_1));
                let q5bytes_2 = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(q5bits.0, 4), q5h_2));
                let q5bytes_3 = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(q5bits.1, 4), q5h_3));

                let p0 = vdotq_s32::<SDOT>(q5bytes_0, q8bytes.0);
                let p1 = vdotq_s32::<SDOT>(q5bytes_1, q8bytes.1);
                sumi += vaddvq_s32(vaddq_s32(p0, p1)) * *scales as i32;
                scales = scales.add(1);

                let p2 = vdotq_s32::<SDOT>(q5bytes_2, q8bytes.2);
                let p3 = vdotq_s32::<SDOT>(q5bytes_3, q8bytes.3);
                sumi += vaddvq_s32(vaddq_s32(p2, p3)) * *scales as i32;
                scales = scales.add(1);
            }
            sumf += d * sumi as f32 - dmin * sumi_mins as f32;
        }
    }
    Ok(sumf)
}

#[inline(always)]
unsafe fn vec_dot_q4k_q8k_with<const SDOT: bool>(
    n: usize,
    xs: &[BlockQ4K],
    ys: &[BlockQ8K],
) -> Result<f32> {
    if !n.is_multiple_of(QK_K) {
        crate::bail!("vec_dot_q4k_q8k: {n} is not divisible by {QK_K}")
    }
    let mut sumf = 0f32;
    let mut utmp = [0u32; 4];
    let mut scales = [0u8; 16];
    const KMASK1: u32 = 0x3f3f3f3f;
    const KMASK2: u32 = 0x0f0f0f0f;
    const KMASK3: u32 = 0x03030303;

    unsafe {
        let m4b = vdupq_n_u8(0xF);

        for (x, y) in xs.iter().zip(ys.iter()) {
            let d = y.d * f16_to_f32(x.d);
            let dmin = y.d * f16_to_f32(x.dmin);

            let q8sums =
                vpaddq_s16(vld1q_s16(y.bsums.as_ptr()), vld1q_s16(y.bsums.as_ptr().add(8)));

            LittleEndian::read_u32_into(&x.scales, &mut utmp[0..3]);

            let mins8 = vld1_u32(
                [utmp[1] & KMASK1, ((utmp[2] >> 4) & KMASK2) | (((utmp[1] >> 6) & KMASK3) << 4)]
                    .as_ptr(),
            );
            utmp[1] = (utmp[2] & KMASK2) | (((utmp[0] >> 6) & KMASK3) << 4);
            utmp[0] &= KMASK1;

            let mins = vreinterpretq_s16_u16(vmovl_u8(vreinterpret_u8_u32(mins8)));
            let prod = vaddq_s32(
                vmull_s16(vget_low_s16(q8sums), vget_low_s16(mins)),
                vmull_s16(vget_high_s16(q8sums), vget_high_s16(mins)),
            );
            sumf -= dmin * vaddvq_s32(prod) as f32;

            LittleEndian::write_u32_into(&utmp, &mut scales);

            let mut q4 = x.qs.as_ptr();
            let mut q8 = y.qs.as_ptr();

            let mut sumi1 = 0i32;
            let mut sumi2 = 0i32;

            for j in 0..QK_K / 64 {
                let q4bits = vld1q_u8_x2(q4);
                q4 = q4.add(32);
                let q8bytes = vld1q_s8_x2(q8);
                q8 = q8.add(32);
                let q4bytes = int8x16x2_t(
                    vreinterpretq_s8_u8(vandq_u8(q4bits.0, m4b)),
                    vreinterpretq_s8_u8(vandq_u8(q4bits.1, m4b)),
                );
                let p0 = vdotq_s32::<SDOT>(q4bytes.0, q8bytes.0);
                let p1 = vdotq_s32::<SDOT>(q4bytes.1, q8bytes.1);
                sumi1 += vaddvq_s32(vaddq_s32(p0, p1)) * scales[2 * j] as i32;

                let q8bytes = vld1q_s8_x2(q8);
                q8 = q8.add(32);
                let q4bytes = int8x16x2_t(
                    vreinterpretq_s8_u8(vshrq_n_u8(q4bits.0, 4)),
                    vreinterpretq_s8_u8(vshrq_n_u8(q4bits.1, 4)),
                );
                let p2 = vdotq_s32::<SDOT>(q4bytes.0, q8bytes.0);
                let p3 = vdotq_s32::<SDOT>(q4bytes.1, q8bytes.1);
                sumi2 += vaddvq_s32(vaddq_s32(p2, p3)) * scales[2 * j + 1] as i32;
            }
            sumf += d * (sumi1 + sumi2) as f32;
        }
    }
    Ok(sumf)
}

#[inline(always)]
unsafe fn vec_dot_q3k_q8k_with<const SDOT: bool>(
    n: usize,
    xs: &[BlockQ3K],
    ys: &[BlockQ8K],
) -> Result<f32> {
    if !n.is_multiple_of(QK_K) {
        crate::bail!("vec_dot_q3k_q8k: {n} is not divisible by {QK_K}")
    }
    let mut sumf = 0f32;
    let mut utmp = [0u32; 4];
    let mut aux = [0u32; 3];
    const KMASK1: u32 = 0x03030303;
    const KMASK2: u32 = 0x0f0f0f0f;

    unsafe {
        let m3b = vdupq_n_u8(0x3);
        let m0 = vdupq_n_u8(1);
        let m1 = vshlq_n_u8(m0, 1);
        let m2 = vshlq_n_u8(m0, 2);
        let m3 = vshlq_n_u8(m0, 3);
        for (x, y) in xs.iter().zip(ys.iter()) {
            let d = y.d * f16_to_f32(x.d);
            let mut q3 = x.qs.as_ptr();
            let qh = x.hmask.as_ptr();
            let mut q8 = y.qs.as_ptr();

            let mut qhbits = vld1q_u8_x2(qh);

            let mut isum = 0i32;

            // Set up scales
            LittleEndian::read_u32_into(&x.scales, &mut aux);

            utmp[3] = ((aux[1] >> 4) & KMASK2) | (((aux[2] >> 6) & KMASK1) << 4);
            utmp[2] = ((aux[0] >> 4) & KMASK2) | (((aux[2] >> 4) & KMASK1) << 4);
            utmp[1] = (aux[1] & KMASK2) | (((aux[2] >> 2) & KMASK1) << 4);
            utmp[0] = (aux[0] & KMASK2) | ((aux[2] & KMASK1) << 4);

            let mut scale = utmp.as_mut_ptr() as *mut i8;
            for j in 0..16 {
                *scale.add(j) -= 32i8
            }

            for j in 0..QK_K / 128 {
                let q3bits = vld1q_u8_x2(q3);
                q3 = q3.add(32);
                let q8bytes_1 = vld1q_s8_x4(q8);
                q8 = q8.add(64);
                let q8bytes_2 = vld1q_s8_x4(q8);
                q8 = q8.add(64);

                let q3h_0 = vshlq_n_u8(vbicq_u8(m0, qhbits.0), 2);
                let q3h_1 = vshlq_n_u8(vbicq_u8(m0, qhbits.1), 2);
                let q3h_2 = vshlq_n_u8(vbicq_u8(m1, qhbits.0), 1);
                let q3h_3 = vshlq_n_u8(vbicq_u8(m1, qhbits.1), 1);

                let q3bytes_0 = vsubq_s8(
                    vreinterpretq_s8_u8(vandq_u8(q3bits.0, m3b)),
                    vreinterpretq_s8_u8(q3h_0),
                );
                let q3bytes_1 = vsubq_s8(
                    vreinterpretq_s8_u8(vandq_u8(q3bits.1, m3b)),
                    vreinterpretq_s8_u8(q3h_1),
                );
                let q3bytes_2 = vsubq_s8(
                    vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(q3bits.0, 2), m3b)),
                    vreinterpretq_s8_u8(q3h_2),
                );
                let q3bytes_3 = vsubq_s8(
                    vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(q3bits.1, 2), m3b)),
                    vreinterpretq_s8_u8(q3h_3),
                );

                let p0 = vdotq_s32::<SDOT>(q3bytes_0, q8bytes_1.0);
                let p1 = vdotq_s32::<SDOT>(q3bytes_1, q8bytes_1.1);
                let p2 = vdotq_s32::<SDOT>(q3bytes_2, q8bytes_1.2);
                let p3 = vdotq_s32::<SDOT>(q3bytes_3, q8bytes_1.3);
                isum += vaddvq_s32(p0) * *scale as i32
                    + vaddvq_s32(p1) * *scale.add(1) as i32
                    + vaddvq_s32(p2) * *scale.add(2) as i32
                    + vaddvq_s32(p3) * *scale.add(3) as i32;
                scale = scale.add(4);

                let q3h_0 = vbicq_u8(m2, qhbits.0);
                let q3h_1 = vbicq_u8(m2, qhbits.1);
                let q3h_2 = vshrq_n_u8(vbicq_u8(m3, qhbits.0), 1);
                let q3h_3 = vshrq_n_u8(vbicq_u8(m3, qhbits.1), 1);

                let q3bytes_0 = vsubq_s8(
                    vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(q3bits.0, 4), m3b)),
                    vreinterpretq_s8_u8(q3h_0),
                );
                let q3bytes_1 = vsubq_s8(
                    vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(q3bits.1, 4), m3b)),
                    vreinterpretq_s8_u8(q3h_1),
                );
                let q3bytes_2 = vsubq_s8(
                    vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(q3bits.0, 6), m3b)),
                    vreinterpretq_s8_u8(q3h_2),
                );
                let q3bytes_3 = vsubq_s8(
                    vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(q3bits.1, 6), m3b)),
                    vreinterpretq_s8_u8(q3h_3),
                );

                let p0 = vdotq_s32::<SDOT>(q3bytes_0, q8bytes_2.0);
                let p1 = vdotq_s32::<SDOT>(q3bytes_1, q8bytes_2.1);
                let p2 = vdotq_s32::<SDOT>(q3bytes_2, q8bytes_2.2);
                let p3 = vdotq_s32::<SDOT>(q3bytes_3, q8bytes_2.3);
                isum += vaddvq_s32(p0) * *scale as i32
                    + vaddvq_s32(p1) * *scale.add(1) as i32
                    + vaddvq_s32(p2) * *scale.add(2) as i32
                    + vaddvq_s32(p3) * *scale.add(3) as i32;
                scale = scale.add(4);

                if j == 0 {
                    qhbits.0 = vshrq_n_u8(qhbits.0, 4);
                    qhbits.1 = vshrq_n_u8(qhbits.1, 4);
                }
            }
            sumf += d * isum as f32;
        }
    }
    Ok(sumf)
}

#[inline(always)]
unsafe fn vec_dot_q2k_q8k_with<const SDOT: bool>(
    n: usize,
    xs: &[BlockQ2K],
    ys: &[BlockQ8K],
) -> Result<f32> {
    if !n.is_multiple_of(QK_K) {
        crate::bail!("vec_dot_q2k_q8k: {n} is not divisible by {QK_K}")
    }
    let mut sumf = 0f32;
    let mut aux = [0u8; 16];

    unsafe {
        let m3 = vdupq_n_u8(0x3);
        let m4 = vdupq_n_u8(0xF);

        for (x, y) in xs.iter().zip(ys.iter()) {
            let d = y.d * f16_to_f32(x.d);
            let dmin = -y.d * f16_to_f32(x.dmin);

            let mut q2 = x.qs.as_ptr();
            let mut q8 = y.qs.as_ptr();
            let sc = x.scales.as_ptr();

            let mins_and_scales = vld1q_u8(sc);
            let scales = vandq_u8(mins_and_scales, m4);
            vst1q_u8(aux.as_mut_ptr(), scales);

            let mins = vshrq_n_u8(mins_and_scales, 4);
            let q8sums = vld1q_s16_x2(y.bsums.as_ptr());
            let mins16 = int16x8x2_t(
                vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(mins))),
                vreinterpretq_s16_u16(vmovl_u8(vget_high_u8(mins))),
            );
            let s0 = vaddq_s32(
                vmull_s16(vget_low_s16(mins16.0), vget_low_s16(q8sums.0)),
                vmull_s16(vget_high_s16(mins16.0), vget_high_s16(q8sums.0)),
            );
            let s1 = vaddq_s32(
                vmull_s16(vget_low_s16(mins16.1), vget_low_s16(q8sums.1)),
                vmull_s16(vget_high_s16(mins16.1), vget_high_s16(q8sums.1)),
            );
            sumf += dmin * vaddvq_s32(vaddq_s32(s0, s1)) as f32;

            let mut isum = 0i32;
            let mut is = 0usize;

            // TODO: dotprod
            for _j in 0..QK_K / 128 {
                let q2bits = vld1q_u8_x2(q2);
                q2 = q2.add(32);

                let q8bytes = vld1q_s8_x2(q8);
                q8 = q8.add(32);
                let mut q2bytes = int8x16x2_t(
                    vreinterpretq_s8_u8(vandq_u8(q2bits.0, m3)),
                    vreinterpretq_s8_u8(vandq_u8(q2bits.1, m3)),
                );
                isum += multiply_accum_with_scale::<SDOT>(&aux, is, 0, q2bytes, q8bytes);

                let q8bytes = vld1q_s8_x2(q8);
                q8 = q8.add(32);
                q2bytes.0 = vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(q2bits.0, 2), m3));
                q2bytes.1 = vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(q2bits.1, 2), m3));
                isum += multiply_accum_with_scale::<SDOT>(&aux, is, 2, q2bytes, q8bytes);

                let q8bytes = vld1q_s8_x2(q8);
                q8 = q8.add(32);
                q2bytes.0 = vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(q2bits.0, 4), m3));
                q2bytes.1 = vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(q2bits.1, 4), m3));
                isum += multiply_accum_with_scale::<SDOT>(&aux, is, 4, q2bytes, q8bytes);

                let q8bytes = vld1q_s8_x2(q8);
                q8 = q8.add(32);
                q2bytes.0 = vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(q2bits.0, 6), m3));
                q2bytes.1 = vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(q2bits.1, 6), m3));
                isum += multiply_accum_with_scale::<SDOT>(&aux, is, 6, q2bytes, q8bytes);

                is += 8;
            }
            sumf += d * isum as f32;
        }
    }
    Ok(sumf)
}

#[inline(always)]
unsafe fn multiply_accum_with_scale<const SDOT: bool>(
    aux: &[u8; 16],
    is: usize,
    index: usize,
    q2bytes: int8x16x2_t,
    q8bytes: int8x16x2_t,
) -> i32 {
    let p1 = vdotq_s32::<SDOT>(q2bytes.0, q8bytes.0);
    let p2 = vdotq_s32::<SDOT>(q2bytes.1, q8bytes.1);
    vaddvq_s32(p1) * aux[is + index] as i32 + vaddvq_s32(p2) * aux[is + 1 + index] as i32
}

#[cfg(all(test, target_arch = "aarch64"))]
mod tests {
    use super::super::k_quants::GgmlType;
    use super::*;

    fn data(n: usize, seed: u32) -> Vec<f32> {
        let mut state = seed;
        (0..n)
            .map(|_| {
                state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                (state >> 8) as f32 / (1u32 << 23) as f32 - 1.0
            })
            .collect()
    }

    fn quantized<T: GgmlType>(xs: &[f32]) -> Vec<T> {
        let mut blocks = vec![T::zeros(); xs.len() / T::BLCK_SIZE];
        T::from_float(xs, &mut blocks).unwrap();
        blocks
    }

    /// Both builds of a kernel add up the same integer products, so they agree to the bit, and
    /// with the kernel that uses no SIMD to rounding. Needs a CPU with the dot product
    /// extension, to run the build that uses it.
    #[test]
    fn both_dot_products_give_the_same_bits() {
        if !std::arch::is_aarch64_feature_detected!("dotprod") {
            return;
        }
        macro_rules! check {
            ($with:ident, $x:ty, $y:ty) => {{
                #[target_feature(enable = "dotprod")]
                unsafe fn with_sdot(n: usize, xs: &[$x], ys: &[$y]) -> f32 {
                    unsafe { $with::<true>(n, xs, ys) }.unwrap()
                }
                for (n, seed) in [(256, 1), (1024, 2), (4096, 3)] {
                    let xs = quantized::<$x>(&data(n, seed));
                    let ys = quantized::<$y>(&data(n, seed + 100));
                    // SAFETY: without `SDOT` the kernel needs nothing of the CPU.
                    let widening = unsafe { $with::<false>(n, &xs, &ys) }.unwrap();
                    // SAFETY: the CPU has the dot product extension, checked above.
                    let sdot = unsafe { with_sdot(n, &xs, &ys) };
                    assert_eq!(widening.to_bits(), sdot.to_bits(), "{} n={n}", stringify!($with));
                    let plain = <$x>::vec_dot_unopt(n, &xs, &ys).unwrap();
                    assert!(
                        (sdot - plain).abs() <= 1e-4 * plain.abs().max(1.0),
                        "{} n={n}: {sdot} against {plain}",
                        stringify!($with)
                    );
                }
            }};
        }
        check!(vec_dot_q4_0_q8_0_with, BlockQ4_0, BlockQ8_0);
        check!(vec_dot_q8_0_q8_0_with, BlockQ8_0, BlockQ8_0);
        check!(vec_dot_q8k_q8k_with, BlockQ8K, BlockQ8K);
        check!(vec_dot_q6k_q8k_with, BlockQ6K, BlockQ8K);
        check!(vec_dot_q5k_q8k_with, BlockQ5K, BlockQ8K);
        check!(vec_dot_q4k_q8k_with, BlockQ4K, BlockQ8K);
        check!(vec_dot_q3k_q8k_with, BlockQ3K, BlockQ8K);
        check!(vec_dot_q2k_q8k_with, BlockQ2K, BlockQ8K);
    }

    /// The same for the sgemm tiles: every tile shape, and a split over threads.
    #[test]
    fn both_sgemm_tiles_give_the_same_bits() {
        if !std::arch::is_aarch64_feature_detected!("dotprod") {
            return;
        }
        // 7 by 6 takes every tile shape from 4x4 down to 1x1.
        let (m, n, k) = (7, 6, 64);
        let kb = k / QK8_0;
        let a = quantized::<BlockQ8_0>(&data(m * k, 5));
        let b = quantized::<BlockQ8_0>(&data(n * k, 6));
        let run = |sdot: bool, nth: usize| {
            let mut c = vec![0f32; m * n];
            for ith in 0..nth {
                let (lda, ldb, ldc) = (kb, kb, m);
                let c = c.as_mut_ptr();
                let blas = TinyBlasQ0Arm {
                    k: kb,
                    a: a.as_ptr(),
                    lda,
                    b: b.as_ptr(),
                    ldb,
                    c,
                    ldc,
                    ith,
                    nth,
                };
                // SAFETY: `a` holds `m` rows and `b` `n` rows of `kb` blocks, `c` `m * n`
                // floats, and the CPU has the dot product extension, checked above.
                unsafe {
                    if sdot {
                        blas.mnpack::<Sdot>(0, m, 0, n)
                    } else {
                        blas.mnpack::<Widening>(0, m, 0, n)
                    }
                }
            }
            c
        };
        let want = run(false, 1);
        assert!(want.iter().any(|v| *v != 0.0));
        for (j, col) in want.chunks(m).enumerate() {
            for (i, got) in col.iter().enumerate() {
                let (x, y) = (&a[i * kb..(i + 1) * kb], &b[j * kb..(j + 1) * kb]);
                let plain = BlockQ8_0::vec_dot_unopt(k, x, y).unwrap();
                assert!((got - plain).abs() <= 1e-4 * plain.abs().max(1.0), "[{i}, {j}]");
            }
        }
        for nth in [1, 3] {
            for sdot in [false, true] {
                let got = run(sdot, nth);
                assert!(
                    got.iter().zip(&want).all(|(g, w)| g.to_bits() == w.to_bits()),
                    "sdot {sdot}, {nth} threads"
                );
            }
        }
    }
}
