//! [`F32x4`] on x86_64 with SSE4.1, the baseline of `x86-64-v2` and every later level.
//!
//! The module is only compiled with `target_feature = "sse4.1"`, which every intrinsic below
//! requires, so each call is sound. [`F32x4::madd`] fuses when `fma` is enabled too, as it is
//! from `x86-64-v3` on.

use super::F32x4;
use core::arch::x86_64::*;

impl F32x4 for __m128 {
    type Mask = __m128;

    #[inline(always)]
    fn splat(x: f32) -> Self {
        unsafe { _mm_set1_ps(x) }
    }
    #[inline(always)]
    unsafe fn load(p: *const f32) -> Self {
        unsafe { _mm_loadu_ps(p) }
    }
    #[inline(always)]
    unsafe fn store(self, p: *mut f32) {
        unsafe { _mm_storeu_ps(p, self) }
    }
    #[inline(always)]
    fn add(self, b: Self) -> Self {
        unsafe { _mm_add_ps(self, b) }
    }
    #[inline(always)]
    fn sub(self, b: Self) -> Self {
        unsafe { _mm_sub_ps(self, b) }
    }
    #[inline(always)]
    fn mul(self, b: Self) -> Self {
        unsafe { _mm_mul_ps(self, b) }
    }
    #[inline(always)]
    fn div(self, b: Self) -> Self {
        unsafe { _mm_div_ps(self, b) }
    }
    #[inline(always)]
    fn neg(self) -> Self {
        unsafe { _mm_xor_ps(self, _mm_set1_ps(-0.0)) }
    }
    #[inline(always)]
    fn abs(self) -> Self {
        unsafe { _mm_andnot_ps(_mm_set1_ps(-0.0), self) }
    }
    #[inline(always)]
    fn madd(a: Self, b: Self, c: Self) -> Self {
        #[cfg(target_feature = "fma")]
        unsafe {
            _mm_fmadd_ps(a, b, c)
        }
        #[cfg(not(target_feature = "fma"))]
        unsafe {
            _mm_add_ps(_mm_mul_ps(a, b), c)
        }
    }
    #[inline(always)]
    fn clamp(self, lo: Self, hi: Self) -> Self {
        // `maxps` and `minps` return their second operand when either is NaN, so a NaN in
        // `self` comes through both.
        unsafe { _mm_min_ps(hi, _mm_max_ps(lo, self)) }
    }
    #[inline(always)]
    fn max(self, b: Self) -> Self {
        unsafe { _mm_max_ps(self, b) }
    }
    #[inline(always)]
    fn round(self) -> Self {
        unsafe { _mm_round_ps::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(self) }
    }
    #[inline(always)]
    fn exp2_int(self) -> Self {
        unsafe {
            let e = _mm_add_epi32(_mm_cvttps_epi32(self), _mm_set1_epi32(127));
            _mm_castsi128_ps(_mm_slli_epi32::<23>(e))
        }
    }
    #[inline(always)]
    fn or_sign(self, sign: Self) -> Self {
        unsafe { _mm_or_ps(self, _mm_and_ps(sign, _mm_set1_ps(-0.0))) }
    }
    #[inline(always)]
    fn gt(self, b: Self) -> Self::Mask {
        unsafe { _mm_cmpgt_ps(self, b) }
    }
    #[inline(always)]
    fn lt(self, b: Self) -> Self::Mask {
        unsafe { _mm_cmplt_ps(self, b) }
    }
    #[inline(always)]
    fn or_mask(a: Self::Mask, b: Self::Mask) -> Self::Mask {
        unsafe { _mm_or_ps(a, b) }
    }
    #[inline(always)]
    fn and_not(a: Self::Mask, b: Self::Mask) -> Self::Mask {
        // `andnps` negates its first operand.
        unsafe { _mm_andnot_ps(b, a) }
    }
    #[inline(always)]
    fn any(m: Self::Mask) -> bool {
        unsafe { _mm_movemask_ps(m) != 0 }
    }
    #[inline(always)]
    fn mask_lanes(m: Self::Mask) -> [bool; 4] {
        let bits = unsafe { _mm_movemask_ps(m) };
        [bits & 1 != 0, bits & 2 != 0, bits & 4 != 0, bits & 8 != 0]
    }
    #[inline(always)]
    fn select(m: Self::Mask, a: Self, b: Self) -> Self {
        unsafe { _mm_blendv_ps(b, a, m) }
    }
    #[inline(always)]
    fn reduce_max(self) -> f32 {
        let [a, b, c, d] = to_array(self);
        a.max(b).max(c.max(d))
    }
    #[inline(always)]
    fn reduce_sum(self) -> f32 {
        let [a, b, c, d] = to_array(self);
        (a + b) + (c + d)
    }
}

#[inline(always)]
fn to_array(v: __m128) -> [f32; 4] {
    let mut out = [0f32; 4];
    unsafe { _mm_storeu_ps(out.as_mut_ptr(), v) };
    out
}
