//! A linear layer for products with few input rows, its weight stored as one read stream.
//!
//! `x @ W^T` with one row of `x` reads every weight once and reuses none of them, so it can go
//! no faster than the weight is read from memory. [`Linear`] keeps the weight row-major and
//! computes several outputs at a time, each from a weight row of its own: that is several read
//! streams a row apart, which a hardware prefetcher follows less well than one stream, and on
//! small cores hardly at all.
//!
//! Here the weight is stored by groups of 32 outputs, the group's weights for one input side by
//! side, behind the group's biases. Computing a group is then one sequential walk over memory,
//! with one input broadcast against the group's weights at each step.
//!
//! A weight whose every value a bf16 holds exactly, as one that came from a bf16 file does, is
//! stored as bf16 and widened while it is read: half the memory, half the bytes to read, the
//! same values.
//!
//! Each output is its bias followed by one chain of fused multiply-adds over the inputs in
//! order, `acc = w[t].mul_add(x[t], acc)`. That holds for any number of rows, any split over
//! threads and either storage, so none of them changes a bit of the result. It is not the order
//! [`Linear`] sums in, so the two agree to rounding and not to the bit.
//!
//! The layout pays for one to a few rows. With many rows a product is bound by its arithmetic
//! and no longer by reading the weight: the layout then gains little, and widening a bf16
//! weight costs more than reading half the bytes saves.
//!
//! Only aarch64 has a kernel for the layout. Elsewhere the layer keeps the plain weight and
//! runs [`Linear`].

use crate::nn::Linear;
use crate::{CpuDevice, Result, Tensor};

pub struct InterleavedLinear {
    weight: imp::Weight,
    in_features: usize,
    out_features: usize,
}

impl InterleavedLinear {
    /// Takes `linear`: its weight is copied into the layout and the plain copy is dropped with
    /// it, unless something else still holds that tensor.
    pub fn new(linear: Linear<f32, CpuDevice>) -> Result<Self> {
        let (out_features, in_features) = linear.weight().shape().dims2()?;
        if let Some(bias) = linear.bias()
            && bias.elem_count() != out_features
        {
            crate::bail!("bias {:?} does not match {out_features} outputs", bias.shape())
        }
        Ok(Self { weight: imp::Weight::new(linear)?, in_features, out_features })
    }

    pub fn in_features(&self) -> usize {
        self.in_features
    }

    pub fn out_features(&self) -> usize {
        self.out_features
    }

    /// Whether the weight is held as bf16, which it is when bf16 holds every value exactly.
    pub fn is_bf16(&self) -> bool {
        self.weight.is_bf16()
    }

    /// Bytes the weight and the bias take as stored.
    pub fn storage_size_in_bytes(&self) -> usize {
        self.weight.size_in_bytes()
    }

    /// The layer with its weight row-major again, and a bias of zeros if it had none.
    pub fn to_linear(&self) -> Result<Linear<f32, CpuDevice>> {
        let (weight, bias) = self.weight.row_major(self.out_features, self.in_features)?;
        let weight = Tensor::from_vec(weight, (self.out_features, self.in_features), &CpuDevice)?;
        let bias = Tensor::from_vec(bias, self.out_features, &CpuDevice)?;
        Ok(Linear::new(weight).with_bias(bias))
    }
}

impl crate::ModuleT for InterleavedLinear {
    type T = f32;
    type B = CpuDevice;

    /// `xs` is `[..., in_features]`; returns `[..., out_features]`.
    #[tracing::instrument(name = "interleaved-linear-forward", skip_all)]
    fn forward(&self, xs: &Tensor<f32, CpuDevice>) -> Result<Tensor<f32, CpuDevice>> {
        self.weight.forward(xs, self.out_features, self.in_features)
    }
}

/// Without a kernel for the layout, the plain layer.
#[cfg(not(target_arch = "aarch64"))]
mod imp {
    use crate::nn::Linear;
    use crate::{CpuDevice, Result, Tensor};

    pub(super) struct Weight(Linear<f32, CpuDevice>);

    impl Weight {
        pub(super) fn new(linear: Linear<f32, CpuDevice>) -> Result<Self> {
            Ok(Self(linear))
        }

        pub(super) fn is_bf16(&self) -> bool {
            false
        }

        pub(super) fn size_in_bytes(&self) -> usize {
            let bias = self.0.bias().map_or(0, |b| b.elem_count());
            (self.0.weight().elem_count() + bias) * size_of::<f32>()
        }

        pub(super) fn row_major(&self, n: usize, _k: usize) -> Result<(Vec<f32>, Vec<f32>)> {
            let bias = match self.0.bias() {
                Some(bias) => bias.storage()?.to_vec(),
                None => vec![0f32; n],
            };
            Ok((self.0.weight().storage()?.to_vec(), bias))
        }

        pub(super) fn forward(
            &self,
            xs: &Tensor<f32, CpuDevice>,
            _n: usize,
            _k: usize,
        ) -> Result<Tensor<f32, CpuDevice>> {
            self.0.forward(xs)
        }
    }
}

#[cfg(target_arch = "aarch64")]
mod imp {
    use crate::nn::Linear;
    use crate::{CpuDevice, Result, Shape, Tensor};
    use core::arch::aarch64::*;
    use std::array::from_fn;

    /// Outputs to a group: eight accumulators of four.
    const GROUP: usize = 32;

    pub(super) enum Weight {
        F32(Vec<f32>),
        Bf16(Vec<u16>),
    }

    impl Weight {
        pub(super) fn new(linear: Linear<f32, CpuDevice>) -> Result<Self> {
            let (n, k) = linear.weight().shape().dims2()?;
            let weight = linear.weight().storage()?;
            let bias = linear.bias().map(|b| b.storage()).transpose()?;
            let bias = bias.as_ref().map(|b| &b[..]);
            // As bf16 first, which is what a weight from a bf16 file takes. The copy reports
            // every bit it met: one in the low half of an f32 means bf16 lost something.
            let (stored, bits) = interleave::<u16>(&weight, bias, n, k);
            Ok(if bits & 0xffff == 0 {
                Self::Bf16(stored)
            } else {
                Self::F32(interleave(&weight, bias, n, k).0)
            })
        }

        pub(super) fn is_bf16(&self) -> bool {
            matches!(self, Self::Bf16(_))
        }

        pub(super) fn size_in_bytes(&self) -> usize {
            match self {
                Self::F32(w) => size_of_val(&w[..]),
                Self::Bf16(w) => size_of_val(&w[..]),
            }
        }

        pub(super) fn row_major(&self, n: usize, k: usize) -> Result<(Vec<f32>, Vec<f32>)> {
            Ok(match self {
                Self::F32(w) => deinterleave(w, n, k),
                Self::Bf16(w) => deinterleave(w, n, k),
            })
        }

        pub(super) fn forward(
            &self,
            xs: &Tensor<f32, CpuDevice>,
            n: usize,
            k: usize,
        ) -> Result<Tensor<f32, CpuDevice>> {
            let mut dims = xs.shape().dims().to_vec();
            if dims.pop() != Some(k) {
                crate::bail!("input {:?} does not end in {k} features", xs.shape())
            }
            dims.push(n);
            let shape = Shape::from(dims);
            let m = shape.elem_count() / n.max(1);
            let mut dst = vec![0f32; shape.elem_count()];
            {
                let xs = xs.storage()?;
                if xs.len() < m * k {
                    crate::bail!("input holds {} values, {m} rows of {k} need more", xs.len())
                }
                match self {
                    Self::F32(w) => matmul(w, &xs, &mut dst, m, n, k),
                    Self::Bf16(w) => matmul(w, &xs, &mut dst, m, n, k),
                }
            }
            Tensor::from_vec(dst, shape, &CpuDevice)
        }
    }

    /// A weight's element as it is stored: an f32, or the high half of one.
    trait Stored: Copy + Send + Sync + 'static {
        /// Elements that hold the [`GROUP`] f32 biases at the head of a group.
        const HEAD: usize;
        fn store(v: f32) -> Self;
        fn value(self) -> f32;
    }

    impl Stored for f32 {
        const HEAD: usize = GROUP;
        fn store(v: f32) -> Self {
            v
        }
        fn value(self) -> f32 {
            self
        }
    }

    impl Stored for u16 {
        const HEAD: usize = 2 * GROUP;
        fn store(v: f32) -> Self {
            (v.to_bits() >> 16) as u16
        }
        fn value(self) -> f32 {
            f32::from_bits((self as u32) << 16)
        }
    }

    /// Elements one group takes: its biases, then `k` steps of [`GROUP`] weights.
    fn group_len<S: Stored>(k: usize) -> usize {
        S::HEAD + GROUP * k
    }

    /// The groups of a row-major `[n, k]` weight, and the bits of all its values or-ed together.
    /// Outputs past `n` in the last group are zeros.
    fn interleave<S: Stored>(
        weight: &[f32],
        bias: Option<&[f32]>,
        n: usize,
        k: usize,
    ) -> (Vec<S>, u32) {
        let stride = group_len::<S>(k);
        let mut out = vec![S::store(0.0); n.div_ceil(GROUP) * stride];
        let mut bits = 0u32;
        for (g, group) in out.chunks_exact_mut(stride).enumerate() {
            let (head, body) = group.split_at_mut(S::HEAD);
            let (steps, _) = body.as_chunks_mut::<GROUP>();
            for i in 0..GROUP.min(n - g * GROUP) {
                let j = g * GROUP + i;
                if let Some(bias) = bias {
                    // SAFETY: the head holds `GROUP` f32s, in elements no more aligned than f32.
                    unsafe { (head.as_mut_ptr() as *mut f32).add(i).write_unaligned(bias[j]) };
                }
                // A weight row at a time: one sequential read, written within the group.
                for (step, v) in steps.iter_mut().zip(&weight[j * k..(j + 1) * k]) {
                    bits |= v.to_bits();
                    step[i] = S::store(*v);
                }
            }
        }
        (out, bits)
    }

    /// The row-major `[n, k]` weight and the `[n]` bias back out of the groups.
    fn deinterleave<S: Stored>(stored: &[S], n: usize, k: usize) -> (Vec<f32>, Vec<f32>) {
        let (mut weight, mut bias) = (vec![0f32; n * k], vec![0f32; n]);
        for (g, group) in stored.chunks_exact(group_len::<S>(k)).enumerate() {
            let (head, body) = group.split_at(S::HEAD);
            for i in 0..GROUP.min(n - g * GROUP) {
                let j = g * GROUP + i;
                // SAFETY: as in `interleave`.
                bias[j] = unsafe { (head.as_ptr() as *const f32).add(i).read_unaligned() };
                for t in 0..k {
                    weight[j * k + t] = body[t * GROUP + i].value();
                }
            }
        }
        (weight, bias)
    }

    /// Below this many multiply-adds a product runs on the calling thread.
    const PAR_WORK: usize = 1 << 16;

    trait Load: Stored {
        /// `V` vectors, `4 * V` consecutive weights, as f32.
        ///
        /// # Safety
        /// `p` addresses `4 * V` elements. For bf16, `V` is even.
        unsafe fn load<const V: usize>(p: *const Self) -> [float32x4_t; V];
    }

    impl Load for f32 {
        #[inline(always)]
        unsafe fn load<const V: usize>(p: *const f32) -> [float32x4_t; V] {
            from_fn(|i| unsafe { vld1q_f32(p.add(4 * i)) })
        }
    }

    impl Load for u16 {
        #[inline(always)]
        unsafe fn load<const V: usize>(p: *const u16) -> [float32x4_t; V] {
            let mut out = [unsafe { vdupq_n_f32(0.0) }; V];
            for i in 0..V / 2 {
                // A bf16 is the high half of an f32: widening it by 16 bits is the f32.
                unsafe {
                    let h = vld1q_u16(p.add(8 * i));
                    out[2 * i] = vreinterpretq_f32_u32(vshll_n_u16::<16>(vget_low_u16(h)));
                    out[2 * i + 1] = vreinterpretq_f32_u32(vshll_high_n_u16::<16>(h));
                }
            }
            out
        }
    }

    /// With three or four rows a group is computed a half at a time, and each half is walked
    /// in pieces of this many bytes before the other half takes the same piece, so that the
    /// group still comes from memory once, in order.
    const BLOCK_BYTES: usize = 8 * 1024;

    /// `steps` inputs of `R` rows of `x` into the accumulators of `4 * V` outputs, whose
    /// weights start at `w` and come every `GROUP` elements.
    ///
    /// The weights of a step are loaded before the multiply-adds that use them, which gives an
    /// in-order core the loads ahead of time and costs an out-of-order one nothing.
    ///
    /// # Safety
    /// `w` addresses `steps` steps of a group with `4 * V` weights left in each, and each
    /// `x[r]` `steps` floats.
    #[inline(always)]
    unsafe fn tile<S: Load, const R: usize, const V: usize>(
        mut w: *const S,
        x: [*const f32; R],
        steps: usize,
        acc: &mut [[float32x4_t; V]; R],
    ) {
        unsafe {
            let whole = steps / 4 * 4;
            let mut t = 0;
            while t < whole {
                let xv: [float32x4_t; R] = from_fn(|r| vld1q_f32(x[r].add(t)));
                macro_rules! step {
                    ($lane:literal) => {{
                        let b: [float32x4_t; V] = S::load(w);
                        for r in 0..R {
                            for v in 0..V {
                                acc[r][v] = vfmaq_laneq_f32::<$lane>(acc[r][v], b[v], xv[r]);
                            }
                        }
                        w = w.add(GROUP);
                    }};
                }
                step!(0);
                step!(1);
                step!(2);
                step!(3);
                t += 4;
            }
            for t in whole..steps {
                let b: [float32x4_t; V] = S::load(w);
                for r in 0..R {
                    let xs = *x[r].add(t);
                    for v in 0..V {
                        acc[r][v] = vfmaq_n_f32(acc[r][v], b[v], xs);
                    }
                }
                w = w.add(GROUP);
            }
        }
    }

    /// `R` rows against one group: the whole group in one walk for one or two rows, and a half
    /// at a time for more, which is as many accumulators as there are registers for.
    ///
    /// # Safety
    /// `group` addresses a whole group for `k` inputs, each `x[r]` `k` floats and each `out[r]`
    /// `GROUP` floats.
    #[inline(always)]
    unsafe fn rows<S: Load, const R: usize>(
        group: *const S,
        x: [*const f32; R],
        k: usize,
        out: [*mut f32; R],
    ) {
        unsafe {
            let bias = group as *const f32;
            let w = group.add(S::HEAD);
            if R <= 2 {
                let mut acc = [<f32 as Load>::load::<8>(bias); R];
                tile(w, x, k, &mut acc);
                for (row, out) in acc.iter().zip(out) {
                    for (v, sum) in row.iter().enumerate() {
                        vst1q_f32(out.add(4 * v), *sum);
                    }
                }
                return;
            }
            const HALF: usize = GROUP / 2;
            let mut lo = [<f32 as Load>::load::<4>(bias); R];
            let mut hi = [<f32 as Load>::load::<4>(bias.add(HALF)); R];
            // A multiple of four steps, so that every piece but the last is whole vectors of x.
            let piece = (BLOCK_BYTES / (GROUP * size_of::<S>())).max(4) / 4 * 4;
            let mut t = 0;
            while t < k {
                let steps = piece.min(k - t);
                let xt: [*const f32; R] = from_fn(|r| x[r].add(t));
                tile(w.add(t * GROUP), xt, steps, &mut lo);
                tile(w.add(t * GROUP + HALF), xt, steps, &mut hi);
                t += steps;
            }
            for r in 0..R {
                for (v, (lo, hi)) in lo[r].iter().zip(hi[r]).enumerate() {
                    vst1q_f32(out[r].add(4 * v), *lo);
                    vst1q_f32(out[r].add(HALF + 4 * v), hi);
                }
            }
        }
    }

    /// Groups `[g0, g1)` for all `m` rows.
    ///
    /// # Safety
    /// `w` addresses the groups of `n` outputs for `k` inputs, `x` `m * k` floats and `dst`
    /// `m * n` floats.
    unsafe fn groups<S: Load>(
        w: *const S,
        x: *const f32,
        dst: *mut f32,
        (m, n, k): (usize, usize, usize),
        (g0, g1): (usize, usize),
    ) {
        // A group that runs past `n` computes into here, and its valid outputs are copied out.
        let mut spill = [[0f32; GROUP]; 4];
        for g in g0..g1 {
            let group = unsafe { w.add(g * group_len::<S>(k)) };
            let j0 = g * GROUP;
            let valid = GROUP.min(n - j0);
            let mut i0 = 0;
            while i0 < m {
                let r = (m - i0).min(4);
                let xp = |i: usize| unsafe { x.add((i0 + i) * k) };
                let op = |i: usize, spill: &mut [[f32; GROUP]; 4]| {
                    if valid == GROUP {
                        unsafe { dst.add((i0 + i) * n + j0) }
                    } else {
                        spill[i].as_mut_ptr()
                    }
                };
                unsafe {
                    match r {
                        4 => rows::<S, 4>(group, from_fn(xp), k, from_fn(|i| op(i, &mut spill))),
                        3 => rows::<S, 3>(group, from_fn(xp), k, from_fn(|i| op(i, &mut spill))),
                        2 => rows::<S, 2>(group, from_fn(xp), k, from_fn(|i| op(i, &mut spill))),
                        _ => rows::<S, 1>(group, from_fn(xp), k, from_fn(|i| op(i, &mut spill))),
                    }
                    if valid < GROUP {
                        for (i, row) in spill.iter().enumerate().take(r) {
                            let out = dst.add((i0 + i) * n + j0);
                            std::ptr::copy_nonoverlapping(row.as_ptr(), out, valid);
                        }
                    }
                }
                i0 += r;
            }
        }
    }

    /// `dst[i, j] = bias[j] + sum_t x[i, t] * w[j, t]` for `m` rows of `x`.
    fn matmul<S: Load>(w: &[S], x: &[f32], dst: &mut [f32], m: usize, n: usize, k: usize) {
        let ngroups = n.div_ceil(GROUP);
        assert!(w.len() >= ngroups * group_len::<S>(k) && x.len() >= m * k && dst.len() >= m * n);
        // Addresses, so that the closure is `Sync` without a wrapper type.
        let (w, x, dst) = (w.as_ptr() as usize, x.as_ptr() as usize, dst.as_mut_ptr() as usize);
        let run = |g0: usize, g1: usize| {
            // SAFETY: the sizes asserted above, and pieces write disjoint columns of `dst`.
            unsafe { groups(w as *const S, x as *const f32, dst as *mut f32, (m, n, k), (g0, g1)) }
        };
        let work = m * n * k;
        if work < PAR_WORK {
            run(0, ngroups);
        } else {
            crate::threadpool::par_units_by(work, ngroups, 1, run);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ModuleT;

    fn data(n: usize, seed: u32) -> Vec<f32> {
        let mut state = seed;
        (0..n)
            .map(|_| {
                state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                (state >> 8) as f32 / (1u32 << 23) as f32 - 1.0
            })
            .collect()
    }

    fn linear(n: usize, k: usize, bias: bool, bf16: bool) -> Linear<f32, CpuDevice> {
        let mut w = data(n * k, (n * 31 + k) as u32);
        if bf16 {
            w.iter_mut().for_each(|v| *v = f32::from_bits(v.to_bits() & 0xffff_0000));
        }
        let l = Linear::new(Tensor::from_vec(w, (n, k), &CpuDevice).unwrap());
        if bias { l.with_bias(Tensor::from_vec(data(n, 77), n, &CpuDevice).unwrap()) } else { l }
    }

    fn input(m: usize, k: usize) -> Tensor<f32, CpuDevice> {
        Tensor::from_vec(data(m * k, (m * 7 + k) as u32), (m, k), &CpuDevice).unwrap()
    }

    // Shapes that take a padded last group, a `k` that is not a multiple of four, and every
    // row tile with rows left over.
    const SHAPES: [(usize, usize); 5] = [(32, 64), (64, 512), (40, 33), (7, 5), (100, 130)];
    const ROWS: [usize; 7] = [1, 2, 3, 4, 5, 7, 9];

    #[test]
    fn matches_linear() {
        for (n, k) in SHAPES {
            for (bias, bf16) in [(false, false), (true, false), (true, true)] {
                let plain = linear(n, k, bias, bf16);
                let packed = InterleavedLinear::new(linear(n, k, bias, bf16)).unwrap();
                assert_eq!(packed.is_bf16(), bf16 && cfg!(target_arch = "aarch64"));
                for m in ROWS {
                    let x = input(m, k);
                    let want = plain.forward(&x).unwrap().to_vec().unwrap();
                    let got = packed.forward(&x).unwrap();
                    assert_eq!(got.dims(), &[m, n]);
                    for (i, (g, w)) in got.to_vec().unwrap().iter().zip(&want).enumerate() {
                        let tol = 1e-4 * w.abs().max(1.0);
                        assert!((g - w).abs() <= tol, "n={n} k={k} m={m} at {i}: {g} vs {w}");
                    }
                }
            }
        }
    }

    /// Every output is its bias and then one chain of fused multiply-adds over the inputs in
    /// order: the same bits for any number of rows, pool size or storage.
    #[cfg(target_arch = "aarch64")]
    #[test]
    fn each_output_is_one_chain_in_order() {
        for (n, k) in SHAPES {
            for (bias, bf16) in [(false, false), (true, false), (true, true)] {
                let plain = linear(n, k, bias, bf16);
                let w = plain.weight().to_vec().unwrap();
                let b = plain.bias().map(|b| b.to_vec().unwrap()).unwrap_or(vec![0.0; n]);
                let packed = InterleavedLinear::new(plain).unwrap();
                for m in ROWS {
                    let x = input(m, k);
                    let xs = x.to_vec().unwrap();
                    let mut want = vec![0f32; m * n];
                    for i in 0..m {
                        for j in 0..n {
                            let mut acc = b[j];
                            for t in 0..k {
                                acc = w[j * k + t].mul_add(xs[i * k + t], acc);
                            }
                            want[i * n + j] = acc;
                        }
                    }
                    for threads in [1, 3] {
                        let pool =
                            rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
                        let got = pool.install(|| packed.forward(&x)).unwrap().to_vec().unwrap();
                        assert!(
                            got.iter().zip(&want).all(|(g, w)| g.to_bits() == w.to_bits()),
                            "n={n} k={k} m={m} bias={bias} bf16={bf16} threads={threads}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn round_trips_to_linear() {
        for (n, k) in SHAPES {
            for (bias, bf16) in [(false, false), (true, false), (true, true)] {
                let plain = linear(n, k, bias, bf16);
                let back = InterleavedLinear::new(linear(n, k, bias, bf16)).unwrap();
                let back = back.to_linear().unwrap();
                assert_eq!(plain.weight().to_vec().unwrap(), back.weight().to_vec().unwrap());
                let want = plain.bias().map(|b| b.to_vec().unwrap()).unwrap_or(vec![0.0; n]);
                assert_eq!(want, back.bias().unwrap().to_vec().unwrap());
            }
        }
    }

    /// bf16 is taken only when it loses nothing, and then halves the weight.
    #[cfg(target_arch = "aarch64")]
    #[test]
    fn bf16_only_when_exact() {
        let (n, k) = (64, 512);
        let f32_layer = InterleavedLinear::new(linear(n, k, true, false)).unwrap();
        let bf16_layer = InterleavedLinear::new(linear(n, k, true, true)).unwrap();
        assert!(!f32_layer.is_bf16() && bf16_layer.is_bf16());
        let bias = n * 4;
        assert_eq!(f32_layer.storage_size_in_bytes(), n * k * 4 + bias);
        assert_eq!(bf16_layer.storage_size_in_bytes(), n * k * 2 + bias);
        // One value that needs its low bits keeps the whole weight in f32.
        let mut w = linear(n, k, false, true).weight().to_vec().unwrap();
        w[n * k / 2] = f32::from_bits(w[n * k / 2].to_bits() | 1);
        let w = Tensor::from_vec(w, (n, k), &CpuDevice).unwrap();
        assert!(!InterleavedLinear::new(Linear::new(w)).unwrap().is_bf16());
    }

    #[test]
    fn rejects_a_wrong_input_width() {
        let packed = InterleavedLinear::new(linear(32, 64, false, false)).unwrap();
        assert!(packed.forward(&input(2, 48)).is_err());
    }
}
