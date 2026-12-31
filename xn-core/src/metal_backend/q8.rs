//! q8_0 weights on the Metal backend.
//!
//! A decode step is bound by reading the weights once they are large, and q8_0 holds a weight in
//! about a byte against two for bf16. A linear layer keeps its weight as q8_0 on the device: a
//! few rows, as at decode, are multiplied by the quants as they are, and more go through a dense
//! temporary and the matrix-matrix kernels.
//!
//! Weights are quantized as on the CPU, or taken from a GGUF's q8_0 blocks as they are.

use super::gemv_around::{self, Weight};
use super::{Device, Pc, WORKGROUP_SIZE, dtype_suffix};
use crate::nn::{Around, Linear, Path};
use crate::quantized::k_quants::QK8_0;
use crate::quantized::{GgmlDType, QTensor};
use crate::{Result, Tensor, WithDTypeF};
use half::f16;

/// Rows of input multiplied by the quants. Each row reads the weight again, so past a few the
/// dense temporary is cheaper.
const MAX_ROWS: usize = 16;

/// A linear layer with q8_0 weights.
pub struct Q8Linear<T: WithDTypeF> {
    /// `n * k` quants, the bits of an `i8` each.
    quants: Tensor<u8, Device>,
    /// `n * k / 32` scales.
    scales: Tensor<f16, Device>,
    n: usize,
    k: usize,
    bias: Option<Tensor<T, Device>>,
}

impl<T: WithDTypeF> Q8Linear<T> {
    fn new(weight: &QTensor, bias: Option<Tensor<T, Device>>, dev: &Device) -> Result<Self> {
        let (n, k) = weight.shape().dims2()?;
        if weight.dtype() != GgmlDType::Q8_0 || !k.is_multiple_of(QK8_0) {
            crate::bail!("metal q8_0: cannot take a {:?} weight, [{n}, {k}]", weight.dtype())
        }
        // A block is its f16 scale, then its quants.
        let (mut scales, mut quants) =
            (Vec::with_capacity(n * k / QK8_0), Vec::with_capacity(n * k));
        for block in weight.data()?.as_chunks::<{ 2 + QK8_0 }>().0 {
            scales.push(f16::from_le_bytes([block[0], block[1]]));
            quants.extend_from_slice(&block[2..]);
        }
        let quants = Tensor::from_vec(quants, n * k, dev)?;
        let scales = Tensor::from_vec(scales, n * k / QK8_0, dev)?;
        Ok(Self { quants, scales, n, k, bias })
    }

    /// The weight as a dense `(n, k)` matrix.
    pub fn dequantize(&self) -> Result<Tensor<T, Device>> {
        let dev = self.quants.device();
        let out = unsafe { Tensor::alloc_uninit((self.n, self.k), dev) }?;
        let len = self.n * self.k;
        let dt = dtype_suffix::<T>(dev, "dequant_q8")?;
        dev.dispatch(
            &format!("dequant_q8_{dt}"),
            &[self.quants.storage()?.buf(), self.scales.storage()?.buf(), out.storage_mut()?.buf()],
            &Pc::new().usize(len),
            (len as u32).div_ceil(WORKGROUP_SIZE),
        )?;
        Ok(out)
    }
}

impl<T: WithDTypeF> crate::ModuleT for Q8Linear<T> {
    type T = T;
    type B = Device;

    fn forward(&self, xs: &Tensor<T, Device>) -> Result<Tensor<T, Device>> {
        self.forward_around(xs, &Around::default())
    }

    fn forward_around(
        &self,
        xs: &Tensor<T, Device>,
        around: &Around<'_, T, Device>,
    ) -> Result<Tensor<T, Device>> {
        let fused = |xs: &Tensor<T, Device>, around: &Around<'_, T, Device>| {
            around.fuse(xs, self.bias.as_ref(), (self.n, self.k), |dst, x, around, m| {
                if m > MAX_ROWS {
                    return Ok(false);
                }
                let (quants, scales) = (self.quants.storage()?, self.scales.storage()?);
                let weight = Weight::Q8(quants.buf(), scales.buf());
                gemv_around::run(dst, x, weight, around, m, self.n, self.k)
            })
        };
        if let Some(ys) = fused(xs, around)? {
            return Ok(ys);
        }
        around.compose(xs, |xs| {
            if let Some(ys) = fused(xs, &Around::default())? {
                return Ok(ys);
            }
            let weight = self.dequantize()?;
            match &self.bias {
                Some(bias) => crate::ops::matmul_t_add_bias(xs, &weight, bias),
                None => crate::ops::matmul_t(xs, &weight),
            }
        })
    }
}

/// `BackendQ` with q8_0 weights for the linear layers and `T` for everything else.
#[derive(Clone, Copy)]
pub struct Q8<T: WithDTypeF>(std::marker::PhantomData<T>);

impl<T: WithDTypeF> crate::BackendQ for Q8<T> {
    type T = T;
    type B = Device;
    type LinearQ = Q8Linear<T>;

    /// Take a GGUF's q8_0 blocks as they are; quantize anything else.
    fn linear_load<V: std::borrow::Borrow<Path<Device>>>(
        vb: V,
        in_features: usize,
        out_features: usize,
    ) -> Result<Q8Linear<T>> {
        let vb = vb.borrow();
        match vb.qtensor("weight")? {
            Some(qt) if qt.dtype() == GgmlDType::Q8_0 => {
                if qt.shape().dims() != [out_features, in_features] {
                    crate::bail!(
                        "metal q8_0: weight is {:?}, expected [{out_features}, {in_features}]",
                        qt.shape()
                    )
                }
                // Weight only, like `nn::Linear::load`.
                Q8Linear::new(&qt, None, vb.device())
            }
            _ => Self::from_linear(Linear::load(vb, in_features, out_features)?),
        }
    }

    fn from_linear(l: Linear<T, Device>) -> Result<Q8Linear<T>> {
        let w = l.weight();
        let data: Vec<f32> = w.to_vec()?.into_iter().map(|v| v.to_f32()).collect();
        let weight = QTensor::quantize_f32(&data, w.shape(), GgmlDType::Q8_0)?;
        Q8Linear::new(&weight, l.bias().cloned(), w.device())
    }
}
