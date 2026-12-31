use crate::nn::var_builder::Path;
use crate::{Backend, Result, Tensor, WithDTypeF};

pub struct RmsNorm<T: WithDTypeF, B: Backend> {
    weight: Tensor<T, B>,
    eps: f32,
}

impl<T: WithDTypeF, B: Backend> RmsNorm<T, B> {
    pub fn new(weight: Tensor<T, B>, eps: f32) -> Self {
        Self { weight, eps }
    }

    pub fn load<V: std::borrow::Borrow<Path<B>>>(vb: V, dim: usize, eps: f32) -> Result<Self> {
        let vb = vb.borrow();
        let weight = vb.tensor("weight", (dim,))?;
        Ok(Self::new(weight, eps))
    }

    pub fn forward(&self, x: &Tensor<T, B>) -> Result<Tensor<T, B>> {
        x.rms_norm(&self.weight, self.eps)
    }

    pub fn device(&self) -> &B {
        self.weight.device()
    }
}

pub struct LayerNorm<T: WithDTypeF, B: Backend> {
    weight: Tensor<T, B>,
    bias: Tensor<T, B>,
    hidden_size: usize,
    remove_mean: bool,
    unbiased: bool,
    eps: f32,
}

impl<T: WithDTypeF, B: Backend> LayerNorm<T, B> {
    pub fn new(weight: Tensor<T, B>, bias: Tensor<T, B>, eps: f32) -> Result<Self> {
        let hidden_size = weight.dims1()?;
        Ok(Self { weight, bias, eps, hidden_size, unbiased: false, remove_mean: true })
    }

    pub fn remove_mean(mut self, remove_mean: bool) -> Self {
        self.remove_mean = remove_mean;
        self
    }

    pub fn unbiased(mut self, unbiased: bool) -> Self {
        self.unbiased = unbiased;
        self
    }

    pub fn load<V: std::borrow::Borrow<Path<B>>>(vb: V, dim: usize, eps: f32) -> Result<Self> {
        let vb = vb.borrow();
        let weight = vb.tensor("weight", (dim,))?;
        let bias = vb.tensor("bias", (dim,))?;
        Self::new(weight, bias, eps)
    }

    pub fn forward(&self, x: &Tensor<T, B>) -> Result<Tensor<T, B>> {
        let ln = x.layer_norm_rm(&self.weight, &self.bias, self.eps, self.remove_mean)?;
        let ln = if self.unbiased {
            let hidden_size = self.hidden_size;
            let s = T::from_f32(((hidden_size - 1) as f32 / hidden_size as f32).sqrt());
            ln.scale(s)?
        } else {
            ln
        };
        Ok(ln)
    }

    /// The weight, bias and epsilon, unless a non-standard norm option is set.
    #[allow(clippy::type_complexity)]
    pub(crate) fn standard(&self) -> Option<(&Tensor<T, B>, &Tensor<T, B>, f32)> {
        (self.remove_mean && !self.unbiased).then_some((&self.weight, &self.bias, self.eps))
    }

    /// Fused `self.forward(x) * (1 + scale) + shift`, reading `shift = ada[..., 0..C]` and
    /// `scale = ada[..., C..2*C]` without splitting `ada`. Falls back to unfused ops if the
    /// backend does not implement `layer_norm_modulate` or if non-standard norm options are set.
    pub fn forward_modulate(&self, x: &Tensor<T, B>, ada: &Tensor<T, B>) -> Result<Tensor<T, B>> {
        if self.remove_mean
            && !self.unbiased
            && let Some(out) = x.layer_norm_modulate(&self.weight, &self.bias, ada, self.eps)?
        {
            return Ok(out);
        }
        let channels = x.dim(crate::D::Minus1)?;
        let shift = ada.narrow(crate::D::Minus1, 0..channels)?.contiguous()?;
        let scale = ada.narrow(crate::D::Minus1, channels..2 * channels)?.contiguous()?;
        let ln = self.forward(x)?;
        let one_plus_scale = scale.add_scalar(T::from_f32(1.0))?;
        ln.broadcast_mul(&one_plus_scale)?.broadcast_add(&shift)
    }

    pub fn device(&self) -> &B {
        self.weight.device()
    }
}
