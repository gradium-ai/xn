use crate::inplace_ops::UnaryOp;
use crate::nn::LayerNorm;
use crate::{Backend, Result, Tensor, WithDTypeF};

/// What a model runs around a linear layer:
/// `residual + gate * activation(linear(modulate(norm(x))))`, each part optional.
///
/// Given to [`crate::ModuleT::forward_around`], which a backend may run as one kernel, for the
/// single rows of a decode step in particular. The result is that of running the parts one
/// after the other, up to the rounding between them.
pub struct Around<'a, T: WithDTypeF, B: Backend> {
    /// The norm of the input.
    pub norm: Option<&'a LayerNorm<T, B>>,
    /// adaLN's `[shift, scale, ..]` for the normalized input. Read only with `norm`.
    pub modulate: Option<&'a Tensor<T, B>>,
    pub activation: Option<UnaryOp>,
    /// Added to the output.
    pub residual: Option<&'a Tensor<T, B>>,
    /// adaLN's modulation and where its gate starts, which scales what is added to `residual`.
    /// Read only with `residual`.
    pub gate: Option<(&'a Tensor<T, B>, usize)>,
}

impl<T: WithDTypeF, B: Backend> Default for Around<'_, T, B> {
    fn default() -> Self {
        Self { norm: None, modulate: None, activation: None, residual: None, gate: None }
    }
}

impl<T: WithDTypeF, B: Backend> Around<'_, T, B> {
    /// Run the parts one after the other around `linear`.
    pub fn compose(
        &self,
        xs: &Tensor<T, B>,
        linear: impl FnOnce(&Tensor<T, B>) -> Result<Tensor<T, B>>,
    ) -> Result<Tensor<T, B>> {
        let ys = match (self.norm, self.modulate) {
            (None, _) => linear(xs)?,
            (Some(norm), None) => linear(&norm.forward(xs)?)?,
            (Some(norm), Some(ada)) => linear(&norm.forward_modulate(xs, ada)?)?,
        };
        let ys = match self.activation {
            Some(op) => {
                let out = unsafe { Tensor::alloc_uninit(ys.shape().clone(), ys.device()) }?;
                out.unary_(&ys, op)?;
                out
            }
            None => ys,
        };
        let Some(residual) = self.residual else { return Ok(ys) };
        let Some((ada, offset)) = self.gate else { return residual.add(&ys) };
        if let Some(out) = residual.gated_residual(&ys, ada, offset)? {
            return Ok(out);
        }
        let width = ys.dim(crate::D::Minus1)?;
        let gate = ada.narrow(crate::D::Minus1, offset..offset + width)?.contiguous()?;
        residual.add(&gate.broadcast_mul(&ys)?)
    }
}
