use crate::backend::GemvAround;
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
    /// Read only with `residual`. One dimension, such as a layer scale's, serves every row.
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

    /// Allocate the output of `xs` through an `[n, k]` layer and hand the storages to `run`,
    /// with the number of rows. `None` when the parts do not have the shapes the fused form
    /// takes, or when `run` returns false.
    pub(crate) fn fuse(
        &self,
        xs: &Tensor<T, B>,
        bias: Option<&Tensor<T, B>>,
        (n, k): (usize, usize),
        run: impl FnOnce(
            &mut B::Storage<T>,
            &B::Storage<T>,
            &GemvAround<'_, B::Storage<T>>,
            usize,
        ) -> Result<bool>,
    ) -> Result<Option<Tensor<T, B>>> {
        let Some((&last, lead)) = xs.dims().split_last() else { return Ok(None) };
        let norm = match self.norm {
            None => None,
            Some(norm) => match norm.standard() {
                Some(norm) => Some(norm),
                None => return Ok(None),
            },
        };
        let modulate = self.modulate.filter(|_| norm.is_some());
        let gate = self.gate.filter(|_| self.residual.is_some());
        // Rows laid out as those of `xs`, of any width.
        let row = |t: &Tensor<T, B>| {
            t.dims().split_last().filter(|(_, l)| *l == lead).map(|(&width, _)| width)
        };
        let mut ada_stride = None;
        for (ada, end) in
            modulate.map(|a| (a, 2 * k)).into_iter().chain(gate.map(|(a, offset)| (a, offset + n)))
        {
            let stride = match row(ada) {
                Some(w) if w >= end => w,
                // One row for all of them.
                _ if ada.rank() == 1 && ada.elem_count() >= end => 0,
                _ => return Ok(None),
            };
            if *ada_stride.get_or_insert(stride) != stride {
                return Ok(None);
            }
        }
        if last != k
            || norm.is_some_and(|(w, b, _)| w.elem_count() != k || b.elem_count() != k)
            || bias.is_some_and(|b| b.elem_count() != n)
            || self.residual.is_some_and(|r| row(r) != Some(n))
        {
            return Ok(None);
        }
        let m = lead.iter().product();
        let mut out_dims = lead.to_vec();
        out_dims.push(n);
        let out: Tensor<T, B> = unsafe { Tensor::alloc_uninit(out_dims, xs.device()) }?;
        fn storage<T: WithDTypeF, B: Backend>(
            t: Option<&Tensor<T, B>>,
        ) -> Result<Option<std::sync::RwLockReadGuard<'_, B::Storage<T>>>> {
            t.map(|t| t.storage()).transpose()
        }
        let done = {
            let norm_w = storage(norm.map(|(w, ..)| w))?;
            let norm_b = storage(norm.map(|(_, b, _)| b))?;
            let modulate = storage(modulate)?;
            let bias = storage(bias)?;
            let residual = storage(self.residual)?;
            let gate_ada = storage(gate.map(|(ada, _)| ada))?;
            let around = GemvAround {
                norm: match (&norm_w, &norm_b, norm) {
                    (Some(w), Some(b), Some((.., eps))) => Some((&**w, &**b, eps)),
                    _ => None,
                },
                modulate: modulate.as_deref(),
                bias: bias.as_deref(),
                activation: self.activation,
                residual: residual.as_deref(),
                gate: gate_ada.as_deref().zip(gate.map(|(_, offset)| offset)),
                ada_stride: ada_stride.unwrap_or(0),
            };
            run(&mut *out.storage_mut()?, &*xs.storage()?, &around, m)?
        };
        Ok(done.then_some(out))
    }
}
