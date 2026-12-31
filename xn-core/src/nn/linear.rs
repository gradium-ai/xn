use crate::nn::Around;
use crate::nn::var_builder::Path;
use crate::{Backend, Result, Tensor, WithDTypeF};

/// A linear layer, `x @ weight^T + bias`.
///
/// The weight is treated as a model parameter: on the CPU, the gemm keeps it packed between
/// calls instead of packing it on every call. Do not write it in place once the layer has run.
///
/// Each thread that runs part of the product keeps its own packed copy, and dropping the layer
/// does not release it: copies are held until their thread exits. `GEMM_PACKED_LHS_CACHE_MB`
/// caps what is held across the process (256 by default; past it, products pack per call as
/// before), and `GEMM_PACKED_LHS_CACHE_MB=0` turns the cache off.
pub struct Linear<T: WithDTypeF, B: Backend> {
    weight: Tensor<T, B>,
    bias: Option<Tensor<T, B>>,
}

impl<T: WithDTypeF, B: Backend> Linear<T, B> {
    pub fn new(weight: Tensor<T, B>) -> Self {
        Self { weight, bias: None }
    }

    pub fn weight(&self) -> &Tensor<T, B> {
        &self.weight
    }

    pub fn bias(&self) -> Option<&Tensor<T, B>> {
        self.bias.as_ref()
    }

    pub fn with_bias(self, bias: Tensor<T, B>) -> Self {
        Self { bias: Some(bias), ..self }
    }

    pub fn load<V: std::borrow::Borrow<Path<B>>>(
        vb: V,
        in_features: usize,
        out_features: usize,
    ) -> Result<Self> {
        let vb = vb.borrow();
        let weight = vb.tensor("weight", (out_features, in_features))?;
        Ok(Self::new(weight))
    }

    pub fn load_b<V: std::borrow::Borrow<Path<B>>>(
        vb: V,
        in_features: usize,
        out_features: usize,
    ) -> Result<Self> {
        let vb = vb.borrow();
        let weight = vb.tensor("weight", (out_features, in_features))?;
        let bias = vb.tensor("bias", (out_features,))?;
        Ok(Self::new(weight).with_bias(bias))
    }

    pub fn load_o<V: std::borrow::Borrow<Path<B>>>(
        vb: V,
        in_features: usize,
        out_features: usize,
        bias: bool,
    ) -> Result<Self> {
        let vb = vb.borrow();
        let weight = vb.tensor("weight", (out_features, in_features))?;
        let slf = Self::new(weight);
        if bias {
            let bias = vb.tensor("bias", (out_features,))?;
            Ok(slf.with_bias(bias))
        } else {
            Ok(slf)
        }
    }

    pub fn forward<X: crate::TensorOrView<T, B>>(&self, x: &X) -> Result<Tensor<T, B>> {
        // weight: (out_features, in_features)
        // x: (..., in_features)
        // output: (..., out_features)
        // The weight is a parameter, so the CPU gemm may keep it packed across calls.
        let len = self.weight.elem_count();
        let parameter = crate::cpu_backend::parameter::<T, _>(&*self.weight.storage()?, len);
        match &self.bias {
            Some(bias) => gemm::packed_cache::with_constant(parameter, || {
                crate::ops::matmul_t_add_bias(x, &self.weight, bias)
            }),
            None => gemm::packed_cache::with_constant(parameter, || {
                crate::ops::matmul_t(x, &self.weight)
            }),
        }
    }

    /// [`Self::forward`] with the operations around it, as one kernel where the backend has one.
    pub fn forward_around(
        &self,
        xs: &Tensor<T, B>,
        around: &Around<'_, T, B>,
    ) -> Result<Tensor<T, B>> {
        let (n, k) = self.weight.dims2()?;
        let fused = around.fuse(xs, self.bias.as_ref(), (n, k), |dst, x, around, m| {
            B::gemv_around(dst, x, &*self.weight.storage()?, around, m, n, k)
        })?;
        match fused {
            Some(ys) => Ok(ys),
            None => around.compose(xs, |xs| self.forward(xs)),
        }
    }

    pub fn device(&self) -> &B {
        self.weight.device()
    }
}

impl<T: WithDTypeF, B: Backend> crate::ModuleT for Linear<T, B> {
    type T = T;
    type B = B;
    fn forward(&self, xs: &Tensor<Self::T, Self::B>) -> Result<Tensor<Self::T, Self::B>> {
        self.forward(xs)
    }
    fn forward_around(&self, xs: &Tensor<T, B>, around: &Around<'_, T, B>) -> Result<Tensor<T, B>> {
        self.forward_around(xs, around)
    }
}
