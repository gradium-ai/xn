//! Rows through a weight matrix, fused with the operations around the product: the host side of
//! `gemv_around.metal`.

use super::{Buf, Device, Pc, Storage, dtype_suffix, mtlerr};
use crate::backend::GemvAround;
use crate::inplace_ops::UnaryOp;
use crate::{Result, WithDTypeF};

/// Input quads a lane can normalize; must match `GA_MAX_ROUNDS` in the kernel.
const MAX_ROUNDS: usize = 16;
/// Simdgroups of a threadgroup, each computing one output.
const SIMDGROUPS: usize = 4;

/// An `[n, k]` weight.
pub(super) enum Weight<'a, T: WithDTypeF> {
    Dense(&'a Storage<T>),
    /// The quants, then a scale for every 32 of them.
    Q8(Buf<'a>, Buf<'a>),
}

/// One compiled form of the kernel: the storage dtype and the function constants.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub(super) struct Variant {
    library: usize,
    k: u32,
    norm: bool,
    modulate: bool,
    bias: bool,
    activation: u32,
    residual: bool,
    gate: bool,
    q8: bool,
}

impl Device {
    fn gemv_around_pipeline(&self, v: Variant) -> Result<metal::ComputePipelineState> {
        let mut cache = self.gemv_around_pipelines.lock().unwrap();
        if let Some(p) = cache.get(&v) {
            return Ok(p.clone());
        }
        let constants = metal::FunctionConstantValues::new();
        let uint = |i: u64, v: u32| {
            let v = &v as *const u32 as *const std::ffi::c_void;
            constants.set_constant_value_at_index(v, metal::MTLDataType::UInt, i)
        };
        let flag = |i: u64, v: bool| {
            let v = &v as *const bool as *const std::ffi::c_void;
            constants.set_constant_value_at_index(v, metal::MTLDataType::Bool, i)
        };
        uint(0, v.k);
        flag(1, v.norm);
        flag(2, v.modulate);
        flag(3, v.bias);
        uint(4, v.activation);
        flag(5, v.residual);
        flag(6, v.gate);
        flag(7, v.q8);
        let function = self.libraries[v.library]
            .get_function("gemv_around", Some(constants))
            .map_err(mtlerr("gemv_around"))?;
        let pipeline = self
            .device
            .new_compute_pipeline_state_with_function(&function)
            .map_err(mtlerr("gemv_around pipeline"))?;
        cache.insert(v, pipeline.clone());
        Ok(pipeline)
    }
}

/// Record the product. False when the shapes or operations are not among those the kernel has.
pub(super) fn run<T: WithDTypeF>(
    dst: &Storage<T>,
    x: &Storage<T>,
    weight: Weight<'_, T>,
    around: &GemvAround<'_, Storage<T>>,
    m: usize,
    n: usize,
    k: usize,
) -> Result<bool> {
    let activation = match around.activation {
        None => 0,
        Some(UnaryOp::GeluErf) => 1,
        Some(UnaryOp::Silu) => 2,
        Some(_) => return Ok(false),
    };
    let q8 = matches!(weight, Weight::Q8(..));
    if m == 0
        || n == 0
        || !k.is_multiple_of(if q8 { 32 } else { 4 })
        || (around.norm.is_some() && k > MAX_ROUNDS * 128)
        || (around.modulate.is_some() && around.gate.is_some())
    {
        return Ok(false);
    }
    let dev = &dst.device;
    let library = match dtype_suffix::<T>(dev, "gemv_around")? {
        "f32" => 0,
        "f16" => 1,
        _ => 2,
    };
    let pipeline = dev.gemv_around_pipeline(Variant {
        library,
        k: k as u32,
        norm: around.norm.is_some(),
        modulate: around.modulate.is_some(),
        bias: around.bias.is_some(),
        activation,
        residual: around.residual.is_some(),
        gate: around.gate.is_some(),
        q8,
    })?;
    let (gate_offset, eps) =
        (around.gate.map_or(0, |(_, o)| o), around.norm.map_or(0.0, |(.., eps)| eps));
    let push = Pc::new().usize(n).usize(around.ada_stride).usize(gate_offset).f32(eps);
    let (w, scales) = match weight {
        Weight::Dense(w) => (w.buf(), None),
        Weight::Q8(quants, scales) => (quants, Some(scales)),
    };
    let ada = around.modulate.or(around.gate.map(|(ada, _)| ada));
    let buffers = [
        Some(x.buf()),
        Some(w),
        around.norm.map(|(w, ..)| w.buf()),
        around.norm.map(|(_, b, _)| b.buf()),
        ada.map(|a| a.buf()),
        around.bias.map(|b| b.buf()),
        around.residual.map(|r| r.buf()),
        Some(dst.buf()),
        scales,
    ];

    let mut ctx = dev.ctx.lock().unwrap();
    let seq = dev.open_seq(&ctx);
    let enc = dev.compute_encoder(&mut ctx)?;
    enc.set_compute_pipeline_state(&pipeline);
    for (i, buffer) in buffers.iter().enumerate() {
        if let Some(buffer) = buffer {
            enc.set_buffer(i as u64, Some(buffer.used_in(seq)), 0);
        }
    }
    let push = push.as_slice();
    enc.set_bytes(buffers.len() as u64, push.len() as u64, push.as_ptr() as *const _);
    // Never a threadgroup wider than the output.
    let simdgroups = SIMDGROUPS.min(n);
    enc.dispatch_thread_groups(
        metal::MTLSize::new(n.div_ceil(simdgroups) as u64, m as u64, 1),
        metal::MTLSize::new(32 * simdgroups as u64, 1, 1),
    );
    ctx.n_dispatches += 1;
    if dev.profile_mode == 1 {
        dev.profile_flush(&mut ctx, format!("gemv_around (m={m}, n={n}, k={k})"))?;
    } else {
        dev.maybe_submit(&mut ctx)?;
    }
    Ok(true)
}
