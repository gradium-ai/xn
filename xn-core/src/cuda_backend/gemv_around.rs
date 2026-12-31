//! One row through a weight matrix, fused with the operations around the product: the host side
//! of `gemv_around` in `reduce.cu`.

use super::{PTXModule, Storage, kernel_name};
use crate::backend::GemvAround;
use crate::inplace_ops::UnaryOp;
use crate::{DType, Result, WithDTypeF};
use cudarc::driver::{CudaSlice, LaunchConfig, PushKernelArg};
use half::f16;

/// Values of a row a lane reads at a time, and the warps of a block with the rows of the weight
/// each takes; must match the kernel.
const LANE_VALUES: usize = 16;
const WARPS: usize = 4;
const WARP_ROWS: usize = 2;
/// The widest normalized row, in rounds of 32 lanes: the largest instantiation of the kernel.
const MAX_ROUNDS: usize = 4;

/// An `[n, k]` weight.
pub(super) enum Weight<'a, T: WithDTypeF> {
    Dense(&'a Storage<T>),
    /// The quants, and a scale for every 32 of them.
    Q8(&'a CudaSlice<i8>, &'a CudaSlice<f16>),
}

/// Launch the product. False when the shapes or operations are not among those the kernel has.
pub(super) fn run<T: WithDTypeF>(
    dst: &mut Storage<T>,
    x: &Storage<T>,
    weight: Weight<'_, T>,
    around: &GemvAround<'_, Storage<T>>,
    m: usize,
    n: usize,
    k: usize,
) -> Result<bool> {
    let activation = match around.activation {
        None => 0,
        Some(UnaryOp::GeluErf) => 1 << 4,
        Some(UnaryOp::Silu) => 1 << 5,
        Some(_) => return Ok(false),
    };
    let (multiple, format) = match weight {
        Weight::Dense(_) => (LANE_VALUES, "gemv_around"),
        Weight::Q8(..) => (32, "gemv_around_q8"),
    };
    let rounds = match around.norm {
        None => 0,
        Some(_) => k.div_ceil(32 * LANE_VALUES).next_power_of_two(),
    };
    if m != 1
        || n == 0
        || k == 0
        || !k.is_multiple_of(multiple)
        || rounds > MAX_ROUNDS
        || n > i32::MAX as usize
        || k > i32::MAX as usize
        || !matches!(T::DTYPE, DType::F32 | DType::F16 | DType::BF16)
    {
        return Ok(false);
    }
    let kernel = format!("{}_r{rounds}", kernel_name::<T>(format));
    let func = dst.device.get_func(&kernel, PTXModule::Reduce)?;
    let flags = i32::from(around.modulate.is_some())
        | i32::from(around.bias.is_some()) << 1
        | i32::from(around.residual.is_some()) << 2
        | i32::from(around.gate.is_some()) << 3
        | activation;
    let eps = around.norm.map_or(0.0, |(.., eps)| eps);
    let cfg = LaunchConfig {
        grid_dim: (n.div_ceil(WARPS * WARP_ROWS) as u32, 1, 1),
        block_dim: (32 * WARPS as u32, 1, 1),
        shared_mem_bytes: 0,
    };
    let (n, k) = (n as i32, k as i32);
    // The kernel never reads the operand of a part that is left out: any valid pointer will do.
    let gate = around.gate.map_or(x.data.slice(..), |(ada, offset)| ada.data.slice(offset..));

    let mut args = dst.device.stream.launch_builder(&func);
    args.arg(&x.data);
    match weight {
        Weight::Dense(w) => {
            args.arg(&w.data);
            args.arg(&x.data);
        }
        Weight::Q8(quants, scales) => {
            args.arg(quants);
            args.arg(scales);
        }
    }
    args.arg(around.norm.map_or(&x.data, |(w, ..)| &w.data));
    args.arg(around.norm.map_or(&x.data, |(_, b, _)| &b.data));
    args.arg(around.modulate.map_or(&x.data, |s| &s.data));
    args.arg(around.bias.map_or(&x.data, |s| &s.data));
    args.arg(around.residual.map_or(&x.data, |s| &s.data));
    args.arg(&gate);
    args.arg(&mut dst.data);
    args.arg(&n);
    args.arg(&k);
    args.arg(&flags);
    args.arg(&eps);
    unsafe { args.launch(cfg) }?;
    Ok(true)
}
