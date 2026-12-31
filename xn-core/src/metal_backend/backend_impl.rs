// Included from `mod.rs`. Implements the `Backend` trait for the Metal
// `Device`, plus host fallbacks for non-float data-movement ops.

/// Convert a float-typed scalar value to `f32`. Only called on the GPU path,
/// where `float_suffix` has already restricted `T` to {f32, f16, bf16}.
fn scalar_to_f32<T: WithDType>(v: T) -> f32 {
    match T::DTYPE {
        DType::F32 => unsafe { *(&v as *const T as *const f32) },
        DType::F16 => unsafe { (*(&v as *const T as *const half::f16)).to_f32() },
        DType::BF16 => unsafe { (*(&v as *const T as *const half::bf16)).to_f32() },
        d => unreachable!("scalar_to_f32 on non-float dtype {d:?}"),
    }
}

impl crate::Backend for Device {
    type Storage<T: WithDType> = Storage<T>;

    fn name(&self) -> String {
        format!("Metal ({})", self.device_name)
    }

    fn synchronize(&self) -> Result<()> {
        // Submit any pending batch and wait for it.
        self.flush("synchronize")
    }

    fn is_async(&self) -> bool {
        true
    }

    fn flush_async(&self) {
        self.submit_async();
    }

    fn storage_len<T: WithDType>(storage: &Self::Storage<T>) -> usize {
        storage.len
    }

    unsafe fn alloc_uninit<T: WithDType>(len: usize, dev: &Self) -> Result<Self::Storage<T>> {
        let (buffer, ptr, class) = dev.alloc_buffer(len * T::BYTE_SIZE)?;
        Ok(Storage {
            buffer,
            ptr,
            len,
            class,
            gpu_seq: std::sync::atomic::AtomicU64::new(0),
            device: dev.clone(),
            _t: PhantomData,
        })
    }

    fn from_vec<T: WithDType>(v: Vec<T>, dev: &Self) -> Result<Self::Storage<T>> {
        let len = v.len();
        let storage = unsafe { Self::alloc_uninit::<T>(len, dev)? };
        unsafe {
            std::ptr::copy_nonoverlapping(v.as_ptr() as *const u8, storage.ptr, len * T::BYTE_SIZE);
        }
        Ok(storage)
    }

    fn fill<T: WithDType>(dst: &mut Self::Storage<T>, elem: T, len: usize) -> Result<()> {
        // Values whose bytes are all identical (zeros for every dtype) fill
        // on the GPU as a blit, keeping the batch pipeline intact. Anything
        // else drains the pipeline and fills from the host.
        let elem_bytes =
            unsafe { std::slice::from_raw_parts(&elem as *const T as *const u8, T::BYTE_SIZE) };
        if elem_bytes.iter().all(|&b| b == elem_bytes[0]) {
            return dst.device.record_fill(dst.buf(), elem_bytes[0], len * T::BYTE_SIZE);
        }
        dst.flush_if_used("host fill")?;
        dst.as_mut_slice()[..len].fill(elem);
        Ok(())
    }

    fn rand_uniform(dst: &mut Self::Storage<f32>, len: usize, lo: f32, up: f32) -> Result<()> {
        dst.flush_if_used("rand_uniform")?;
        let range = up - lo;
        for v in dst.as_mut_slice()[..len].iter_mut() {
            *v = rand::random::<f32>() * range + lo;
        }
        Ok(())
    }

    fn randn(dst: &mut Self::Storage<f32>, len: usize, mean: f32, std: f32) -> Result<()> {
        use rand_distr::Distribution;
        let distr = match rand_distr::Normal::<f32>::new(mean, std) {
            Ok(d) => d,
            Err(e) => crate::bail!("failed to create normal distribution for randn: {e}"),
        };
        dst.flush_if_used("randn")?;
        let mut rng = rand::rng();
        for v in dst.as_mut_slice()[..len].iter_mut() {
            *v = distr.sample(&mut rng);
        }
        Ok(())
    }

    fn copy<T: WithDType>(dst: &mut Self::Storage<T>, src: &Self::Storage<T>, len: usize) -> Result<()> {
        // Recorded as a GPU blit so it stays in the batch.
        dst.device.record_copy(dst.buf(), src.buf(), len * T::BYTE_SIZE)
    }

    fn to_dtype<T: WithDType, U: WithDType>(
        dst: &mut Self::Storage<U>,
        src: &Self::Storage<T>,
        len: usize,
    ) -> Result<()> {
        // Same-dtype conversion is a plain buffer copy; everything else runs
        // as a GPU cast kernel. Nothing drains the pipeline. The float->int
        // kernels follow the host `as` semantics (truncate, saturate,
        // NaN -> 0).
        if T::DTYPE == U::DTYPE {
            return src.device.record_copy(dst.buf(), src.buf(), len * T::BYTE_SIZE);
        }
        let (s, d) = (any_suffix::<T>(), any_suffix::<U>());
        let push = Pc::new().usize(len);
        src.device.dispatch(
            &format!("cast_{s}_{d}"),
            &[src.buf(), dst.buf()],
            &push,
            div_ceil(len, WORKGROUP_SIZE),
        )
    }

    fn data<T: WithDType>(src: &Self::Storage<T>, len: usize) -> Result<std::borrow::Cow<'_, [T]>> {
        src.flush_if_used("readback")?;
        Ok(std::borrow::Cow::Owned(src.as_slice()[..len].to_vec()))
    }

    fn inplace_unary<T: WithDTypeF>(dst: &mut Self::Storage<T>, len: usize, op: UnaryOp) -> Result<()> {
        let dt = dtype_suffix::<T>(&dst.device, "inplace_unary")?;
        let (code, alpha) = unary_op_code(op);
        let push = Pc::new().usize(len).u32(code).f32(alpha);
        dst.device.dispatch(
            &format!("unary_{dt}"),
            &[dst.buf(), dst.buf()],
            &push,
            div_ceil(len, WORKGROUP_SIZE),
        )
    }

    fn unary<T: WithDTypeF>(
        dst: &mut Self::Storage<T>,
        src: &Self::Storage<T>,
        len: usize,
        op: UnaryOp,
    ) -> Result<()> {
        let dt = dtype_suffix::<T>(&dst.device, "unary")?;
        let (code, alpha) = unary_op_code(op);
        let push = Pc::new().usize(len).u32(code).f32(alpha);
        dst.device.dispatch(
            &format!("unary_{dt}"),
            &[src.buf(), dst.buf()],
            &push,
            div_ceil(len, WORKGROUP_SIZE),
        )
    }

    fn bin_assign<T: WithDType>(
        dst: &mut Self::Storage<T>,
        s: &Self::Storage<T>,
        len: usize,
        op: BinaryOp,
    ) -> Result<()> {
        let dt = any_suffix::<T>();
        let push = Pc::new().usize(len).u32(binary_op_code(op));
        dst.device.dispatch(
            &format!("binary_{dt}"),
            &[dst.buf(), s.buf(), dst.buf()],
            &push,
            div_ceil(len, WORKGROUP_SIZE),
        )
    }

    fn binary<T: WithDType>(
        dst: &mut Self::Storage<T>,
        lhs: &Self::Storage<T>,
        rhs: &Self::Storage<T>,
        len: usize,
        op: BinaryOp,
    ) -> Result<()> {
        let dt = any_suffix::<T>();
        let push = Pc::new().usize(len).u32(binary_op_code(op));
        dst.device.dispatch(
            &format!("binary_{dt}"),
            &[lhs.buf(), rhs.buf(), dst.buf()],
            &push,
            div_ceil(len, WORKGROUP_SIZE),
        )
    }

    fn scale_add<T: WithDType>(
        dst: &mut Self::Storage<T>,
        src: &Self::Storage<T>,
        scale: T,
        add: T,
        len: usize,
    ) -> Result<()> {
        if add == T::zero() && scale == T::one() {
            return Self::copy(dst, src, len);
        }
        if let Some(dt) = float_suffix::<T>(&dst.device) {
            let push = Pc::new().usize(len).f32(scalar_to_f32(scale)).f32(scalar_to_f32(add));
            dst.device.dispatch(
                &format!("scale_add_{dt}"),
                &[src.buf(), dst.buf()],
                &push,
                div_ceil(len, WORKGROUP_SIZE),
            )
        } else {
            dst.device.flush("host scale_add")?;
            let s = src.as_slice()[..len].to_vec();
            for (d, sv) in dst.as_mut_slice()[..len].iter_mut().zip(s) {
                *d = sv * scale + add;
            }
            Ok(())
        }
    }

    fn transpose<T: WithDType>(
        dst: &mut Self::Storage<T>,
        src: &Self::Storage<T>,
        dim1: usize,
        dim2: usize,
        dims: &[usize],
    ) -> Result<()> {
        let numel: usize = dims.iter().product();
        if dim1 == dim2 || dims.iter().filter(|v| **v != 1).count() <= 1 {
            return Self::copy(dst, src, numel);
        }
        let (dim1, dim2) = (usize::min(dim1, dim2), usize::max(dim1, dim2));
        let d_i: usize = dims[..dim1].iter().product();
        let d_j: usize = dims[dim1 + 1..dim2].iter().product();
        let d_k: usize = dims[(dim2 + 1)..].iter().product();
        let d1 = dims[dim1];
        let d2 = dims[dim2];
        let dt = any_suffix::<T>();
        let push = Pc::new().usize(numel).usize(d1).usize(d2).usize(d_i).usize(d_j).usize(d_k);
        dst.device.dispatch(
            &format!("transpose_{dt}"),
            &[src.buf(), dst.buf()],
            &push,
            div_ceil(numel, WORKGROUP_SIZE),
        )
    }

    fn copy2d<T: WithDType>(
        dst: &mut Self::Storage<T>,
        src: &Self::Storage<T>,
        d1: usize,
        d2: usize,
        dst_s: usize,
        src_s: usize,
        dst_o: usize,
        src_o: usize,
    ) -> Result<()> {
        if d1 == 0 || d2 == 0 {
            return Ok(());
        }
        let dt = any_suffix::<T>();
        let push =
            Pc::new().usize(d1).usize(d2).usize(src_s).usize(dst_s).usize(src_o).usize(dst_o);
        dst.device.dispatch(
            &format!("copy2d_{dt}"),
            &[src.buf(), dst.buf()],
            &push,
            div_ceil(d1 * d2, WORKGROUP_SIZE),
        )
    }

    fn rope<T: WithDTypeF>(
        dst: &mut Self::Storage<T>,
        src: &Self::Storage<T>,
        cos: &Self::Storage<T>,
        sin: &Self::Storage<T>,
        b: usize,
        h: usize,
        t: usize,
        d: usize,
        pos: usize,
        unbatched_rope: bool,
    ) -> Result<()> {
        let dt = dtype_suffix::<T>(&dst.device, "rope")?;
        let bh = b * h;
        let td = t * d;
        let cs_stride_b = if unbatched_rope { t * d / 2 } else { 0 };
        let off = pos * d / 2;
        let push = Pc::new()
            .usize(bh)
            .usize(td)
            .usize(d)
            .usize(h)
            .usize(cs_stride_b)
            .usize(off)
            .usize(off);
        dst.device.dispatch(
            &format!("rope_{dt}"),
            &[cos.buf(), sin.buf(), src.buf(), dst.buf()],
            &push,
            div_ceil(bh * td / 2, WORKGROUP_SIZE),
        )
    }

    fn rope_i<T: WithDTypeF>(
        dst: &mut Self::Storage<T>,
        src: &Self::Storage<T>,
        cos: &Self::Storage<T>,
        sin: &Self::Storage<T>,
        b: usize,
        h: usize,
        t: usize,
        d: usize,
        pos: usize,
        unbatched_rope: bool,
    ) -> Result<()> {
        let dt = dtype_suffix::<T>(&dst.device, "rope_i")?;
        let bh = b * h;
        let td = t * d;
        let cs_stride_b = if unbatched_rope { t * d / 2 } else { 0 };
        let off = pos * d / 2;
        let push = Pc::new().usize(bh).usize(td).usize(h).usize(cs_stride_b).usize(off).usize(off);
        dst.device.dispatch(
            &format!("rope_i_{dt}"),
            &[cos.buf(), sin.buf(), src.buf(), dst.buf()],
            &push,
            div_ceil(bh * td / 2, WORKGROUP_SIZE),
        )
    }

    fn gemm<T: WithDType>(
        dst: &mut Self::Storage<T>,
        lhs: (&Self::Storage<T>, usize),
        rhs: (&Self::Storage<T>, usize),
        m: usize,
        n: usize,
        k: usize,
        lhs_b: usize,
        lhs_b_stride: usize,
        rhs_b_stride: usize,
        dst_strides: (usize, usize),
        lhs_strides: (usize, usize),
        rhs_strides: (usize, usize),
    ) -> Result<()> {
        if try_mlx_gemm(
            dst,
            lhs,
            rhs,
            None,
            m,
            n,
            k,
            lhs_b,
            lhs_b_stride,
            rhs_b_stride,
            dst_strides,
            lhs_strides,
            rhs_strides,
        )? {
            return Ok(());
        }
        let dt = dtype_suffix::<T>(&dst.device, "gemm")?;
        let (dst_cs, dst_rs) = dst_strides;
        let (lhs_cs, lhs_rs) = lhs_strides;
        let (rhs_cs, rhs_rs) = rhs_strides;
        let push = Pc::new()
            .usize(m)
            .usize(n)
            .usize(k)
            .usize(lhs_b)
            .usize(lhs_b_stride)
            .usize(rhs_b_stride)
            .usize(lhs_cs)
            .usize(lhs_rs)
            .usize(rhs_cs)
            .usize(rhs_rs)
            .usize(dst_rs)
            .usize(dst_cs)
            .usize(lhs.1)
            .usize(rhs.1);
        let buffers: [Buf<'_>; 3] = [dst.buf(), lhs.0.buf(), rhs.0.buf()];
        if m == 1 {
            // Decode path: one simdgroup per output column, GEMV_NSG columns
            // per threadgroup, grid (ceil(n / GEMV_NSG), batch, 1).
            let groups = (div_ceil(n, GEMV_NSG), lhs_b as u32, 1);
            dst.device.dispatch_nd(&format!("gemv_{dt}"), &buffers, &push, groups)
        } else {
            // Tiled kernel: grid (ceil(n/16), ceil(m/16), batch), threadgroup (16, 16, 1).
            const TILE: u32 = 16;
            let groups = (div_ceil(n, TILE), div_ceil(m, TILE), lhs_b as u32);
            dst.device.dispatch_nd(&format!("gemm_tiled_{dt}"), &buffers, &push, groups)
        }
    }

    fn gemm_bias<T: WithDType>(
        dst: &mut Self::Storage<T>,
        lhs: (&Self::Storage<T>, usize),
        rhs: (&Self::Storage<T>, usize),
        bias: &Self::Storage<T>,
        m: usize,
        n: usize,
        k: usize,
        lhs_b: usize,
        lhs_b_stride: usize,
        rhs_b_stride: usize,
        dst_strides: (usize, usize),
        lhs_strides: (usize, usize),
        rhs_strides: (usize, usize),
    ) -> Result<bool> {
        try_mlx_gemm(
            dst,
            lhs,
            rhs,
            Some(bias),
            m,
            n,
            k,
            lhs_b,
            lhs_b_stride,
            rhs_b_stride,
            dst_strides,
            lhs_strides,
            rhs_strides,
        )
    }

    fn index_select<T: WithDType>(
        dst: &mut Self::Storage<T>,
        src: &Self::Storage<T>,
        ids: &Self::Storage<i64>,
        num_ids: usize,
        dim: usize,
        dims: &[usize],
    ) -> Result<()> {
        let left_size: usize = dims[..dim].iter().product();
        let right_size: usize = dims[dim + 1..].iter().product::<usize>().max(1);
        let src_dim_size = dims[dim];
        let total = left_size * num_ids * right_size;
        let dt = any_suffix::<T>();
        let push = Pc::new().usize(left_size).usize(num_ids).usize(right_size).usize(src_dim_size);
        dst.device.dispatch(
            &format!("index_select_{dt}"),
            &[src.buf(), dst.buf(), ids.buf()],
            &push,
            div_ceil(total, WORKGROUP_SIZE),
        )
    }

    fn apply_causality_mask<T: WithDTypeF>(
        dst: &mut Self::Storage<T>,
        bh: usize,
        t1: usize,
        t2: usize,
        offset: usize,
    ) -> Result<()> {
        let dt = dtype_suffix::<T>(&dst.device, "apply_causality_mask")?;
        let total = bh * t1 * t2;
        let push = Pc::new().usize(bh).usize(t1).usize(t2).usize(offset);
        dst.device.dispatch(
            &format!("causality_mask_{dt}"),
            &[dst.buf()],
            &push,
            div_ceil(total, WORKGROUP_SIZE),
        )
    }

    fn softmax<T: WithDTypeF>(
        dst: &mut Self::Storage<T>,
        src: &Self::Storage<T>,
        dim_m1: usize,
        d: usize,
    ) -> Result<()> {
        let dt = dtype_suffix::<T>(&dst.device, "softmax")?;
        let push = Pc::new().usize(dim_m1);
        dst.device.dispatch(&format!("softmax_{dt}"), &[src.buf(), dst.buf()], &push, d as u32)
    }

    fn rms_norm<T: WithDTypeF>(
        dst: &mut Self::Storage<T>,
        src: &Self::Storage<T>,
        alpha: &Self::Storage<T>,
        dim_m1: usize,
        d: usize,
        eps: f32,
    ) -> Result<()> {
        let dt = dtype_suffix::<T>(&dst.device, "rms_norm")?;
        let push = Pc::new().usize(dim_m1).f32(eps);
        dst.device.dispatch(
            &format!("rmsnorm_{dt}"),
            &[src.buf(), dst.buf(), alpha.buf()],
            &push,
            d as u32,
        )
    }

    fn layer_norm<T: WithDTypeF>(
        dst: &mut Self::Storage<T>,
        src: &Self::Storage<T>,
        weight: &Self::Storage<T>,
        bias: &Self::Storage<T>,
        dim_m1: usize,
        d: usize,
        eps: f32,
        remove_mean: bool,
    ) -> Result<()> {
        let dt = dtype_suffix::<T>(&dst.device, "layer_norm")?;
        let push = Pc::new().usize(dim_m1).f32(eps).u32(if remove_mean { 1 } else { 0 });
        dst.device.dispatch(
            &format!("layernorm_{dt}"),
            &[src.buf(), dst.buf(), weight.buf(), bias.buf()],
            &push,
            d as u32,
        )
    }

    fn reduce_max<T: WithDTypeF>(
        dst: &mut Self::Storage<T>,
        src: &Self::Storage<T>,
        dim_size: usize,
        outer_size: usize,
        inner_size: usize,
    ) -> Result<()> {
        dst.device.clone().reduce(dst, src, dim_size, outer_size, inner_size, 1)
    }

    fn reduce_min<T: WithDTypeF>(
        dst: &mut Self::Storage<T>,
        src: &Self::Storage<T>,
        dim_size: usize,
        outer_size: usize,
        inner_size: usize,
    ) -> Result<()> {
        dst.device.clone().reduce(dst, src, dim_size, outer_size, inner_size, 2)
    }

    fn reduce_sum<T: WithDTypeF>(
        dst: &mut Self::Storage<T>,
        src: &Self::Storage<T>,
        dim_size: usize,
        outer_size: usize,
        inner_size: usize,
    ) -> Result<()> {
        dst.device.clone().reduce(dst, src, dim_size, outer_size, inner_size, 0)
    }

    fn reduce_argmin<T: WithDTypeF>(
        dst: &mut Self::Storage<i64>,
        src: &Self::Storage<T>,
        dim_size: usize,
        outer_size: usize,
        inner_size: usize,
    ) -> Result<()> {
        dst.device.clone().reduce_arg(dst, src, dim_size, outer_size, inner_size, 0)
    }

    fn reduce_argmax<T: WithDTypeF>(
        dst: &mut Self::Storage<i64>,
        src: &Self::Storage<T>,
        dim_size: usize,
        outer_size: usize,
        inner_size: usize,
    ) -> Result<()> {
        dst.device.clone().reduce_arg(dst, src, dim_size, outer_size, inner_size, 1)
    }

    fn copy_strided<T: WithDType>(
        dst: &mut Self::Storage<T>,
        src: &Self::Storage<T>,
        src_offset: usize,
        dims: &[usize],
        src_strides: &[usize],
    ) -> Result<()> {
        let numel: usize = dims.iter().product();
        if numel == 0 {
            return Ok(());
        }
        // Collapse size-1 and adjacent contiguous dimensions to minimize shader division/modulo.
        let mut c_dims = [0u32; 8];
        let mut c_strides = [0u32; 8];
        let mut nd = 0usize;
        for (&d, &s) in dims.iter().zip(src_strides.iter()) {
            if d == 1 {
                continue;
            }
            if nd > 0 && c_strides[nd - 1] as usize == s * d {
                c_dims[nd - 1] *= d as u32;
                c_strides[nd - 1] = s as u32;
                continue;
            }
            if nd >= 8 {
                crate::bail!("metal: copy_strided supports at most 8 collapsed dims");
            }
            c_dims[nd] = d as u32;
            c_strides[nd] = s as u32;
            nd += 1;
        }
        let dt = any_suffix::<T>();
        let mut push = Pc::new().usize(numel).usize(nd).usize(src_offset);
        for d in c_dims {
            push = push.u32(d);
        }
        for s in c_strides {
            push = push.u32(s);
        }
        dst.device.dispatch(
            &format!("copy_strided_{dt}"),
            &[src.buf(), dst.buf()],
            &push,
            div_ceil(numel, WORKGROUP_SIZE),
        )
    }

    fn scatter_set<T: WithDType>(
        dst: &mut Self::Storage<T>,
        src: &Self::Storage<T>,
        ids: &Self::Storage<i64>,
        dim: usize,
        dst_dims: &[usize],
        src_dims: &[usize],
    ) -> Result<()> {
        let right_size: usize = src_dims[dim + 1..].iter().product::<usize>().max(1);
        let src_dim_size = src_dims[dim];
        let dst_dim_size = dst_dims[dim];
        let numel: usize = src_dims.iter().product();
        if numel == 0 {
            return Ok(());
        }
        let dt = any_suffix::<T>();
        let push = Pc::new().usize(numel).usize(right_size).usize(src_dim_size).usize(dst_dim_size);
        dst.device.dispatch(
            &format!("scatter_set_{dt}"),
            &[dst.buf(), src.buf(), ids.buf()],
            &push,
            div_ceil(numel, WORKGROUP_SIZE),
        )
    }

    fn broadcast_binary<T: WithDType>(
        dst: &mut Self::Storage<T>,
        lhs: &Self::Storage<T>,
        rhs: &Self::Storage<T>,
        dst_shape: &[usize],
        lhs_strides: &[usize],
        rhs_strides: &[usize],
        op: BinaryOp,
    ) -> Result<()> {
        let numel: usize = dst_shape.iter().product();
        if numel == 0 {
            return Ok(());
        }
        // Collapse size-1 and adjacent contiguous dimensions before sending inline push constants.
        let mut c_dims = [0u32; 8];
        let mut c_ls = [0u32; 8];
        let mut c_rs = [0u32; 8];
        let mut nd = 0usize;
        for i in 0..dst_shape.len() {
            let d = dst_shape[i];
            if d == 1 {
                continue;
            }
            let l = lhs_strides[i];
            let r = rhs_strides[i];
            if nd > 0
                && c_ls[nd - 1] as usize == l * d
                && c_rs[nd - 1] as usize == r * d
            {
                c_dims[nd - 1] *= d as u32;
                c_ls[nd - 1] = l as u32;
                c_rs[nd - 1] = r as u32;
                continue;
            }
            if nd >= 8 {
                crate::bail!("metal: broadcast_binary supports at most 8 collapsed dims");
            }
            c_dims[nd] = d as u32;
            c_ls[nd] = l as u32;
            c_rs[nd] = r as u32;
            nd += 1;
        }
        let dt = any_suffix::<T>();
        if nd == 1 && c_ls[0] == 1 && c_rs[0] == 1 {
            // Contiguous elementwise binary op: skip broadcast indexing entirely.
            let push = Pc::new().usize(numel).u32(binary_op_code(op));
            return dst.device.dispatch(
                &format!("binary_{dt}"),
                &[lhs.buf(), rhs.buf(), dst.buf()],
                &push,
                div_ceil(numel, WORKGROUP_SIZE),
            );
        }
        let mut push = Pc::new().usize(numel).usize(nd).u32(binary_op_code(op));
        for d in c_dims {
            push = push.u32(d);
        }
        for l in c_ls {
            push = push.u32(l);
        }
        for r in c_rs {
            push = push.u32(r);
        }
        dst.device.dispatch(
            &format!("broadcast_{dt}"),
            &[lhs.buf(), rhs.buf(), dst.buf()],
            &push,
            div_ceil(numel, WORKGROUP_SIZE),
        )
    }

    fn add_bias_1d_inplace<T: WithDTypeF>(
        dst: &mut Self::Storage<T>,
        bias: &Self::Storage<T>,
        batch: usize,
        channels: usize,
        length: usize,
    ) -> Result<bool> {
        let numel = batch * channels * length;
        if numel == 0 {
            return Ok(true);
        }
        let dt = dtype_suffix::<T>(&dst.device, "add_bias_1d")?;
        let push = Pc::new().usize(numel).usize(channels).usize(length);
        dst.device.dispatch(
            &format!("add_bias_1d_{dt}"),
            &[dst.buf(), bias.buf()],
            &push,
            div_ceil(numel, WORKGROUP_SIZE),
        )?;
        Ok(true)
    }

    const FUSED_SDPA_DECODE: bool = true;
    const SDPA_MAX_HEAD_DIM: usize = 256;

    fn sdpa_decode<T: WithDTypeF>(
        dst: &mut Self::Storage<T>,
        (q, q_off): (&Self::Storage<T>, usize),
        (k, k_off): (&Self::Storage<T>, usize),
        (v, v_off): (&Self::Storage<T>, usize),
        mask: Option<(&Self::Storage<T>, usize, usize)>,
        kv_batch_stride: usize,
        b: usize,
        h: usize,
        d: usize,
        kv: usize,
        scale: f32,
    ) -> Result<()> {
        if d > 256 {
            crate::bail!("metal sdpa_decode: head dim {d} exceeds 256");
        }
        if kv == 0 {
            crate::bail!("metal sdpa_decode: empty kv");
        }
        let dt = dtype_suffix::<T>(&dst.device, "sdpa_decode")?;
        let (mask_buf, mask_off, mask_bs, has_mask) = match mask {
            Some((m, off, bs)) => (m.buf(), off, bs, 1u32),
            // Bind `q` as a valid dummy buffer when no mask is provided; kernel never reads it.
            None => (q.buf(), 0, 0, 0u32),
        };
        let push = Pc::new()
            .usize(q_off)
            .usize(k_off)
            .usize(v_off)
            .usize(mask_off)
            .usize(mask_bs)
            .u32(has_mask)
            .usize(kv_batch_stride)
            .usize(h)
            .usize(d)
            .usize(kv)
            .f32(scale);
        dst.device.dispatch(
            &format!("sdpa_decode_{dt}"),
            &[q.buf(), k.buf(), v.buf(), mask_buf, dst.buf()],
            &push,
            (b * h) as u32,
        )
    }

    fn conv1d<T: WithDTypeF>(
        dst: &mut Self::Storage<T>,
        src: &Self::Storage<T>,
        kernel: &Self::Storage<T>,
        batch: usize,
        in_channels: usize,
        out_channels: usize,
        length: usize,
        out_length: usize,
        kernel_size: usize,
        stride: usize,
        padding: usize,
        dilation: usize,
        groups: usize,
    ) -> Result<()> {
        check_f32::<T>("conv1d")?;
        if groups == 1 {
            return conv1d_im2col(
                dst,
                src,
                kernel,
                batch,
                in_channels,
                out_channels,
                length,
                out_length,
                kernel_size,
                stride,
                padding,
                dilation,
            );
        }
        let total = batch * out_channels * out_length;
        let push = Pc::new()
            .usize(batch)
            .usize(in_channels)
            .usize(out_channels)
            .usize(length)
            .usize(out_length)
            .usize(kernel_size)
            .usize(stride)
            .usize(padding)
            .usize(dilation)
            .usize(groups);
        dst.device.dispatch(
            "conv1d_f32",
            &[dst.buf(), src.buf(), kernel.buf()],
            &push,
            div_ceil(total, WORKGROUP_SIZE),
        )
    }

    fn conv_transpose1d<T: WithDTypeF>(
        dst: &mut Self::Storage<T>,
        src: &Self::Storage<T>,
        kernel: &Self::Storage<T>,
        batch: usize,
        in_channels: usize,
        out_channels: usize,
        length: usize,
        out_length: usize,
        kernel_size: usize,
        stride: usize,
        padding: usize,
        output_padding: usize,
        groups: usize,
    ) -> Result<()> {
        check_f32::<T>("conv_transpose1d")?;
        // col2im assumes groups == 1, no padding/output_padding and (per the
        // Backend trait, which has no dilation param here) dilation == 1.
        if groups == 1 && padding == 0 && output_padding == 0 {
            return conv_transpose1d_col2im(
                dst,
                src,
                kernel,
                batch,
                in_channels,
                out_channels,
                length,
                out_length,
                kernel_size,
                stride,
            );
        }
        let total = batch * out_channels * out_length;
        let push = Pc::new()
            .usize(batch)
            .usize(in_channels)
            .usize(out_channels)
            .usize(length)
            .usize(out_length)
            .usize(kernel_size)
            .usize(stride)
            .usize(padding)
            .usize(groups);
        dst.device.dispatch(
            "conv_transpose1d_f32",
            &[dst.buf(), src.buf(), kernel.buf()],
            &push,
            div_ceil(total, WORKGROUP_SIZE),
        )
    }

    fn layer_norm_modulate<T: WithDTypeF>(
        dst: &mut Self::Storage<T>,
        src: &Self::Storage<T>,
        weight: &Self::Storage<T>,
        bias: &Self::Storage<T>,
        ada: &Self::Storage<T>,
        rows: usize,
        cols: usize,
        ada_stride: usize,
        eps: f32,
    ) -> Result<bool> {
        if rows == 0 || cols == 0 {
            return Ok(true);
        }
        let dt = dtype_suffix::<T>(&dst.device, "layernorm_modulate")?;
        let push = Pc::new().usize(rows).usize(cols).usize(ada_stride).f32(eps);
        dst.device.dispatch(
            &format!("layernorm_modulate_{dt}"),
            &[src.buf(), weight.buf(), bias.buf(), ada.buf(), dst.buf()],
            &push,
            rows as u32,
        )?;
        Ok(true)
    }

    fn gated_residual<T: WithDTypeF>(
        dst: &mut Self::Storage<T>,
        x: &Self::Storage<T>,
        h: &Self::Storage<T>,
        ada: &Self::Storage<T>,
        rows: usize,
        cols: usize,
        ada_stride: usize,
        gate_offset: usize,
    ) -> Result<bool> {
        let total = rows * cols;
        if total == 0 {
            return Ok(true);
        }
        let dt = dtype_suffix::<T>(&dst.device, "gated_residual")?;
        let push = Pc::new().usize(total).usize(cols).usize(ada_stride).usize(gate_offset);
        dst.device.dispatch(
            &format!("gated_residual_{dt}"),
            &[x.buf(), h.buf(), ada.buf(), dst.buf()],
            &push,
            div_ceil(total, WORKGROUP_SIZE),
        )?;
        Ok(true)
    }

    fn gemv_around<T: WithDTypeF>(
        dst: &mut Self::Storage<T>,
        x: &Self::Storage<T>,
        weight: &Self::Storage<T>,
        around: &crate::backend::GemvAround<'_, Self::Storage<T>>,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<bool> {
        // More rows are faster through the matrix-matrix kernels.
        if m != 1 {
            return Ok(false);
        }
        gemv_around::run(dst, x, gemv_around::Weight::Dense(weight), around, m, n, k)
    }

    fn qkv_rope_cache<T: WithDTypeF>(
        q_out: &mut Self::Storage<T>,
        k_cache: &mut Self::Storage<T>,
        v_cache: &mut Self::Storage<T>,
        qkv: &Self::Storage<T>,
        cos: &Self::Storage<T>,
        sin: &Self::Storage<T>,
        b: usize,
        t: usize,
        h: usize,
        d: usize,
        cache_cap: usize,
        offset: usize,
        bhtd: bool,
    ) -> Result<bool> {
        let total_pairs = b * t * h * (d / 2);
        if total_pairs == 0 {
            return Ok(true);
        }
        let dt = dtype_suffix::<T>(&q_out.device, "qkv_rope_cache")?;
        let push = Pc::new()
            .usize(total_pairs)
            .usize(t)
            .usize(h)
            .usize(d)
            .usize(cache_cap)
            .usize(offset)
            .u32(u32::from(bhtd));
        q_out.device.dispatch(
            &format!("qkv_rope_cache_{dt}"),
            &[qkv.buf(), cos.buf(), sin.buf(), q_out.buf(), k_cache.buf(), v_cache.buf()],
            &push,
            div_ceil(total_pairs, WORKGROUP_SIZE),
        )?;
        Ok(true)
    }

    fn qkv_sdpa_decode<T: WithDTypeF>(
        dst: &mut Self::Storage<T>,
        k_cache: &mut Self::Storage<T>,
        v_cache: &mut Self::Storage<T>,
        qkv: &Self::Storage<T>,
        cos: &Self::Storage<T>,
        sin: &Self::Storage<T>,
        b: usize,
        h: usize,
        d: usize,
        cache_cap: usize,
        past: usize,
        scale: f32,
    ) -> Result<bool> {
        if !matches!(d, 32 | 64 | 128) {
            return Ok(false);
        }
        let dt = dtype_suffix::<T>(&dst.device, "qkv_sdpa_decode")?;
        dst.device.dispatch(
            &format!("qkv_sdpa_decode_d{d}_{dt}"),
            &[qkv.buf(), cos.buf(), sin.buf(), k_cache.buf(), v_cache.buf(), dst.buf()],
            &Pc::new().usize(h).usize(cache_cap).usize(past).f32(scale),
            (b * h) as u32,
        )?;
        Ok(true)
    }

    fn conv_transpose1d_overlap_add<T: WithDTypeF>(
        out: &mut Self::Storage<T>,
        new_partial: &mut Self::Storage<T>,
        y: &Self::Storage<T>,
        prev_partial: &Self::Storage<T>,
        bias: Option<&Self::Storage<T>>,
        batch: usize,
        channels: usize,
        out_len: usize,
        pt: usize,
    ) -> Result<bool> {
        let total = batch * channels * out_len;
        if total == 0 {
            return Ok(true);
        }
        let dt = dtype_suffix::<T>(&out.device, "convtr_overlap_add")?;
        let (bias_buf, has_bias) = match bias {
            Some(b) => (b.buf(), 1u32),
            None => (y.buf(), 0u32),
        };
        let push = Pc::new().usize(total).usize(channels).usize(out_len).usize(pt).u32(has_bias);
        out.device.dispatch(
            &format!("convtr_overlap_add_{dt}"),
            &[y.buf(), prev_partial.buf(), bias_buf, out.buf(), new_partial.buf()],
            &push,
            div_ceil(total, WORKGROUP_SIZE),
        )?;
        Ok(true)
    }
}

/// Shared MLX GEMV / steel-GEMM dispatcher with optional fused 1D `[n]` column bias and
/// f32 split-K for skinny large-K products. Returns `Ok(true)` if handled by MLX kernels.
#[allow(clippy::too_many_arguments)]
fn try_mlx_gemm<T: WithDType>(
    dst: &mut Storage<T>,
    lhs: (&Storage<T>, usize),
    rhs: (&Storage<T>, usize),
    bias: Option<&Storage<T>>,
    m: usize,
    n: usize,
    k: usize,
    lhs_b: usize,
    lhs_b_stride: usize,
    rhs_b_stride: usize,
    dst_strides: (usize, usize),
    lhs_strides: (usize, usize),
    rhs_strides: (usize, usize),
) -> Result<bool> {
    let dt = dtype_suffix::<T>(&dst.device, "gemm")?;
    let (dst_cs, dst_rs) = dst_strides;
    let (lhs_cs, lhs_rs) = lhs_strides;
    let (rhs_cs, rhs_rs) = rhs_strides;
    // MLX GEMV path for m == 1 (decode hot path).
    if m == 1 && dst.device.use_mlx_gemv && dst_rs == n && dst_cs == 1 && lhs_cs == 1 {
        let vec_byte_off = lhs.1 * T::BYTE_SIZE;
        let mat_byte_off = rhs.1 * T::BYTE_SIZE;
        let sel = if rhs_rs == 1 {
            let bm = if n >= 4096 { 8u64 } else { 4 };
            let tm = if n < 4 { 1u64 } else { 4 };
            let name = format!("gemv_{dt}_bm{bm}_bn1_sm1_sn32_tm{tm}_tn4");
            Some((name, rhs_cs, bm * tm, (1u64, bm)))
        } else if rhs_cs == 1 {
            let (sm, sn) = if k >= 8192 && n >= 2048 { (4u64, 8u64) } else { (8, 4) };
            let bn = if n >= 2048 {
                16u64
            } else if n >= 512 {
                4
            } else {
                2
            };
            let tn = if n < 4 { 1u64 } else { 4 };
            let name = format!("gemv_t_{dt}_bm1_bn{bn}_sm{sm}_sn{sn}_tm4_tn{tn}");
            Some((name, rhs_rs, bn * sn * tn, (bn, 1u64)))
        } else {
            None
        };
        if vec_byte_off.is_multiple_of(16)
            && mat_byte_off.is_multiple_of(16)
            && let Some((name, ld, n_out_per_tgp, (gy, gz))) = sel
            && let Some(pipeline) = dst.device.get_mlx_gemv_pipeline(&name, bias.is_some())
        {
            let n_tgp = (n as u64).div_ceil(n_out_per_tgp);
            dst.device.dispatch_mlx_gemv(
                &pipeline,
                &name,
                (rhs.0.buf(), mat_byte_off as u64),
                (lhs.0.buf(), vec_byte_off as u64),
                dst.buf(),
                bias.map(|b| b.buf()),
                (k as i32, n as i32, ld as i32),
                (lhs_b_stride as u64, rhs_b_stride as u64),
                (n_tgp, 1, lhs_b as u64),
                (32, gy, gz),
            )?;
            return Ok(true);
        }
    }
    // MLX steel GEMM path (simdgroup-matrix kernels).
    if (m > 1 || rhs_rs != 1) && dst_rs == n && dst_cs == 1 {
        let a_layout = if lhs_cs == 1 {
            Some((lhs_rs, "n"))
        } else if lhs_rs == 1 {
            Some((lhs_cs, "t"))
        } else {
            None
        };
        let b_layout = if rhs_cs == 1 {
            Some((rhs_rs, "n"))
        } else if rhs_rs == 1 {
            Some((rhs_cs, "t"))
        } else {
            None
        };
        let a_byte_off = lhs.1 * T::BYTE_SIZE;
        let b_byte_off = rhs.1 * T::BYTE_SIZE;
        if let (Some((lda, ta)), Some((ldb, tb))) = (a_layout, b_layout)
            && a_byte_off.is_multiple_of(16)
            && b_byte_off.is_multiple_of(16)
        {
            let (bm, bn, bk) = if m <= 16 || n <= 16 {
                let bk = if T::DTYPE == crate::DType::F32 && k.is_multiple_of(32) && k >= 256 {
                    32usize
                } else {
                    16usize
                };
                (16usize, 16usize, bk)
            } else {
                (MLX_BM, MLX_BN, MLX_BK)
            };
            let (tiles_n, tiles_m) = (n.div_ceil(bn), m.div_ceil(bm));
            let trans = format!("{ta}{tb}");

            // Split-K for f32 skinny large-K GEMMs where output tiles alone under-occupy the GPU.
            // Restricted to f32 so intermediate partial sums incur zero extra quantization rounding.
            if T::DTYPE == crate::DType::F32 && lhs_b == 1 && tiles_m * tiles_n <= 32 && k >= 512 {
                let split_k = [8usize, 7, 4, 2].into_iter().find(|&s| {
                    k.is_multiple_of(bk * s) && k / s >= 128 && m * n * s <= 256 * 1024
                });
                if let Some(s) = split_k {
                    let k_part = k / s;
                    let a_k_stride = if ta == "n" { 1 } else { lda };
                    let b_k_stride = if tb == "n" { ldb } else { 1 };
                    let a_bstride = k_part * a_k_stride;
                    let b_bstride = k_part * b_k_stride;
                    if (a_bstride * T::BYTE_SIZE).is_multiple_of(16)
                        && (b_bstride * T::BYTE_SIZE).is_multiple_of(16)
                        && let Some(pipeline) = dst.device.get_mlx_gemm_pipeline(
                            &trans,
                            dt,
                            (bm, bn, bk),
                            (m.is_multiple_of(bm), n.is_multiple_of(bn), true),
                            false,
                            false,
                        )
                    {
                        let mn = m * n;
                        let partial = unsafe {
                            <Device as crate::Backend>::alloc_uninit::<T>(s * mn, &dst.device)?
                        };
                        let params = MlxGemmParams {
                            m: m as i32,
                            n: n as i32,
                            k: k_part as i32,
                            lda: lda as i32,
                            ldb: ldb as i32,
                            ldd: n as i32,
                            tiles_n: tiles_n as i32,
                            tiles_m: tiles_m as i32,
                            batch_stride_a: a_bstride as isize,
                            batch_stride_b: b_bstride as isize,
                            batch_stride_d: mn as isize,
                            swizzle_log: 0,
                            gemm_k_iterations_aligned: (k_part / bk) as i32,
                            batch_ndim: 1,
                        };
                        dst.device.dispatch_mlx_gemm(
                            &pipeline,
                            (lhs.0.buf(), a_byte_off as u64),
                            (rhs.0.buf(), b_byte_off as u64),
                            None,
                            partial.buf(),
                            &params,
                            s as i32,
                            &[a_bstride as isize, b_bstride as isize, 0],
                            (tiles_n as u64, tiles_m as u64, s as u64),
                        )?;
                        let (bias_buf, bias_mode) = match bias {
                            Some(b) => (b.buf(), 1u32),
                            None => (partial.buf(), 0u32),
                        };
                        let push = Pc::new().usize(mn).usize(n).usize(s).u32(bias_mode);
                        dst.device.dispatch(
                            "splitk_reduce_f32",
                            &[partial.buf(), bias_buf, dst.buf()],
                            &push,
                            div_ceil(mn, WORKGROUP_SIZE),
                        )?;
                        return Ok(true);
                    }
                }
            }

            let aligned = (m.is_multiple_of(bm), n.is_multiple_of(bn), k.is_multiple_of(bk));
            if let Some(pipeline) = dst.device.get_mlx_gemm_pipeline(
                &trans,
                dt,
                (bm, bn, bk),
                aligned,
                lhs_b > 1,
                bias.is_some(),
            ) {
                let params = MlxGemmParams {
                    m: m as i32,
                    n: n as i32,
                    k: k as i32,
                    lda: lda as i32,
                    ldb: ldb as i32,
                    ldd: n as i32,
                    tiles_n: tiles_n as i32,
                    tiles_m: tiles_m as i32,
                    batch_stride_a: lhs_b_stride as isize,
                    batch_stride_b: rhs_b_stride as isize,
                    batch_stride_d: (m * n) as isize,
                    swizzle_log: 0,
                    gemm_k_iterations_aligned: (k / bk) as i32,
                    batch_ndim: 1,
                };
                let addmm = MlxGemmAddMMParams {
                    ldc: 0,
                    fdc: 1,
                    batch_stride_c: 0,
                    alpha: 1.0,
                    beta: 1.0,
                };
                dst.device.dispatch_mlx_gemm(
                    &pipeline,
                    (lhs.0.buf(), a_byte_off as u64),
                    (rhs.0.buf(), b_byte_off as u64),
                    bias.map(|b| (b.buf(), &addmm)),
                    dst.buf(),
                    &params,
                    lhs_b as i32,
                    &[lhs_b_stride as isize, rhs_b_stride as isize, 0],
                    (tiles_n as u64, tiles_m as u64, lhs_b as u64),
                )?;
                return Ok(true);
            }
        }
    }
    Ok(false)
}

/// `groups == 1` conv1d via im2col + GEMM directly into `[batch, out_channels, out_length]`:
/// unfold `src` into `col` `[batch, in_channels * kernel_size, out_length]` (skipped for
/// pointwise `k == 1, stride == 1, padding == 0` where `src` already has that exact layout),
/// then compute `kernel [out_channels, k] @ col [k, out_length] -> dst [out_channels, out_length]`
/// with no trailing transpose and no intermediate `result` buffer.
#[allow(clippy::too_many_arguments)]
fn conv1d_im2col<T: WithDTypeF>(
    dst: &mut Storage<T>,
    src: &Storage<T>,
    kernel: &Storage<T>,
    batch: usize,
    in_channels: usize,
    out_channels: usize,
    length: usize,
    out_length: usize,
    kernel_size: usize,
    stride: usize,
    padding: usize,
    dilation: usize,
) -> Result<()> {
    let dev = dst.device.clone();
    let k = in_channels * kernel_size;
    let pointwise = kernel_size == 1 && stride == 1 && padding == 0;

    if pointwise {
        return <Device as crate::Backend>::gemm(
            dst,
            (kernel, 0),
            (src, 0),
            out_channels,
            out_length,
            k,
            batch,
            0,
            k * out_length,
            (1, out_length),
            (1, k),
            (1, out_length),
        );
    }

    let col =
        unsafe { <Device as crate::Backend>::alloc_uninit::<T>(batch * k * out_length, &dev)? };
    let push = Pc::new()
        .usize(batch)
        .usize(in_channels)
        .usize(length)
        .usize(out_length)
        .usize(kernel_size)
        .usize(stride)
        .usize(padding)
        .usize(dilation);
    dev.dispatch(
        "im2col1d_f32",
        &[col.buf(), src.buf()],
        &push,
        div_ceil(batch * k * out_length, WORKGROUP_SIZE),
    )?;

    // dst[b, oc, l] = sum_k kernel[oc, k] * col[b, k, l]
    <Device as crate::Backend>::gemm(
        dst,
        (kernel, 0),
        (&col, 0),
        out_channels,
        out_length,
        k,
        batch,
        0,
        k * out_length,
        (1, out_length),
        (1, k),
        (1, out_length),
    )
}

/// `groups == 1`, no padding/output_padding conv_transpose1d via GEMM (reading `src` directly
/// transposed via strides, avoiding a separate transpose dispatch + scratch buffer) + col2im.
#[allow(clippy::too_many_arguments)]
fn conv_transpose1d_col2im<T: WithDTypeF>(
    dst: &mut Storage<T>,
    src: &Storage<T>,
    kernel: &Storage<T>,
    batch: usize,
    in_channels: usize,
    out_channels: usize,
    length: usize,
    out_length: usize,
    kernel_size: usize,
    stride: usize,
) -> Result<()> {
    let dev = dst.device.clone();
    let n = out_channels * kernel_size;

    // `src` is [batch, in_channels, length]. Reading it as [batch, length, in_channels]:
    // when `length == 1`, it is already contiguous row-major (hits MLX GEMV); otherwise
    // strides `(length, 1)` let MLX GEMM read it transposed (`ta = "t"`) with zero copy.
    let lhs_strides = if length == 1 { (1, in_channels) } else { (length, 1) };

    // col[b, l, j] = sum_c src[b, c, l] * kernel[c, j]
    let mut col =
        unsafe { <Device as crate::Backend>::alloc_uninit::<T>(batch * length * n, &dev)? };
    <Device as crate::Backend>::gemm(
        &mut col,
        (src, 0),
        (kernel, 0),
        length,
        n,
        in_channels,
        batch,
        length * in_channels,
        0,
        (1, n),
        lhs_strides,
        (1, n),
    )?;

    let push = Pc::new()
        .usize(batch)
        .usize(length)
        .usize(out_channels)
        .usize(out_length)
        .usize(kernel_size)
        .usize(stride);
    let total = batch * out_channels * out_length;
    dev.dispatch("col2im1d_f32", &[dst.buf(), col.buf()], &push, div_ceil(total, WORKGROUP_SIZE))
}

impl Device {
    fn reduce<T: WithDTypeF>(
        &self,
        dst: &mut Storage<T>,
        src: &Storage<T>,
        dim_size: usize,
        outer_size: usize,
        inner_size: usize,
        op: u32,
    ) -> Result<()> {
        let dt = dtype_suffix::<T>(&dst.device, "reduce")?;
        let num_outputs = outer_size * inner_size;
        if num_outputs == 0 {
            return Ok(());
        }
        let push = Pc::new().usize(num_outputs).usize(dim_size).usize(inner_size).u32(op);
        dst.device.dispatch(&format!("reduce_{dt}"), &[src.buf(), dst.buf()], &push, num_outputs as u32)
    }

    fn reduce_arg<T: WithDTypeF>(
        &self,
        dst: &mut Storage<i64>,
        src: &Storage<T>,
        dim_size: usize,
        outer_size: usize,
        inner_size: usize,
        op: u32,
    ) -> Result<()> {
        let dt = dtype_suffix::<T>(&src.device, "reduce_arg")?;
        let num_outputs = outer_size * inner_size;
        if num_outputs == 0 {
            return Ok(());
        }
        let push = Pc::new().usize(num_outputs).usize(dim_size).usize(inner_size).u32(op);
        dst.device.dispatch(
            &format!("reduce_arg_{dt}"),
            &[src.buf(), dst.buf()],
            &push,
            num_outputs as u32,
        )
    }
}

