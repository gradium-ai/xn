#![cfg(feature = "metal")]
//! Metal backend tests. Most tests run an op on both the CPU backend and the
//! Metal backend from identical inputs and assert the outputs match, so the
//! CPU backend acts as the reference oracle. A few tests also check explicit
//! expected values.

use std::cell::RefCell;
use xn::{CPU, Result, Tensor, metal_backend::Device as Mt};

// One device per test thread. Each test runs on its own thread, so this gives
// every test an isolated device (the backend batches commands on a single
// per-device stream and is meant to be driven from one thread at a time).
thread_local! {
    static DEVICE: RefCell<Option<Mt>> = const { RefCell::new(None) };
}

fn dev() -> Mt {
    DEVICE.with(|d| {
        d.borrow_mut()
            .get_or_insert_with(|| Mt::new(0).expect("failed to init metal device"))
            .clone()
    })
}

fn assert_close(a: &[f32], b: &[f32], tol: f32) {
    assert_eq!(a.len(), b.len(), "length mismatch");
    for (i, (x, y)) in a.iter().zip(b.iter()).enumerate() {
        if x == y || (x.is_nan() && y.is_nan()) {
            continue;
        }
        let d = (x - y).abs();
        let scale = x.abs().max(y.abs());
        assert!(d <= tol + tol * scale, "mismatch at {i}: cpu={x} mt={y} (|d|={d})");
    }
}

fn iota(n: usize) -> Vec<f32> {
    (0..n).map(|i| (i as f32) * 0.1 - 1.0).collect()
}

// -----------------------------------------------------------------------------
// Storage roundtrips
// -----------------------------------------------------------------------------

#[test]
fn threads_share_a_device() -> Result<()> {
    // Regression test: a buffer was tagged with the open batch before the lock its command is
    // recorded under was taken, so another thread submitting in between left the tag one batch
    // short, and the host read the buffer, or recycled it, while the GPU still used it.
    use xn::Backend;
    let dev = dev();
    std::thread::scope(|s| {
        let threads: Vec<_> = (0..4)
            .map(|t| {
                let dev = &dev;
                s.spawn(move || -> Result<()> {
                    let one = Tensor::from_vec(vec![1f32; 4096], 4096, dev)?;
                    for i in 0..500 {
                        let start = (t * 1000 + i) as f32;
                        let mut x = Tensor::from_vec(vec![start; 4096], 4096, dev)?;
                        for _ in 0..8 {
                            x = x.add(&one)?;
                            dev.flush_async();
                        }
                        let x = x.to_vec()?;
                        assert!(x.iter().all(|&v| v == start + 8.0), "thread {t} pass {i}");
                    }
                    Ok(())
                })
            })
            .collect();
        threads.into_iter().try_for_each(|t| t.join().expect("a thread panicked"))
    })
}

#[test]
fn drop_device_with_pending_batch() -> Result<()> {
    // Regression test: dropping the device while a batch is still recorded
    // but unsubmitted (results never read back, so nothing forced a flush)
    // used to release the live command encoder without endEncoding, tripping
    // a Metal assertion:
    //   -[_MTLCommandEncoder dealloc]: failed assertion
    //   `Command encoder released without endEncoding'
    // This device is intentionally separate from the thread-local `dev()` so
    // it (and its recorded batch) actually drops at the end of the test.
    let d = Mt::new(0)?;
    let a: Tensor<f32, Mt> = Tensor::from_vec(vec![1.0f32; 64], vec![64], &d)?;
    let b = a.relu()?;
    let c = Tensor::cat(&[&a, &b], 0)?; // also records a blit copy
    drop((a, b, c));
    drop(d);
    Ok(())
}

#[test]
fn roundtrip_f32() -> Result<()> {
    let data = vec![1.0f32, -2.5, 3.0, 4.25, 5.0];
    let t: Tensor<f32, Mt> = Tensor::from_vec(data.clone(), vec![5], &dev())?;
    assert_eq!(t.to_vec()?, data);
    Ok(())
}

#[test]
fn roundtrip_f16_bf16() -> Result<()> {
    let d16: Vec<half::f16> = [1.0f32, 2.0, 3.0].into_iter().map(half::f16::from_f32).collect();
    let t: Tensor<half::f16, Mt> = Tensor::from_vec(d16.clone(), vec![3], &dev())?;
    assert_eq!(t.to_vec()?, d16);
    let db: Vec<half::bf16> = [1.0f32, 2.0, 3.0].into_iter().map(half::bf16::from_f32).collect();
    let t: Tensor<half::bf16, Mt> = Tensor::from_vec(db.clone(), vec![3], &dev())?;
    assert_eq!(t.to_vec()?, db);
    Ok(())
}

#[test]
fn zeros_and_full() -> Result<()> {
    let z: Tensor<f32, Mt> = Tensor::zeros(vec![3, 4], &dev())?;
    assert!(z.to_vec()?.iter().all(|&x| x == 0.0));
    let f: Tensor<f32, Mt> = Tensor::full(42.0, vec![2, 3], &dev())?;
    assert!(f.to_vec()?.iter().all(|&x| x == 42.0));
    Ok(())
}

#[test]
fn dtype_roundtrip_conversions() -> Result<()> {
    // f32 -> f16 -> f32 on Metal should match doing it via CPU.
    let data = iota(20);
    let mt: Tensor<f32, Mt> = Tensor::from_vec(data.clone(), vec![20], &dev())?;
    let cpu: Tensor<f32, _> = Tensor::from_vec(data, vec![20], &CPU)?;
    let mt = mt.to::<half::f16>()?.to::<f32>()?;
    let cpu = cpu.to::<half::f16>()?.to::<f32>()?;
    assert_close(&cpu.to_vec()?, &mt.to_vec()?, 1e-6);
    Ok(())
}

#[test]
fn gpu_cast_and_fill_paths() -> Result<()> {
    // Casts between the float dtypes run as GPU kernels and must be
    // bit-identical to the CPU conversions (both round to nearest even).
    // Odd length exercises the tail bounds check.
    let data = iota(33);
    let cpu: Tensor<f32, _> = Tensor::from_vec(data.clone(), vec![33], &CPU)?;
    let mt: Tensor<f32, Mt> = Tensor::from_vec(data, vec![33], &dev())?;
    let c = cpu.to::<half::f16>()?.to::<half::bf16>()?.to::<f32>()?;
    let m = mt.to::<half::f16>()?.to::<half::bf16>()?.to::<f32>()?;
    assert_eq!(c.to_vec()?, m.to_vec()?);
    let c = cpu.to::<half::bf16>()?.to::<half::f16>()?.to::<f32>()?;
    let m = mt.to::<half::bf16>()?.to::<half::f16>()?.to::<f32>()?;
    assert_eq!(c.to_vec()?, m.to_vec()?);
    // Zero fill takes the GPU blit path for every dtype.
    let z: Tensor<i64, Mt> = Tensor::zeros(vec![7], &dev())?;
    assert_eq!(z.to_vec()?, vec![0i64; 7]);
    let z: Tensor<half::bf16, Mt> = Tensor::zeros(vec![9], &dev())?;
    assert!(z.to_vec()?.iter().all(|v| *v == half::bf16::from_f32(0.0)));
    Ok(())
}

#[test]
fn int_ops_on_gpu() -> Result<()> {
    // i64/u8 tensors run the dtype-generic kernels on the GPU (no host
    // fallback, no pipeline drain); compare against CPU.
    let a: Vec<i64> = (0..24).map(|i| (i * 37 - 11) as i64).collect();
    let b: Vec<i64> = (0..24).map(|i| (i % 5 + 1) as i64).collect();
    let av: Tensor<i64, Mt> = Tensor::from_vec(a.clone(), vec![4, 6], &dev())?;
    let bv: Tensor<i64, Mt> = Tensor::from_vec(b.clone(), vec![4, 6], &dev())?;
    let ac: Tensor<i64, _> = Tensor::from_vec(a, vec![4, 6], &CPU)?;
    let bc: Tensor<i64, _> = Tensor::from_vec(b, vec![4, 6], &CPU)?;
    assert_eq!(ac.add(&bc)?.to_vec()?, av.add(&bv)?.to_vec()?);
    assert_eq!(ac.mul(&bc)?.to_vec()?, av.mul(&bv)?.to_vec()?);
    assert_eq!(ac.div(&bc)?.to_vec()?, av.div(&bv)?.to_vec()?);
    assert_eq!(ac.maximum(&bc)?.to_vec()?, av.maximum(&bv)?.to_vec()?);
    assert_eq!(
        ac.transpose(0, 1)?.contiguous()?.to_vec()?,
        av.transpose(0, 1)?.contiguous()?.to_vec()?
    );
    let cc = Tensor::cat(&[&ac, &bc], 1)?;
    let cv = Tensor::cat(&[&av, &bv], 1)?;
    assert_eq!(cc.to_vec()?, cv.to_vec()?);
    assert_eq!(
        cc.narrow(1, 2..9)?.contiguous()?.to_vec()?,
        cv.narrow(1, 2..9)?.contiguous()?.to_vec()?
    );
    let ids = vec![3i64, 0, 2, 0];
    let ic: Tensor<i64, _> = Tensor::from_vec(ids.clone(), vec![4], &CPU)?;
    let iv: Tensor<i64, Mt> = Tensor::from_vec(ids, vec![4], &dev())?;
    assert_eq!(ac.index_select(&ic, 0)?.to_vec()?, av.index_select(&iv, 0)?.to_vec()?);

    // u8 binary ops (sums stay below 256: u8 overflow panics on the CPU
    // reference in debug builds).
    let au: Vec<u8> = (0..32).map(|i| (i * 7 % 120) as u8).collect();
    let bu: Vec<u8> = (0..32).map(|i| (i * 3 % 89 + 1) as u8).collect();
    let auv: Tensor<u8, Mt> = Tensor::from_vec(au.clone(), vec![32], &dev())?;
    let buv: Tensor<u8, Mt> = Tensor::from_vec(bu.clone(), vec![32], &dev())?;
    let auc: Tensor<u8, _> = Tensor::from_vec(au, vec![32], &CPU)?;
    let buc: Tensor<u8, _> = Tensor::from_vec(bu, vec![32], &CPU)?;
    assert_eq!(auc.add(&buc)?.to_vec()?, auv.add(&buv)?.to_vec()?);
    assert_eq!(auc.minimum(&buc)?.to_vec()?, auv.minimum(&buv)?.to_vec()?);

    // Values beyond f32's exact integer range survive GPU ops bit-exactly
    // (the integer kernels do no float roundtrip).
    let big = vec![i64::MAX - 1, i64::MIN + 2, 1 << 40, -(1 << 50)];
    let gv: Tensor<i64, Mt> = Tensor::from_vec(big.clone(), vec![4], &dev())?;
    let zv: Tensor<i64, Mt> = Tensor::zeros(vec![4], &dev())?;
    assert_eq!(gv.add(&zv)?.to_vec()?, big);
    Ok(())
}

#[test]
fn cast_edge_semantics() -> Result<()> {
    // GPU float->int casts must match the host `as` semantics: truncate
    // toward zero, saturate out-of-range, NaN -> 0.
    let data = vec![
        1.7f32,
        -1.7,
        0.0,
        -0.0,
        255.9,
        256.3,
        -3.0,
        1e20,
        -1e20,
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
    ];
    let n = data.len();
    let cpu: Tensor<f32, _> = Tensor::from_vec(data.clone(), vec![n], &CPU)?;
    let mt: Tensor<f32, Mt> = Tensor::from_vec(data, vec![n], &dev())?;
    assert_eq!(cpu.to::<i64>()?.to_vec()?, mt.to::<i64>()?.to_vec()?);
    assert_eq!(cpu.to::<u8>()?.to_vec()?, mt.to::<u8>()?.to_vec()?);
    // Integer sources.
    let ids = vec![-5i64, 0, 7, 300, 1 << 30];
    let ic: Tensor<i64, _> = Tensor::from_vec(ids.clone(), vec![5], &CPU)?;
    let iv: Tensor<i64, Mt> = Tensor::from_vec(ids, vec![5], &dev())?;
    assert_eq!(ic.to::<f32>()?.to_vec()?, iv.to::<f32>()?.to_vec()?);
    assert_eq!(ic.to::<u8>()?.to_vec()?, iv.to::<u8>()?.to_vec()?);
    Ok(())
}

// -----------------------------------------------------------------------------
// Elementwise binary / unary, compared against CPU
// -----------------------------------------------------------------------------

macro_rules! cmp_binary {
    ($name:ident, $method:ident) => {
        #[test]
        fn $name() -> Result<()> {
            let a = iota(64);
            let b: Vec<f32> = iota(64).iter().map(|x| x + 0.5).collect();
            let av: Tensor<f32, Mt> = Tensor::from_vec(a.clone(), vec![8, 8], &dev())?;
            let bv: Tensor<f32, Mt> = Tensor::from_vec(b.clone(), vec![8, 8], &dev())?;
            let ac: Tensor<f32, _> = Tensor::from_vec(a, vec![8, 8], &CPU)?;
            let bc: Tensor<f32, _> = Tensor::from_vec(b, vec![8, 8], &CPU)?;
            assert_close(&ac.$method(&bc)?.to_vec()?, &av.$method(&bv)?.to_vec()?, 1e-6);
            Ok(())
        }
    };
}
cmp_binary!(binary_add, add);
cmp_binary!(binary_sub, sub);
cmp_binary!(binary_mul, mul);
cmp_binary!(binary_div, div);
cmp_binary!(binary_maximum, maximum);
cmp_binary!(binary_minimum, minimum);

macro_rules! cmp_unary {
    ($name:ident, $method:ident, $tol:expr) => {
        #[test]
        fn $name() -> Result<()> {
            let a: Vec<f32> = (0..64).map(|i| (i as f32) * 0.05 + 0.1).collect();
            let av: Tensor<f32, Mt> = Tensor::from_vec(a.clone(), vec![64], &dev())?;
            let ac: Tensor<f32, _> = Tensor::from_vec(a, vec![64], &CPU)?;
            assert_close(&ac.$method()?.to_vec()?, &av.$method()?.to_vec()?, $tol);
            Ok(())
        }
    };
}
cmp_unary!(unary_relu, relu, 1e-6);
cmp_unary!(unary_silu, silu, 1e-6);
cmp_unary!(unary_sqr, sqr, 1e-6);
cmp_unary!(unary_sqrt, sqrt, 1e-6);
cmp_unary!(unary_exp, exp, 1e-5);
cmp_unary!(unary_abs, abs, 1e-6);
cmp_unary!(unary_neg, neg, 1e-6);

#[test]
fn scale_affine() -> Result<()> {
    let a = iota(32);
    let av: Tensor<f32, Mt> = Tensor::from_vec(a.clone(), vec![32], &dev())?;
    let ac: Tensor<f32, _> = Tensor::from_vec(a, vec![32], &CPU)?;
    assert_close(&ac.scale(3.5)?.to_vec()?, &av.scale(3.5)?.to_vec()?, 1e-6);
    Ok(())
}

// -----------------------------------------------------------------------------
// Matmul
// -----------------------------------------------------------------------------

#[test]
fn matmul_2d_explicit() -> Result<()> {
    let a: Tensor<f32, Mt> =
        Tensor::from_vec(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], vec![2, 3], &dev())?;
    let b: Tensor<f32, Mt> =
        Tensor::from_vec(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], vec![3, 2], &dev())?;
    assert_close(&a.matmul(&b)?.to_vec()?, &[22.0, 28.0, 49.0, 64.0], 1e-5);
    Ok(())
}

fn cmp_matmul(m: usize, k: usize, n: usize, batch: usize) -> Result<()> {
    let a = iota(batch * m * k);
    let b = iota(batch * k * n);
    let (as_, bs): (Vec<usize>, Vec<usize>) =
        if batch == 1 { (vec![m, k], vec![k, n]) } else { (vec![batch, m, k], vec![batch, k, n]) };
    let av: Tensor<f32, Mt> = Tensor::from_vec(a.clone(), as_.clone(), &dev())?;
    let bv: Tensor<f32, Mt> = Tensor::from_vec(b.clone(), bs.clone(), &dev())?;
    let ac: Tensor<f32, _> = Tensor::from_vec(a, as_, &CPU)?;
    let bc: Tensor<f32, _> = Tensor::from_vec(b, bs, &CPU)?;
    assert_close(&ac.matmul(&bc)?.to_vec()?, &av.matmul(&bv)?.to_vec()?, 1e-4);
    Ok(())
}

#[test]
fn matmul_shapes() -> Result<()> {
    cmp_matmul(4, 5, 6, 1)?;
    cmp_matmul(1, 32, 17, 1)?;
    cmp_matmul(3, 4, 5, 2)?;
    cmp_matmul(8, 8, 8, 3)?;
    Ok(())
}

#[test]
fn gemv_matmul_t_shapes() -> Result<()> {
    // m == 1 matmul_t is the decode hot path (gemv). k % 4 == 0 with aligned
    // offsets takes the vectorized SCALAR4 loop; odd k takes the in-kernel
    // scalar fallback. Values are small and positive: no cancellation in the
    // dot products, so the f16/bf16 input rounding stays within tolerance of
    // the f32 CPU reference, and results stay finite.
    let data =
        |len: usize| -> Vec<f32> { (0..len).map(|i| ((i * 7 + 3) % 23) as f32 * 0.01).collect() };
    for (k, n) in [(512usize, 384usize), (510, 33), (64, 7), (2048, 256), (100, 1)] {
        let a = data(k);
        let w = data(n * k);
        let ac: Tensor<f32, _> = Tensor::from_vec(a.clone(), vec![1, k], &CPU)?;
        let wc: Tensor<f32, _> = Tensor::from_vec(w.clone(), vec![n, k], &CPU)?;
        let expected = ac.matmul_t(&wc)?.to_vec()?;

        let av: Tensor<f32, Mt> = Tensor::from_vec(a.clone(), vec![1, k], &dev())?;
        let wv: Tensor<f32, Mt> = Tensor::from_vec(w.clone(), vec![n, k], &dev())?;
        assert_close(&expected, &av.matmul_t(&wv)?.to_vec()?, 1e-4);

        let av: Tensor<half::f16, Mt> = Tensor::from_vec(to_f16_vec(&a), vec![1, k], &dev())?;
        let wv: Tensor<half::f16, Mt> = Tensor::from_vec(to_f16_vec(&w), vec![n, k], &dev())?;
        assert_close(&expected, &f16_to_f32(&av.matmul_t(&wv)?.to_vec()?), 3e-2);

        let av: Tensor<half::bf16, Mt> = Tensor::from_vec(to_bf16_vec(&a), vec![1, k], &dev())?;
        let wv: Tensor<half::bf16, Mt> = Tensor::from_vec(to_bf16_vec(&w), vec![n, k], &dev())?;
        assert_close(&expected, &bf16_to_f32(&av.matmul_t(&wv)?.to_vec()?), 5e-2);
    }
    Ok(())
}

#[test]
fn gemv_unaligned_view() -> Result<()> {
    // A narrowed lhs view gives the gemv an odd element offset: the kernel
    // must take its scalar path and still match the CPU.
    let k = 64usize;
    let n = 16usize;
    let data =
        |len: usize| -> Vec<f32> { (0..len).map(|i| ((i * 5 + 1) % 19) as f32 * 0.1).collect() };
    let a = data(k + 1);
    let w = data(n * k);
    let ac: Tensor<f32, _> = Tensor::from_vec(a.clone(), vec![1, k + 1], &CPU)?;
    let wc: Tensor<f32, _> = Tensor::from_vec(w.clone(), vec![n, k], &CPU)?;
    let av: Tensor<f32, Mt> = Tensor::from_vec(a, vec![1, k + 1], &dev())?;
    let wv: Tensor<f32, Mt> = Tensor::from_vec(w, vec![n, k], &dev())?;
    let rc = ac.narrow(1, 1..k + 1)?.matmul_t(&wc)?;
    let rv = av.narrow(1, 1..k + 1)?.matmul_t(&wv)?;
    assert_close(&rc.to_vec()?, &rv.to_vec()?, 1e-5);
    Ok(())
}

#[test]
fn matmul_t_and_transposed_view() -> Result<()> {
    // matmul_t exercises a non-contiguous rhs stride pattern.
    let a = iota(6 * 4);
    let b = iota(5 * 4);
    let av: Tensor<f32, Mt> = Tensor::from_vec(a.clone(), vec![6, 4], &dev())?;
    let bv: Tensor<f32, Mt> = Tensor::from_vec(b.clone(), vec![5, 4], &dev())?;
    let ac: Tensor<f32, _> = Tensor::from_vec(a, vec![6, 4], &CPU)?;
    let bc: Tensor<f32, _> = Tensor::from_vec(b, vec![5, 4], &CPU)?;
    assert_close(&ac.matmul_t(&bc)?.to_vec()?, &av.matmul_t(&bv)?.to_vec()?, 1e-4);
    Ok(())
}

// -----------------------------------------------------------------------------
// Layout: transpose, cat/narrow (copy2d / copy_strided)
// -----------------------------------------------------------------------------

#[test]
fn transpose_various() -> Result<()> {
    for dims in [vec![3usize, 4], vec![2, 3, 4], vec![2, 3, 4, 5]] {
        let n: usize = dims.iter().product();
        let data = iota(n);
        let mt: Tensor<f32, Mt> = Tensor::from_vec(data.clone(), dims.clone(), &dev())?;
        let cpu: Tensor<f32, _> = Tensor::from_vec(data, dims.clone(), &CPU)?;
        let (d1, d2) = (0, dims.len() - 1);
        assert_close(
            &cpu.transpose(d1, d2)?.contiguous()?.to_vec()?,
            &mt.transpose(d1, d2)?.contiguous()?.to_vec()?,
            1e-6,
        );
    }
    Ok(())
}

#[test]
fn cat_and_narrow() -> Result<()> {
    let a = iota(2 * 3 * 4);
    let b: Vec<f32> = iota(2 * 2 * 4).iter().map(|x| x + 100.0).collect();
    let av: Tensor<f32, Mt> = Tensor::from_vec(a.clone(), vec![2, 3, 4], &dev())?;
    let bv: Tensor<f32, Mt> = Tensor::from_vec(b.clone(), vec![2, 2, 4], &dev())?;
    let ac: Tensor<f32, _> = Tensor::from_vec(a, vec![2, 3, 4], &CPU)?;
    let bc: Tensor<f32, _> = Tensor::from_vec(b, vec![2, 2, 4], &CPU)?;
    let cv = Tensor::cat(&[&av, &bv], 1)?;
    let cc = Tensor::cat(&[&ac, &bc], 1)?;
    assert_close(&cc.to_vec()?, &cv.to_vec()?, 1e-6);
    // narrow (strided copy back to contiguous)
    let nv = cv.narrow(1, 1..4)?.contiguous()?;
    let nc = cc.narrow(1, 1..4)?.contiguous()?;
    assert_close(&nc.to_vec()?, &nv.to_vec()?, 1e-6);
    Ok(())
}

// -----------------------------------------------------------------------------
// Softmax / norms
// -----------------------------------------------------------------------------

#[test]
fn softmax_cmp() -> Result<()> {
    let data = iota(6 * 10);
    let mt: Tensor<f32, Mt> = Tensor::from_vec(data.clone(), vec![6, 10], &dev())?;
    let cpu: Tensor<f32, _> = Tensor::from_vec(data, vec![6, 10], &CPU)?;
    assert_close(&cpu.softmax()?.to_vec()?, &mt.softmax()?.to_vec()?, 1e-6);
    Ok(())
}

#[test]
fn rms_norm_cmp() -> Result<()> {
    let data = iota(4 * 16);
    let w: Vec<f32> = (0..16).map(|i| 0.5 + i as f32 * 0.03).collect();
    let mt: Tensor<f32, Mt> = Tensor::from_vec(data.clone(), vec![4, 16], &dev())?;
    let wv: Tensor<f32, Mt> = Tensor::from_vec(w.clone(), vec![16], &dev())?;
    let cpu: Tensor<f32, _> = Tensor::from_vec(data, vec![4, 16], &CPU)?;
    let wc: Tensor<f32, _> = Tensor::from_vec(w, vec![16], &CPU)?;
    assert_close(&cpu.rms_norm(&wc, 1e-5)?.to_vec()?, &mt.rms_norm(&wv, 1e-5)?.to_vec()?, 1e-5);
    Ok(())
}

#[test]
fn layer_norm_cmp() -> Result<()> {
    let data = iota(4 * 16);
    let w: Vec<f32> = (0..16).map(|i| 0.5 + i as f32 * 0.03).collect();
    let bias: Vec<f32> = (0..16).map(|i| -0.2 + i as f32 * 0.01).collect();
    let mt: Tensor<f32, Mt> = Tensor::from_vec(data.clone(), vec![4, 16], &dev())?;
    let wv: Tensor<f32, Mt> = Tensor::from_vec(w.clone(), vec![16], &dev())?;
    let bv: Tensor<f32, Mt> = Tensor::from_vec(bias.clone(), vec![16], &dev())?;
    let cpu: Tensor<f32, _> = Tensor::from_vec(data, vec![4, 16], &CPU)?;
    let wc: Tensor<f32, _> = Tensor::from_vec(w, vec![16], &CPU)?;
    let bc: Tensor<f32, _> = Tensor::from_vec(bias, vec![16], &CPU)?;
    assert_close(
        &cpu.layer_norm(&wc, &bc, 1e-5)?.to_vec()?,
        &mt.layer_norm(&wv, &bv, 1e-5)?.to_vec()?,
        1e-5,
    );
    Ok(())
}

// -----------------------------------------------------------------------------
// Reductions
// -----------------------------------------------------------------------------

#[test]
fn reductions_cmp() -> Result<()> {
    let data: Vec<f32> = (0..2 * 3 * 4).map(|i| ((i * 7 + 3) % 11) as f32 - 5.0).collect();
    for dims in [vec![2usize, 3, 4], vec![24]] {
        let n: usize = dims.iter().product();
        let d = data[..n].to_vec();
        let mt: Tensor<f32, Mt> = Tensor::from_vec(d.clone(), dims.clone(), &dev())?;
        let cpu: Tensor<f32, _> = Tensor::from_vec(d, dims.clone(), &CPU)?;
        for dim in 0..dims.len() {
            assert_close(&cpu.max(dim)?.to_vec()?, &mt.max(dim)?.to_vec()?, 1e-6);
            assert_close(&cpu.min(dim)?.to_vec()?, &mt.min(dim)?.to_vec()?, 1e-6);
            assert_close(
                &cpu.sum_keepdim(vec![dim])?.to_vec()?,
                &mt.sum_keepdim(vec![dim])?.to_vec()?,
                1e-5,
            );
            assert_eq!(cpu.argmax(dim)?.to_vec()?, mt.argmax(dim)?.to_vec()?);
            assert_eq!(cpu.argmin(dim)?.to_vec()?, mt.argmin(dim)?.to_vec()?);
        }
    }
    Ok(())
}

// -----------------------------------------------------------------------------
// Broadcast
// -----------------------------------------------------------------------------

#[test]
fn broadcast_ops() -> Result<()> {
    // 2D + row/col, and 3D broadcasting, all vs CPU.
    let a = iota(2 * 3);
    let row = vec![10.0f32, 20.0, 30.0];
    let av: Tensor<f32, Mt> = Tensor::from_vec(a.clone(), vec![2, 3], &dev())?;
    let rv: Tensor<f32, Mt> = Tensor::from_vec(row.clone(), vec![1, 3], &dev())?;
    let ac: Tensor<f32, _> = Tensor::from_vec(a, vec![2, 3], &CPU)?;
    let rc: Tensor<f32, _> = Tensor::from_vec(row, vec![1, 3], &CPU)?;
    assert_close(&ac.broadcast_add(&rc)?.to_vec()?, &av.broadcast_add(&rv)?.to_vec()?, 1e-6);
    assert_close(&ac.broadcast_mul(&rc)?.to_vec()?, &av.broadcast_mul(&rv)?.to_vec()?, 1e-6);
    assert_close(&ac.broadcast_sub(&rc)?.to_vec()?, &av.broadcast_sub(&rv)?.to_vec()?, 1e-6);

    let col = vec![1.0f32, 2.0];
    let cv: Tensor<f32, Mt> = Tensor::from_vec(col.clone(), vec![2, 1], &dev())?;
    let cc: Tensor<f32, _> = Tensor::from_vec(col, vec![2, 1], &CPU)?;
    assert_close(&ac.broadcast_add(&cc)?.to_vec()?, &av.broadcast_add(&cv)?.to_vec()?, 1e-6);
    Ok(())
}

#[test]
fn forced_midbatch_flush_with_scratch() -> Result<()> {
    // Regression test for the scratch-buffer recycle race: >4096 dispatches
    // without a host readback force a mid-batch flush inside dispatch_nd. The
    // op straddling that flush uses a scratch `info` buffer (broadcast dims and
    // strides); if the scratch is deferred to the pool before its dispatch is
    // recorded, the flush recycles it and the *next* op's scratch overwrites it
    // while the recorded dispatch still references it. Shapes alternate so
    // consecutive scratch contents differ and the corruption is observable.
    // The tensors are 1024 elements (4 KiB size class) so the 24-byte scratch
    // buffers are alone in their 256 B size class: the first same-class alloc
    // after the forced flush is the next op's scratch_u32, whose host memcpy
    // lands in the still-referenced buffer.
    let d = dev();
    let n = 1024usize;
    let base: Vec<f32> = (0..n).map(|i| (i % 7) as f32).collect();
    let row32: Vec<f32> = (0..32).map(|i| (i % 5) as f32).collect();
    let row64: Vec<f32> = (0..64).map(|i| (i % 3) as f32).collect();

    let mut xv: Tensor<f32, Mt> = Tensor::from_vec(base.clone(), vec![32, 32], &d)?;
    let r32v: Tensor<f32, Mt> = Tensor::from_vec(row32.clone(), vec![1, 32], &d)?;
    let r64v: Tensor<f32, Mt> = Tensor::from_vec(row64.clone(), vec![1, 64], &d)?;
    let mut xc: Tensor<f32, _> = Tensor::from_vec(base, vec![32, 32], &CPU)?;
    let r32c: Tensor<f32, _> = Tensor::from_vec(row32, vec![1, 32], &CPU)?;
    let r64c: Tensor<f32, _> = Tensor::from_vec(row64, vec![1, 64], &CPU)?;

    for i in 0..4200 {
        if i % 2 == 0 {
            xv = xv.broadcast_add(&r32v)?;
            xc = xc.broadcast_add(&r32c)?;
        } else {
            xv = xv.reshape((16, 64))?.broadcast_add(&r64v)?.reshape((32, 32))?;
            xc = xc.reshape((16, 64))?.broadcast_add(&r64c)?.reshape((32, 32))?;
        }
    }
    assert_close(&xc.to_vec()?, &xv.to_vec()?, 1e-4);
    Ok(())
}

// -----------------------------------------------------------------------------
// index_select / scatter (kv-cache-like)
// -----------------------------------------------------------------------------

#[test]
fn index_select_cmp() -> Result<()> {
    let data = iota(5 * 3);
    let ids = vec![0i64, 2, 4, 1, -1];
    let dv: Tensor<f32, Mt> = Tensor::from_vec(data.clone(), vec![5, 3], &dev())?;
    let iv: Tensor<i64, Mt> = Tensor::from_vec(ids.clone(), vec![5], &dev())?;
    let dc: Tensor<f32, _> = Tensor::from_vec(data, vec![5, 3], &CPU)?;
    let ic: Tensor<i64, _> = Tensor::from_vec(ids, vec![5], &CPU)?;
    assert_close(&dc.index_select(&ic, 0)?.to_vec()?, &dv.index_select(&iv, 0)?.to_vec()?, 1e-6);
    Ok(())
}

// -----------------------------------------------------------------------------
// RoPE
// -----------------------------------------------------------------------------

#[test]
fn rope_cmp() -> Result<()> {
    // x: [b=1, h=2, t=3, d=4]; cos/sin: [max_pos, d/2]
    let b = 1;
    let h = 2;
    let t = 3;
    let d = 4;
    let x = iota(b * h * t * d);
    let max_pos = 10;
    let cos: Vec<f32> = (0..max_pos * d / 2).map(|i| (i as f32 * 0.3).cos()).collect();
    let sin: Vec<f32> = (0..max_pos * d / 2).map(|i| (i as f32 * 0.3).sin()).collect();
    let xv: Tensor<f32, Mt> = Tensor::from_vec(x.clone(), vec![b, h, t, d], &dev())?;
    let cv: Tensor<f32, Mt> = Tensor::from_vec(cos.clone(), vec![max_pos, d / 2], &dev())?;
    let sv: Tensor<f32, Mt> = Tensor::from_vec(sin.clone(), vec![max_pos, d / 2], &dev())?;
    let xc: Tensor<f32, _> = Tensor::from_vec(x, vec![b, h, t, d], &CPU)?;
    let cc: Tensor<f32, _> = Tensor::from_vec(cos, vec![max_pos, d / 2], &CPU)?;
    let sc: Tensor<f32, _> = Tensor::from_vec(sin, vec![max_pos, d / 2], &CPU)?;
    for pos in [0usize, 2, 5] {
        assert_close(&xc.rope(&cc, &sc, pos)?.to_vec()?, &xv.rope(&cv, &sv, pos)?.to_vec()?, 1e-5);
        assert_close(
            &xc.rope_i(&cc, &sc, pos)?.to_vec()?,
            &xv.rope_i(&cv, &sv, pos)?.to_vec()?,
            1e-5,
        );
    }
    Ok(())
}

// -----------------------------------------------------------------------------
// Convolutions
// -----------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
fn cmp_conv1d(
    batch: usize,
    in_c: usize,
    out_c: usize,
    len: usize,
    ks: usize,
    stride: usize,
    padding: usize,
    groups: usize,
) -> Result<()> {
    cmp_conv1d_dilated(batch, in_c, out_c, len, ks, stride, padding, 1, groups)
}

#[allow(clippy::too_many_arguments)]
fn cmp_conv1d_dilated(
    batch: usize,
    in_c: usize,
    out_c: usize,
    len: usize,
    ks: usize,
    stride: usize,
    padding: usize,
    dilation: usize,
    groups: usize,
) -> Result<()> {
    let src = iota(batch * in_c * len);
    let kern = iota(out_c * (in_c / groups) * ks);
    let sv: Tensor<f32, Mt> = Tensor::from_vec(src.clone(), vec![batch, in_c, len], &dev())?;
    let kv: Tensor<f32, Mt> =
        Tensor::from_vec(kern.clone(), vec![out_c, in_c / groups, ks], &dev())?;
    let sc: Tensor<f32, _> = Tensor::from_vec(src, vec![batch, in_c, len], &CPU)?;
    let kc: Tensor<f32, _> = Tensor::from_vec(kern, vec![out_c, in_c / groups, ks], &CPU)?;
    let rc = sc.conv1d(&kc, None, stride, padding, dilation, groups)?;
    let rv = sv.conv1d(&kv, None, stride, padding, dilation, groups)?;
    assert_close(&rc.to_vec()?, &rv.to_vec()?, 1e-4);
    Ok(())
}

#[test]
fn conv1d_cmp() -> Result<()> {
    cmp_conv1d(1, 1, 1, 5, 3, 1, 0, 1)?;
    cmp_conv1d(1, 1, 1, 5, 3, 1, 1, 1)?;
    cmp_conv1d(1, 1, 1, 6, 3, 2, 0, 1)?;
    cmp_conv1d(2, 3, 4, 7, 3, 1, 1, 1)?;
    cmp_conv1d(1, 4, 4, 7, 3, 1, 1, 2)?;
    // Dilated, groups == 1 (the im2col fast path): matches Mimi's SEANet
    // residual blocks, which use dilation > 1 with groups == 1.
    cmp_conv1d_dilated(2, 3, 4, 20, 3, 1, 2, 3, 1)?;
    cmp_conv1d_dilated(1, 2, 2, 25, 3, 1, 9, 9, 1)?;
    Ok(())
}

#[test]
fn conv_transpose1d_cmp() -> Result<()> {
    for (b, ic, oc, len, ks, stride) in [(1, 1, 1, 3, 3, 1), (1, 2, 3, 4, 3, 2), (2, 2, 2, 5, 2, 2)]
    {
        let src = iota(b * ic * len);
        let kern = iota(ic * oc * ks);
        let sv: Tensor<f32, Mt> = Tensor::from_vec(src.clone(), vec![b, ic, len], &dev())?;
        let kv: Tensor<f32, Mt> = Tensor::from_vec(kern.clone(), vec![ic, oc, ks], &dev())?;
        let sc: Tensor<f32, _> = Tensor::from_vec(src, vec![b, ic, len], &CPU)?;
        let kc: Tensor<f32, _> = Tensor::from_vec(kern, vec![ic, oc, ks], &CPU)?;
        let rc = sc.conv_transpose1d(&kc, None, stride, 0, 0, 1)?;
        let rv = sv.conv_transpose1d(&kv, None, stride, 0, 0, 1)?;
        assert_close(&rc.to_vec()?, &rv.to_vec()?, 1e-4);
    }
    Ok(())
}

// -----------------------------------------------------------------------------
// f16 compute path (validated against the f32 CPU reference, loose tolerance
// since inputs/outputs are f16-rounded; kernels accumulate in f32).
// -----------------------------------------------------------------------------

fn to_f16_vec(v: &[f32]) -> Vec<half::f16> {
    v.iter().map(|&x| half::f16::from_f32(x)).collect()
}

fn f16_to_f32(v: &[half::f16]) -> Vec<f32> {
    v.iter().map(|x| x.to_f32()).collect()
}

#[test]
fn f16_matmul_gemm_and_gemv() -> Result<()> {
    // GEMV (m=1) and a general GEMM (m>1).
    for (m, k, n) in [(1usize, 512usize, 384usize), (16, 128, 64)] {
        let a = iota(m * k);
        let b = iota(k * n);
        let av: Tensor<half::f16, Mt> = Tensor::from_vec(to_f16_vec(&a), vec![m, k], &dev())?;
        let bv: Tensor<half::f16, Mt> = Tensor::from_vec(to_f16_vec(&b), vec![k, n], &dev())?;
        let ac: Tensor<f32, _> = Tensor::from_vec(a, vec![m, k], &CPU)?;
        let bc: Tensor<f32, _> = Tensor::from_vec(b, vec![k, n], &CPU)?;
        let got = f16_to_f32(&av.matmul(&bv)?.to_vec()?);
        assert_close(&ac.matmul(&bc)?.to_vec()?, &got, 3e-2);
    }
    Ok(())
}

#[test]
fn f16_elementwise_and_norm() -> Result<()> {
    let a: Vec<f32> = (0..64).map(|i| (i as f32) * 0.05 + 0.1).collect();
    let av: Tensor<half::f16, Mt> = Tensor::from_vec(to_f16_vec(&a), vec![64], &dev())?;
    let ac: Tensor<f32, _> = Tensor::from_vec(a.clone(), vec![64], &CPU)?;
    assert_close(&ac.silu()?.to_vec()?, &f16_to_f32(&av.silu()?.to_vec()?), 3e-2);

    let b: Vec<f32> = a.iter().map(|x| x + 0.5).collect();
    let bv: Tensor<half::f16, Mt> = Tensor::from_vec(to_f16_vec(&b), vec![64], &dev())?;
    let bc: Tensor<f32, _> = Tensor::from_vec(b, vec![64], &CPU)?;
    assert_close(&ac.add(&bc)?.to_vec()?, &f16_to_f32(&av.add(&bv)?.to_vec()?), 3e-2);

    // rms_norm and softmax over rows.
    let data = iota(4 * 16);
    let w: Vec<f32> = (0..16).map(|i| 0.5 + i as f32 * 0.03).collect();
    let dv: Tensor<half::f16, Mt> = Tensor::from_vec(to_f16_vec(&data), vec![4, 16], &dev())?;
    let wv: Tensor<half::f16, Mt> = Tensor::from_vec(to_f16_vec(&w), vec![16], &dev())?;
    let dc: Tensor<f32, _> = Tensor::from_vec(data.clone(), vec![4, 16], &CPU)?;
    let wc: Tensor<f32, _> = Tensor::from_vec(w, vec![16], &CPU)?;
    assert_close(
        &dc.rms_norm(&wc, 1e-5)?.to_vec()?,
        &f16_to_f32(&dv.rms_norm(&wv, 1e-5)?.to_vec()?),
        3e-2,
    );
    assert_close(&dc.softmax()?.to_vec()?, &f16_to_f32(&dv.softmax()?.to_vec()?), 3e-2);
    Ok(())
}

#[test]
fn f16_index_select_and_rope() -> Result<()> {
    // index_select (embedding-like) with f16 data.
    let data = iota(5 * 3);
    let ids = vec![0i64, 2, 4, 1];
    let dv: Tensor<half::f16, Mt> = Tensor::from_vec(to_f16_vec(&data), vec![5, 3], &dev())?;
    let iv: Tensor<i64, Mt> = Tensor::from_vec(ids.clone(), vec![4], &dev())?;
    let dc: Tensor<f32, _> = Tensor::from_vec(data, vec![5, 3], &CPU)?;
    let ic: Tensor<i64, _> = Tensor::from_vec(ids, vec![4], &CPU)?;
    assert_close(
        &dc.index_select(&ic, 0)?.to_vec()?,
        &f16_to_f32(&dv.index_select(&iv, 0)?.to_vec()?),
        1e-3,
    );

    // rope
    let (b, h, t, d, mp) = (1, 2, 3, 4, 10);
    let x = iota(b * h * t * d);
    let cos: Vec<f32> = (0..mp * d / 2).map(|i| (i as f32 * 0.3).cos()).collect();
    let sin: Vec<f32> = (0..mp * d / 2).map(|i| (i as f32 * 0.3).sin()).collect();
    let xv: Tensor<half::f16, Mt> = Tensor::from_vec(to_f16_vec(&x), vec![b, h, t, d], &dev())?;
    let cv: Tensor<half::f16, Mt> = Tensor::from_vec(to_f16_vec(&cos), vec![mp, d / 2], &dev())?;
    let sv: Tensor<half::f16, Mt> = Tensor::from_vec(to_f16_vec(&sin), vec![mp, d / 2], &dev())?;
    let xc: Tensor<f32, _> = Tensor::from_vec(x, vec![b, h, t, d], &CPU)?;
    let cc: Tensor<f32, _> = Tensor::from_vec(cos, vec![mp, d / 2], &CPU)?;
    let sc: Tensor<f32, _> = Tensor::from_vec(sin, vec![mp, d / 2], &CPU)?;
    assert_close(
        &xc.rope(&cc, &sc, 2)?.to_vec()?,
        &f16_to_f32(&xv.rope(&cv, &sv, 2)?.to_vec()?),
        3e-2,
    );
    Ok(())
}

// -----------------------------------------------------------------------------
// bf16 compute path (ushort storage, f32 compute; validated against the f32
// CPU reference with a loose tolerance — bf16 has 8 mantissa bits).
// -----------------------------------------------------------------------------

fn to_bf16_vec(v: &[f32]) -> Vec<half::bf16> {
    v.iter().map(|&x| half::bf16::from_f32(x)).collect()
}

fn bf16_to_f32(v: &[half::bf16]) -> Vec<f32> {
    v.iter().map(|x| x.to_f32()).collect()
}

#[test]
fn bf16_gpu_roundtrip_exact() -> Result<()> {
    // a + 0 forces a GPU LOAD/STORE round trip through the bf16 kernel path;
    // bf16 -> f32 is exact and f32 -> bf16 RNE round-trips exactly, so the
    // output must be bit-identical to the input (incl. negatives and zeros).
    let data: Vec<half::bf16> =
        to_bf16_vec(&[0.0, -0.0, 1.0, -1.5, std::f32::consts::PI, -65504.0, 1e-8, 3.0e38]);
    let n = data.len();
    let a: Tensor<half::bf16, Mt> = Tensor::from_vec(data.clone(), vec![n], &dev())?;
    let z: Tensor<half::bf16, Mt> = Tensor::zeros(vec![n], &dev())?;
    assert_eq!(a.add(&z)?.to_vec()?, data);
    Ok(())
}

#[test]
fn bf16_matmul_gemm_and_gemv() -> Result<()> {
    for (m, k, n) in [(1usize, 512usize, 384usize), (16, 128, 64)] {
        let a = iota(m * k);
        let b = iota(k * n);
        let av: Tensor<half::bf16, Mt> = Tensor::from_vec(to_bf16_vec(&a), vec![m, k], &dev())?;
        let bv: Tensor<half::bf16, Mt> = Tensor::from_vec(to_bf16_vec(&b), vec![k, n], &dev())?;
        let ac: Tensor<f32, _> = Tensor::from_vec(a, vec![m, k], &CPU)?;
        let bc: Tensor<f32, _> = Tensor::from_vec(b, vec![k, n], &CPU)?;
        let got = bf16_to_f32(&av.matmul(&bv)?.to_vec()?);
        assert_close(&ac.matmul(&bc)?.to_vec()?, &got, 5e-2);
    }
    Ok(())
}

#[test]
fn bf16_elementwise_and_norm() -> Result<()> {
    let a: Vec<f32> = (0..64).map(|i| (i as f32) * 0.05 + 0.1).collect();
    let av: Tensor<half::bf16, Mt> = Tensor::from_vec(to_bf16_vec(&a), vec![64], &dev())?;
    let ac: Tensor<f32, _> = Tensor::from_vec(a.clone(), vec![64], &CPU)?;
    assert_close(&ac.silu()?.to_vec()?, &bf16_to_f32(&av.silu()?.to_vec()?), 5e-2);

    let b: Vec<f32> = a.iter().map(|x| x + 0.5).collect();
    let bv: Tensor<half::bf16, Mt> = Tensor::from_vec(to_bf16_vec(&b), vec![64], &dev())?;
    let bc: Tensor<f32, _> = Tensor::from_vec(b, vec![64], &CPU)?;
    assert_close(&ac.add(&bc)?.to_vec()?, &bf16_to_f32(&av.add(&bv)?.to_vec()?), 5e-2);

    let data = iota(4 * 16);
    let w: Vec<f32> = (0..16).map(|i| 0.5 + i as f32 * 0.03).collect();
    let dv: Tensor<half::bf16, Mt> = Tensor::from_vec(to_bf16_vec(&data), vec![4, 16], &dev())?;
    let wv: Tensor<half::bf16, Mt> = Tensor::from_vec(to_bf16_vec(&w), vec![16], &dev())?;
    let dc: Tensor<f32, _> = Tensor::from_vec(data.clone(), vec![4, 16], &CPU)?;
    let wc: Tensor<f32, _> = Tensor::from_vec(w, vec![16], &CPU)?;
    assert_close(
        &dc.rms_norm(&wc, 1e-5)?.to_vec()?,
        &bf16_to_f32(&dv.rms_norm(&wv, 1e-5)?.to_vec()?),
        5e-2,
    );
    assert_close(&dc.softmax()?.to_vec()?, &bf16_to_f32(&dv.softmax()?.to_vec()?), 5e-2);
    Ok(())
}

#[test]
fn bf16_index_select_and_rope() -> Result<()> {
    let data = iota(5 * 3);
    let ids = vec![0i64, 2, 4, 1, -1];
    let dv: Tensor<half::bf16, Mt> = Tensor::from_vec(to_bf16_vec(&data), vec![5, 3], &dev())?;
    let iv: Tensor<i64, Mt> = Tensor::from_vec(ids.clone(), vec![5], &dev())?;
    let dc: Tensor<f32, _> = Tensor::from_vec(data, vec![5, 3], &CPU)?;
    let ic: Tensor<i64, _> = Tensor::from_vec(ids, vec![5], &CPU)?;
    assert_close(
        &dc.index_select(&ic, 0)?.to_vec()?,
        &bf16_to_f32(&dv.index_select(&iv, 0)?.to_vec()?),
        5e-3,
    );

    let (b, h, t, d, mp) = (1, 2, 3, 4, 10);
    let x = iota(b * h * t * d);
    let cos: Vec<f32> = (0..mp * d / 2).map(|i| (i as f32 * 0.3).cos()).collect();
    let sin: Vec<f32> = (0..mp * d / 2).map(|i| (i as f32 * 0.3).sin()).collect();
    let xv: Tensor<half::bf16, Mt> = Tensor::from_vec(to_bf16_vec(&x), vec![b, h, t, d], &dev())?;
    let cv: Tensor<half::bf16, Mt> = Tensor::from_vec(to_bf16_vec(&cos), vec![mp, d / 2], &dev())?;
    let sv: Tensor<half::bf16, Mt> = Tensor::from_vec(to_bf16_vec(&sin), vec![mp, d / 2], &dev())?;
    let xc: Tensor<f32, _> = Tensor::from_vec(x, vec![b, h, t, d], &CPU)?;
    let cc: Tensor<f32, _> = Tensor::from_vec(cos, vec![mp, d / 2], &CPU)?;
    let sc: Tensor<f32, _> = Tensor::from_vec(sin, vec![mp, d / 2], &CPU)?;
    assert_close(
        &xc.rope(&cc, &sc, 2)?.to_vec()?,
        &bf16_to_f32(&xv.rope(&cv, &sv, 2)?.to_vec()?),
        5e-2,
    );
    Ok(())
}

/// Every combination of operations around a product, against running them one after the other
/// on the CPU, in f32 from the same values.
fn check_forward_around<T: xn::WithDTypeF>(k: usize, n: usize, tol: f32) -> Result<()> {
    use xn::inplace_ops::UnaryOp;
    use xn::nn::{Around, LayerNorm, Linear};
    fn run<T: xn::WithDTypeF, S: xn::WithDTypeF, B: xn::Backend>(
        (k, n): (usize, usize),
        parts: usize,
        activation: Option<UnaryOp>,
        dev: &B,
    ) -> Result<Vec<f32>> {
        // Values `T` holds exactly, stored as `S`.
        let t = |seed: usize, len: usize, scale: f32| -> Vec<S> {
            let value = |i| ((i * 7919 + seed * 104729) % 2003) as f32 / 1001.0 - 1.0;
            (0..len).map(|i| S::from_f32(T::from_f32(value(i) * scale).to_f32())).collect()
        };
        let has = |bit: usize| parts & (1 << bit) != 0;
        let x = Tensor::from_vec(t(1, k, 2.0), (1, 1, k), dev)?;
        let mut linear = Linear::new(Tensor::from_vec(t(2, n * k, 0.2), (n, k), dev)?);
        if has(0) {
            linear = linear.with_bias(Tensor::from_vec(t(3, n, 1.0), n, dev)?);
        }
        let ln_weight = Tensor::from_vec(t(4, k, 1.0), k, dev)?;
        let norm = LayerNorm::new(ln_weight, Tensor::from_vec(t(5, k, 0.5), k, dev)?, 1e-5)?;
        let ada = Tensor::from_vec(t(6, 2 * k + n, 0.5), (1, 1, 2 * k + n), dev)?;
        let residual = Tensor::from_vec(t(7, n, 1.0), (1, 1, n), dev)?;
        let around = Around {
            norm: has(1).then_some(&norm),
            modulate: has(2).then_some(&ada),
            activation,
            residual: has(3).then_some(&residual),
            gate: has(4).then_some((&ada, 2 * k)),
        };
        let out = linear.forward_around(&x, &around)?;
        assert_eq!(out.dims(), &[1, 1, n]);
        Ok(out.to_vec()?.into_iter().map(|v| v.to_f32()).collect())
    }
    for parts in 0..32 {
        for activation in [None, Some(UnaryOp::GeluErf), Some(UnaryOp::Silu), Some(UnaryOp::Relu)] {
            let cpu = run::<T, f32, _>((k, n), parts, activation, &CPU)?;
            let mt = run::<T, T, _>((k, n), parts, activation, &dev())?;
            assert_close(&cpu, &mt, tol);
        }
    }
    Ok(())
}

#[test]
fn forward_around() -> Result<()> {
    // Rows of whole and partial simdgroup rounds, an output that does not fill its simdgroups,
    // and shapes the kernel leaves to the composed form.
    for (k, n) in [(384, 1152), (512, 30), (32, 384), (144, 7), (130, 8), (2304, 64)] {
        check_forward_around::<f32>(k, n, 2e-4)?;
    }
    check_forward_around::<half::bf16>(384, 256, 3e-2)?;
    check_forward_around::<half::f16>(384, 256, 5e-3)
}

/// Attention from the packed projection in one pass, against its two steps.
fn check_qkv_sdpa_decode<T: xn::WithDTypeF>(tol: f32) -> Result<()> {
    let dev = dev();
    let t = |seed: usize, len: usize| -> Vec<T> {
        let value = |i| ((i * 7919 + seed * 104729) % 2003) as f32 / 1001.0 - 1.0;
        (0..len).map(|i| T::from_f32(value(i))).collect()
    };
    let (b, h, cap) = (2, 3, 48);
    for d in [32, 64, 128] {
        let hd = h * d;
        let scale = 1.0 / (d as f32).sqrt();
        let qkv = Tensor::from_vec(t(1, b * 3 * hd), (b, 1, 3 * hd), &dev)?;
        let cos = Tensor::from_vec(t(2, d / 2), (1, d / 2), &dev)?;
        let sin = Tensor::from_vec(t(3, d / 2), (1, d / 2), &dev)?;
        for past in [0, 1, 7, 8, 40, cap - 1] {
            let cache = |seed| Tensor::from_vec(t(seed, b * cap * hd), (b, cap, h, d), &dev);
            let (k, v) = (cache(4)?, cache(5)?);
            let q = qkv.qkv_rope_cache(&k, &v, &cos, &sin, h, d, past, false)?.unwrap();
            let seen = 0..past + 1;
            let (ks, vs) = (k.narrow(1, seen.clone())?, v.narrow(1, seen)?);
            let want = q.sdpa_decode(&ks, &vs, None, scale)?;
            let (k2, v2) = (cache(4)?, cache(5)?);
            let got = qkv.qkv_sdpa_decode(&k2, &v2, &cos, &sin, h, d, past, scale)?.unwrap();
            assert_eq!(got.dims(), want.dims());
            for (got, want) in [(got, want), (k2, k), (v2, v)] {
                let host = |t: Tensor<T, Mt>| -> Result<Vec<f32>> {
                    Ok(t.to_vec()?.into_iter().map(|v| v.to_f32()).collect())
                };
                assert_close(&host(want)?, &host(got)?, tol);
            }
        }
        // A full cache has no room for the position.
        let full = Tensor::zeros((b, cap, h, d), &dev)?;
        assert!(qkv.qkv_sdpa_decode(&full, &full, &cos, &sin, h, d, cap, scale)?.is_none());
    }
    Ok(())
}

#[test]
fn qkv_sdpa_decode() -> Result<()> {
    check_qkv_sdpa_decode::<f32>(1e-5)?;
    check_qkv_sdpa_decode::<half::bf16>(1.5e-2)?;
    check_qkv_sdpa_decode::<half::f16>(5e-3)
}

fn check_q8_0_weights<T: xn::WithDTypeF>(tol: f32) -> Result<()> {
    use xn::inplace_ops::UnaryOp;
    use xn::metal_backend::q8::Q8;
    use xn::nn::{Around, LayerNorm, Linear};
    use xn::{BackendQ, ModuleT, WithDTypeF};
    let dev = dev();
    let (n, k) = (96, 512);
    let t = |seed: usize, len: usize| -> Vec<f32> {
        // Values `T` holds exactly.
        let value = |i| ((i * 7919 + seed * 104729) % 2003) as f32 / 1001.0 - 1.0;
        (0..len).map(|i| T::from_f32(value(i)).to_f32()).collect()
    };
    // Small enough that the sums do not outgrow the 16-bit formats' precision.
    let w: Vec<f32> = t(1, n * k).into_iter().map(|w| w / 16.0).collect();
    let bias = t(2, n);
    fn quantized<T: xn::WithDTypeF>(
        w: &[f32],
        bias: &[f32],
        dev: &Mt,
    ) -> Result<<Q8<T> as BackendQ>::LinearQ> {
        let t = |v: &[f32]| v.iter().map(|&v| T::from_f32(v)).collect::<Vec<T>>();
        let (n, k) = (bias.len(), w.len() / bias.len());
        let linear = Linear::new(Tensor::from_vec(t(w), (n, k), dev)?);
        Q8::<T>::from_linear(linear.with_bias(Tensor::from_vec(t(bias), n, dev)?))
    }
    let layer = quantized::<T>(&w, &bias, &dev)?;
    let dense = quantized::<f32>(&w, &bias, &dev)?.dequantize()?.to_vec()?;
    assert!(dense.iter().zip(&w).all(|(a, b)| (a - b).abs() < 3e-4));
    // Rows multiplied by the quants, then more than that, through a dense weight: both match the
    // CPU on the dequantized weight.
    let cpu = Linear::new(Tensor::from_vec(dense, (n, k), &CPU)?)
        .with_bias(Tensor::from_vec(bias, n, &CPU)?);
    for m in [1, 3, 16, 40] {
        let x = t(3, m * k);
        let want = cpu.forward(&Tensor::from_vec(x.clone(), (1, m, k), &CPU)?)?;
        let x = x.into_iter().map(T::from_f32).collect();
        let got = layer.forward(&Tensor::from_vec(x, (1, m, k), &dev)?)?;
        assert_eq!(got.dims(), want.dims());
        let got: Vec<f32> = got.to_vec()?.into_iter().map(|v| v.to_f32()).collect();
        assert_close(&want.to_vec()?, &got, tol);
        // With the operations around it.
        fn around<L: ModuleT>(
            layer: &L,
            (m, n, k): (usize, usize, usize),
            t: impl Fn(usize, usize) -> Vec<f32>,
            dev: &L::B,
        ) -> Result<Vec<f32>> {
            let t = |seed, len| t(seed, len).into_iter().map(L::T::from_f32).collect::<Vec<_>>();
            let norm = LayerNorm::new(
                Tensor::from_vec(t(4, k), k, dev)?,
                Tensor::from_vec(t(5, k), k, dev)?,
                1e-5,
            )?;
            let residual = Tensor::from_vec(t(6, m * n), (1, m, n), dev)?;
            let around = Around {
                norm: Some(&norm),
                activation: Some(UnaryOp::GeluErf),
                residual: Some(&residual),
                ..Default::default()
            };
            let x = Tensor::from_vec(t(7, m * k), (1, m, k), dev)?;
            let out = layer.forward_around(&x, &around)?.to_vec()?;
            Ok(out.into_iter().map(|v| v.to_f32()).collect())
        }
        let (want, got) = (around(&cpu, (m, n, k), t, &CPU)?, around(&layer, (m, n, k), t, &dev)?);
        assert_close(&want, &got, tol);
    }
    Ok(())
}

#[test]
fn q8_0_weights_match_cpu() -> Result<()> {
    check_q8_0_weights::<f32>(1e-4)?;
    check_q8_0_weights::<half::bf16>(3e-2)?;
    check_q8_0_weights::<half::f16>(5e-3)
}
