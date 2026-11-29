use super::*;
use crate::engine::quant::{GGML_TYPE_F32, GGML_TYPE_Q4_0, GGML_TYPE_Q8_0};

/// A fixed xorshift stream, so every test input is the same on every run and machine.
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        // In [-1, 1), on a 1/1024 grid, so sums stay exact enough to compare.
        ((self.0 >> 40) % 2048) as f32 / 1024.0 - 1.0
    }
    fn vec(&mut self, n: usize) -> Vec<f32> {
        (0..n).map(|_| self.next()).collect()
    }
}

const COLS: usize = 64;
const ROWS: usize = 5;
const RANK: usize = 3;
const TOKENS: usize = 4;

/// A base weight of `ROWS` rows of `COLS` values in `ty`, built from random blocks.
fn base(ty: u32, rng: &mut Rng) -> FrozenWeight {
    let mut data = Vec::new();
    for _ in 0..ROWS * COLS / 32 {
        let d: u16 = 0x2C00 + (rng.0 % 256) as u16; // a small positive f16 scale
        data.extend_from_slice(&d.to_le_bytes());
        let n = if ty == GGML_TYPE_Q4_0 { 16 } else { 32 };
        for _ in 0..n {
            rng.next();
            data.push((rng.0 >> 32) as u8);
        }
    }
    FrozenWeight::new(ty, COLS, ROWS, data).expect("base weight")
}

fn dense(w: &FrozenWeight) -> Vec<f32> {
    let mut out = vec![0f32; w.rows() * w.cols()];
    for o in 0..w.rows() {
        w.row(o, &mut out[o * w.cols()..(o + 1) * w.cols()])
            .expect("row");
    }
    out
}

fn layer(ty: u32, seed: u64) -> (FrozenWeight, Vec<f32>, Vec<f32>, Vec<f32>) {
    let mut rng = Rng(seed);
    let w = base(ty, &mut rng);
    let a = rng.vec(RANK * COLS);
    let b = rng.vec(ROWS * RANK);
    let x = rng.vec(TOKENS * COLS);
    (w, a, b, x)
}

/// The LoRA formula written out densely in f64, the slow way.
fn reference_forward(w: &FrozenWeight, a: &[f32], b: &[f32], x: &[f32], scale: f64) -> Vec<f64> {
    let wd = dense(w);
    let mut y = vec![0f64; TOKENS * ROWS];
    for t in 0..TOKENS {
        for o in 0..ROWS {
            let mut s = 0f64;
            for i in 0..COLS {
                let mut delta = 0f64;
                for r in 0..RANK {
                    delta += f64::from(b[o * RANK + r]) * f64::from(a[r * COLS + i]);
                }
                s += f64::from(x[t * COLS + i]) * (f64::from(wd[o * COLS + i]) + scale * delta);
            }
            y[t * ROWS + o] = s;
        }
    }
    y
}

#[test]
fn forward_matches_dense_reference_q4_0_and_q8_0() {
    for ty in [GGML_TYPE_Q4_0, GGML_TYPE_Q8_0] {
        let (w, a, b, x) = layer(ty, 0x1234_5678_9abc_def1);
        let l = LoraLinear::new(&w, a.clone(), b.clone(), RANK, 6.0).expect("layer");
        let y = l.forward(&x, TOKENS).expect("forward");
        let r = reference_forward(&w, &a, &b, &x, 2.0);
        for (got, want) in y.iter().zip(&r) {
            assert!(
                (f64::from(*got) - want).abs() < 1e-3 * (1.0 + want.abs()),
                "{got} vs {want}"
            );
        }
    }
}

#[test]
fn lora_b_zero_is_base_only() {
    let (w, a, _, x) = layer(GGML_TYPE_Q8_0, 7);
    let l = LoraLinear::new(&w, a, vec![0.0; ROWS * RANK], RANK, 16.0).expect("layer");
    let y = l.forward(&x, TOKENS).expect("forward");
    let wd = dense(&w);
    for t in 0..TOKENS {
        for o in 0..ROWS {
            let s: f64 = (0..COLS)
                .map(|i| f64::from(x[t * COLS + i]) * f64::from(wd[o * COLS + i]))
                .sum();
            assert_eq!(y[t * ROWS + o], s as f32);
        }
    }
}

/// `loss = sum(y * c)`, so `dL/dy = c`. The loss is linear in x, in A and in B one at a time,
/// so a central difference is exact up to rounding. The tolerance is about 7 times the worst
/// rounding error seen; a gradient off by 1% fails it.
fn loss(l: &LoraLinear<'_>, x: &[f32], c: &[f32]) -> f64 {
    let y = l.forward(x, TOKENS).expect("forward");
    y.iter()
        .zip(c)
        .map(|(y, c)| f64::from(*y) * f64::from(*c))
        .sum()
}

fn check_close(analytic: f32, numeric: f64, what: &str) {
    assert!(
        (f64::from(analytic) - numeric).abs() < 1e-3 * (1.0 + numeric.abs()),
        "{what}: analytic {analytic} vs finite difference {numeric}"
    );
}

#[test]
fn finite_difference_checks_dx_da_db() {
    for ty in [GGML_TYPE_Q4_0, GGML_TYPE_Q8_0, GGML_TYPE_F32] {
        let (w, a, b, x) = if ty == GGML_TYPE_F32 {
            let mut rng = Rng(99);
            let wf = rng.vec(ROWS * COLS);
            let bytes = wf.iter().flat_map(|v| v.to_le_bytes()).collect();
            let w = FrozenWeight::new(GGML_TYPE_F32, COLS, ROWS, bytes).expect("f32 base");
            (
                w,
                rng.vec(RANK * COLS),
                rng.vec(ROWS * RANK),
                rng.vec(TOKENS * COLS),
            )
        } else {
            layer(ty, 0xfeed_beef)
        };
        let c = Rng(42).vec(TOKENS * ROWS);
        let l = LoraLinear::new(&w, a.clone(), b.clone(), RANK, 8.0).expect("layer");
        let mut g = l.zero_grads();
        let dx = l.backward(&x, &c, TOKENS, &mut g).expect("backward");
        let h = 1.0 / 64.0;

        for i in 0..x.len() {
            let (mut xp, mut xm) = (x.clone(), x.clone());
            xp[i] += h;
            xm[i] -= h;
            let n = (loss(&l, &xp, &c) - loss(&l, &xm, &c)) / (2.0 * f64::from(h));
            check_close(dx[i], n, &format!("dx[{i}]"));
        }
        for i in 0..a.len() {
            let (mut ap, mut am) = (a.clone(), a.clone());
            ap[i] += h;
            am[i] -= h;
            let lp = LoraLinear::new(&w, ap, b.clone(), RANK, 8.0).expect("layer");
            let lm = LoraLinear::new(&w, am, b.clone(), RANK, 8.0).expect("layer");
            let n = (loss(&lp, &x, &c) - loss(&lm, &x, &c)) / (2.0 * f64::from(h));
            check_close(g.a[i], n, &format!("dA[{i}]"));
        }
        for i in 0..b.len() {
            let (mut bp, mut bm) = (b.clone(), b.clone());
            bp[i] += h;
            bm[i] -= h;
            let lp = LoraLinear::new(&w, a.clone(), bp, RANK, 8.0).expect("layer");
            let lm = LoraLinear::new(&w, a.clone(), bm, RANK, 8.0).expect("layer");
            let n = (loss(&lp, &x, &c) - loss(&lm, &x, &c)) / (2.0 * f64::from(h));
            check_close(g.b[i], n, &format!("dB[{i}]"));
        }
    }
}

#[test]
fn backward_accumulates_into_the_grads() {
    let (w, a, b, x) = layer(GGML_TYPE_Q4_0, 3);
    let c = Rng(5).vec(TOKENS * ROWS);
    let l = LoraLinear::new(&w, a, b, RANK, 4.0).expect("layer");
    let mut once = l.zero_grads();
    l.backward(&x, &c, TOKENS, &mut once).expect("backward");
    let mut twice = l.zero_grads();
    l.backward(&x, &c, TOKENS, &mut twice).expect("backward");
    l.backward(&x, &c, TOKENS, &mut twice).expect("backward");
    for (o, t) in once
        .a
        .iter()
        .chain(&once.b)
        .zip(twice.a.iter().chain(&twice.b))
    {
        assert_eq!(*t, 2.0 * o);
    }
}

#[test]
fn forward_and_backward_are_bit_identical_run_to_run() {
    let run = || {
        let (w, a, b, x) = layer(GGML_TYPE_Q4_0, 11);
        let l = LoraLinear::new(&w, a, b, RANK, 16.0).expect("layer");
        let y = l.forward(&x, TOKENS).expect("forward");
        let mut g = l.zero_grads();
        let dx = l.backward(&x, &y, TOKENS, &mut g).expect("backward");
        let bits = |v: &[f32]| v.iter().map(|f| f.to_bits()).collect::<Vec<_>>();
        (bits(&y), bits(&dx), bits(&g.a), bits(&g.b))
    };
    assert_eq!(run(), run());
}

#[test]
fn shapes_are_checked() {
    let (w, a, b, x) = layer(GGML_TYPE_Q8_0, 1);
    assert!(
        LoraLinear::new(&w, a[1..].to_vec(), b.clone(), RANK, 1.0).is_err(),
        "short A"
    );
    assert!(
        LoraLinear::new(&w, a.clone(), b[1..].to_vec(), RANK, 1.0).is_err(),
        "short B"
    );
    assert!(
        LoraLinear::new(&w, a.clone(), b.clone(), 0, 1.0).is_err(),
        "rank 0"
    );
    assert!(
        LoraLinear::new(&w, a.clone(), b.clone(), RANK, f32::NAN).is_err(),
        "NaN alpha"
    );
    let l = LoraLinear::new(&w, a, b, RANK, 1.0).expect("layer");
    assert!(l.forward(&x[1..], TOKENS).is_err(), "short x");
    assert!(l.forward(&x, 0).is_err(), "no tokens");
    let mut g = l.zero_grads();
    assert!(
        l.backward(&x, &[0.0; 3], TOKENS, &mut g).is_err(),
        "short dy"
    );
}

#[test]
fn frozen_weight_byte_length_must_match() {
    let row = 36; // 64 Q4_0 values
    assert!(FrozenWeight::new(GGML_TYPE_Q4_0, 64, 2, vec![0; 2 * row]).is_ok());
    assert!(FrozenWeight::new(GGML_TYPE_Q4_0, 64, 2, vec![0; 2 * row - 1]).is_err());
    assert!(FrozenWeight::new(GGML_TYPE_Q4_0, 64, 2, vec![0; 2 * row + 1]).is_err());
    assert!(FrozenWeight::new(GGML_TYPE_Q4_0, 63, 2, vec![0; 2 * row]).is_err());
    assert!(
        FrozenWeight::new(GGML_TYPE_Q4_0, 64, 0, vec![]).is_err(),
        "no rows"
    );
    assert!(
        FrozenWeight::new(GGML_TYPE_Q4_0, 64, usize::MAX, vec![]).is_err(),
        "overflow"
    );
    let w = FrozenWeight::new(GGML_TYPE_Q4_0, 64, 2, vec![0; 2 * row]).expect("weight");
    let mut out = [0f32; 64];
    assert!(w.row(2, &mut out).is_err(), "row past the end");
    assert!(w.row(0, &mut out[..63]).is_err(), "short destination");
}

#[test]
fn alpha_zero_scales_by_one_as_llama_cpp() {
    let (w, a, b, x) = layer(GGML_TYPE_Q8_0, 21);
    let zero = LoraLinear::new(&w, a.clone(), b.clone(), RANK, 0.0).expect("alpha 0");
    let rank = LoraLinear::new(&w, a, b, RANK, RANK as f32).expect("alpha = rank");
    assert_eq!(
        zero.forward(&x, TOKENS).expect("forward"),
        rank.forward(&x, TOKENS).expect("forward")
    );
}

/// The layout comes from the adapter file, not from this module's own indexing: an adapter
/// written with llama.cpp's shapes (`lora_a` ne [cols, rank], `lora_b` ne [rank, rows]) and read
/// back through the shared GGUF reader gives `y = s B (A x)` worked by hand. Rank 2 with no
/// symmetric values, so reading either matrix transposed gives a different `y`.
#[test]
fn adapter_file_layout_drives_the_layer() {
    use crate::gguf::{encode_f32, Adapter, OutTensor, Value};
    let (cols, rows) = (3usize, 2usize);
    let kv = vec![
        (
            "general.architecture".to_string(),
            Value::Str("gemma4".into()),
        ),
        ("general.type".to_string(), Value::Str("adapter".into())),
        ("adapter.type".to_string(), Value::Str("lora".into())),
        ("adapter.lora.alpha".to_string(), Value::F32(4.0)),
    ];
    let bytes = encode_f32(
        &kv,
        &[
            OutTensor {
                name: "blk.0.attn_q.weight.lora_a",
                dims: &[3, 2],
                values: &[1.0, 2.0, 3.0, 10.0, 20.0, 30.0],
            },
            OutTensor {
                name: "blk.0.attn_q.weight.lora_b",
                dims: &[2, 2],
                values: &[1.0, 2.0, 0.0, 100.0],
            },
        ],
    )
    .expect("encode");
    let dir = std::env::temp_dir().join(format!("fl-engine-layout-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("dir");
    let p = dir.join("adapter.gguf");
    std::fs::write(&p, bytes).expect("write");
    let ad = Adapter::load(&p).expect("load");
    std::fs::remove_dir_all(&dir).expect("cleanup");
    let (ta, tb) = (&ad.header.tensors[0], &ad.header.tensors[1]);
    let rank = ta.dims[1] as usize;
    assert_eq!(
        (
            ta.dims[0] as usize,
            tb.dims[0] as usize,
            tb.dims[1] as usize
        ),
        (cols, rank, rows)
    );
    let zero = vec![0; cols * rows * 4];
    let w = FrozenWeight::new(GGML_TYPE_F32, cols, rows, zero).expect("zero base");
    let (a, b) = (ad.values[0].clone(), ad.values[1].clone());
    let l = LoraLinear::new(&w, a, b, rank, 4.0).expect("layer");
    // A rows [1,2,3] and [10,20,30]: A x = [6, 60]. B rows [1,2] and [0,100]. s = 4 / 2.
    // y = 2 * [6 + 120, 6000]. Reading A transposed gives A x = [24, 42]; B transposed, y0 = 12.
    assert_eq!(
        l.forward(&[1.0, 1.0, 1.0], 1).expect("forward"),
        vec![252.0, 12000.0]
    );
}

/// A pinned result: a change to the reduction order or the accumulator type changes these bits,
/// which a run-to-run comparison in one process cannot see. The same bits are expected on Linux
/// x86 and macOS arm64 (IEEE f32/f64 arithmetic, no fused multiply-add, no libm call).
#[test]
fn forward_and_backward_golden_bits() {
    let (w, a, b, x) = layer(GGML_TYPE_Q4_0, 11);
    let l = LoraLinear::new(&w, a, b, RANK, 16.0).expect("layer");
    let y = l.forward(&x, TOKENS).expect("forward");
    let mut g = l.zero_grads();
    let dx = l.backward(&x, &y, TOKENS, &mut g).expect("backward");
    let fold = |v: &[f32]| {
        v.iter()
            .fold(0u64, |h, f| h.rotate_left(5) ^ u64::from(f.to_bits()))
    };
    assert_eq!(
        (fold(&y), fold(&dx), fold(&g.a), fold(&g.b)),
        (
            12989495183612128359,
            7249532809469224081,
            7113741892448475380,
            16410256231492221062
        )
    );
}
