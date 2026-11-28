//! CPU references and test data for the matmul kernels.
//!
//! Test values are multiples of 1/256 in [-1, 1], so they are exact in f16 and the f16 and
//! f32 weight variants see identical numbers. References accumulate in f64 and also return
//! Σ|a·b| per output, which scales the f32-accumulation tolerance.

/// Deterministic test values: multiples of 1/256 in [-1, 1].
pub fn test_values(len: usize, seed: u32) -> Vec<f32> {
    let mut state = seed.wrapping_mul(0x9E37_79B9) | 1;
    (0..len)
        .map(|_| {
            // xorshift32
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            ((state % 513) as i32 - 256) as f32 / 256.0
        })
        .collect()
}

/// f32 → IEEE half bits for values that are exactly representable as normal halves (or
/// zero). Panics otherwise: test data is built to be exact.
pub fn f32_to_f16_exact(x: f32) -> u16 {
    if x == 0.0 {
        return if x.is_sign_negative() { 0x8000 } else { 0 };
    }
    let bits = x.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32 - 127 + 15;
    let mant = bits & 0x7f_ffff;
    assert!(
        (1..31).contains(&exp) && mant & 0x1fff == 0,
        "{x} is not exactly representable as a normal f16"
    );
    sign | ((exp as u16) << 10) | (mant >> 13) as u16
}

pub fn to_f16_bits(values: &[f32]) -> Vec<u16> {
    values.iter().map(|&v| f32_to_f16_exact(v)).collect()
}

/// Reference output plus Σ|terms| for each output element.
pub struct Reference {
    pub values: Vec<f64>,
    pub abs_sums: Vec<f64>,
}

/// y[r] = dot(w[r, :], x) for `rows` (indices into the N rows of a row-major N×K matrix).
pub fn gemv_ref(w: &[f32], x: &[f32], k: usize, rows: &[usize]) -> Reference {
    let mut out = Reference {
        values: vec![0.0; rows.len()],
        abs_sums: vec![0.0; rows.len()],
    };
    parallel_rows(rows, &mut out, |r| dot_ref(&w[r * k..(r + 1) * k], x));
    out
}

/// C[mi, :] for the listed rows `mi` of A (M×K) against B (N×K): output row-major
/// `rows.len() × n`.
pub fn gemm_ref(a: &[f32], b: &[f32], n: usize, k: usize, rows: &[usize]) -> Reference {
    let len = rows.len() * n;
    let mut out = Reference {
        values: vec![0.0; len],
        abs_sums: vec![0.0; len],
    };
    let cells: Vec<usize> = (0..len).collect();
    parallel_rows(&cells, &mut out, |cell| {
        let (mi, ni) = (rows[cell / n], cell % n);
        dot_ref(&a[mi * k..(mi + 1) * k], &b[ni * k..(ni + 1) * k])
    });
    out
}

fn dot_ref(a: &[f32], b: &[f32]) -> (f64, f64) {
    a.iter().zip(b).fold((0.0, 0.0), |(s, abs), (&x, &y)| {
        let t = x as f64 * y as f64;
        (s + t, abs + t.abs())
    })
}

/// Fill `out[i] = f(items[i])` across threads (references for big shapes are slow).
fn parallel_rows(items: &[usize], out: &mut Reference, f: impl Fn(usize) -> (f64, f64) + Sync) {
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get());
    let chunk = items.len().div_ceil(threads).max(1);
    std::thread::scope(|s| {
        for ((idx, vals), sums) in items
            .chunks(chunk)
            .zip(out.values.chunks_mut(chunk))
            .zip(out.abs_sums.chunks_mut(chunk))
        {
            let f = &f;
            s.spawn(move || {
                for ((&i, v), a) in idx.iter().zip(vals).zip(sums) {
                    (*v, *a) = f(i);
                }
            });
        }
    });
}

/// Worst ratio of |gpu − ref| to the allowed error (≤ 1 passes). The bound is a
/// random-walk f32-accumulation estimate: 4·√K·ε·Σ|a·b| + 1e-6. A non-finite GPU value
/// (e.g. a NaN-poisoned output the kernel never wrote) counts as infinite error.
pub fn worst_error_ratio(gpu: &[f32], reference: &Reference, k: usize) -> f64 {
    assert_eq!(gpu.len(), reference.values.len(), "output/reference length mismatch");
    let scale = 4.0 * (k as f64).sqrt() * f32::EPSILON as f64;
    gpu.iter()
        .zip(&reference.values)
        .zip(&reference.abs_sums)
        .map(|((&g, &r), &abs)| {
            if g.is_finite() {
                (g as f64 - r).abs() / (scale * abs + 1e-6)
            } else {
                f64::INFINITY
            }
        })
        .fold(0.0, f64::max)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f16_conversion_matches_known_bits() {
        assert_eq!(f32_to_f16_exact(1.0), 0x3c00);
        assert_eq!(f32_to_f16_exact(-2.0), 0xc000);
        assert_eq!(f32_to_f16_exact(1.0 / 256.0), 0x1c00);
        assert_eq!(f32_to_f16_exact(-255.0 / 256.0), 0xbbf8);
        assert_eq!(f32_to_f16_exact(0.0), 0);
    }

    #[test]
    fn test_values_are_f16_exact_and_bounded() {
        for v in test_values(10_000, 7) {
            assert!((-1.0..=1.0).contains(&v));
            f32_to_f16_exact(v);
        }
    }

    #[test]
    fn unwritten_outputs_fail_the_check() {
        let r = Reference { values: vec![1.0, 2.0], abs_sums: vec![1.0, 2.0] };
        assert!(worst_error_ratio(&[1.0, f32::NAN], &r, 4).is_infinite());
        assert!(worst_error_ratio(&[1.0, 2.0], &r, 4) <= 1.0);
    }

    #[test]
    fn gemm_ref_matches_naive() {
        let (m, n, k) = (3, 5, 7);
        let a = test_values(m * k, 1);
        let b = test_values(n * k, 2);
        let r = gemm_ref(&a, &b, n, k, &[0, 2]);
        for (ri, &mi) in [0usize, 2].iter().enumerate() {
            for ni in 0..n {
                let want: f64 = (0..k).map(|i| a[mi * k + i] as f64 * b[ni * k + i] as f64).sum();
                assert_eq!(r.values[ri * n + ni], want);
            }
        }
    }
}
