//! Quantized weight types the runtime supports (from the Qwen3 Q4_K_M GGUFs: F32, Q4_K,
//! Q6_K) and CPU reference dequantization, ported from ggml `dequantize_row_q4_K` /
//! `dequantize_row_q6_K`.

/// Weight storage type. Values match the `QTYPE` the shaders are compiled with.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum QType {
    F32,
    Q4K,
    Q6K,
}

pub const QK: usize = 256;

impl QType {
    /// Bytes per 256-element block.
    pub fn block_bytes(self) -> usize {
        match self {
            QType::F32 => 1024,
            QType::Q4K => 144,
            QType::Q6K => 210,
        }
    }
    pub fn label(self) -> &'static str {
        match self {
            QType::F32 => "f32",
            QType::Q4K => "q4k",
            QType::Q6K => "q6k",
        }
    }
    /// Bytes for a `rows × k` matrix (k % 256 == 0).
    pub fn matrix_bytes(self, rows: usize, k: usize) -> usize {
        rows * (k / QK) * self.block_bytes()
    }
}

pub fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h >> 15) as u32) << 31;
    let exp = ((h >> 10) & 0x1f) as u32;
    let mant = (h & 0x3ff) as u32;
    let bits = match (exp, mant) {
        (0, 0) => sign,
        (0, m) => {
            // Subnormal: renormalize.
            let mut e = 127 - 15 + 1;
            let mut m = m;
            while m & 0x400 == 0 {
                m <<= 1;
                e -= 1;
            }
            sign | ((e as u32) << 23) | ((m & 0x3ff) << 13)
        }
        (0x1f, 0) => sign | 0x7f80_0000,
        (0x1f, m) => sign | 0x7f80_0000 | (m << 13),
        (e, m) => sign | ((e + 127 - 15) << 23) | (m << 13),
    };
    f32::from_bits(bits)
}

/// Round-to-nearest-even f32 → f16 bits (normal range; values here are small).
pub fn f32_to_f16(x: f32) -> u16 {
    let bits = x.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let mant = bits & 0x7f_ffff;
    if exp == 0xff {
        return sign | 0x7c00 | if mant != 0 { 0x200 } else { 0 };
    }
    let e = exp - 127 + 15;
    if e >= 0x1f {
        return sign | 0x7c00;
    }
    if e <= 0 {
        if e < -10 {
            return sign;
        }
        let m = mant | 0x80_0000;
        let shift = (14 - e) as u32;
        let half = 1u32 << (shift - 1);
        let rounded = (m + half - 1 + ((m >> shift) & 1)) >> shift;
        return sign | rounded as u16;
    }
    let mut h = ((e as u32) << 10) | (mant >> 13);
    let rem = mant & 0x1fff;
    if rem > 0x1000 || (rem == 0x1000 && (h & 1) == 1) {
        h += 1;
    }
    sign | h as u16
}

fn half_at(b: &[u8], i: usize) -> f32 {
    f16_to_f32(u16::from_le_bytes([b[i], b[i + 1]]))
}

fn scale_min_k4(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        ((q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4), (q[j + 4] >> 4) | ((q[j] >> 6) << 4))
    }
}

pub fn dequant_q4k_block(b: &[u8], out: &mut [f32]) {
    let d = half_at(b, 0);
    let dmin = half_at(b, 2);
    let scales = &b[4..16];
    let mut q = &b[16..144];
    let mut is = 0;
    let mut y = 0;
    for _ in (0..QK).step_by(64) {
        let (sc, m) = scale_min_k4(is, scales);
        let (d1, m1) = (d * sc as f32, dmin * m as f32);
        let (sc, m) = scale_min_k4(is + 1, scales);
        let (d2, m2) = (d * sc as f32, dmin * m as f32);
        for l in 0..32 {
            out[y + l] = d1 * (q[l] & 0xF) as f32 - m1;
        }
        for l in 0..32 {
            out[y + 32 + l] = d2 * (q[l] >> 4) as f32 - m2;
        }
        y += 64;
        q = &q[32..];
        is += 2;
    }
}

pub fn dequant_q6k_block(b: &[u8], out: &mut [f32]) {
    let d = half_at(b, 208);
    for n in 0..2 {
        let ql = &b[64 * n..];
        let qh = &b[128 + 32 * n..];
        let sc = &b[192 + 8 * n..];
        let y = &mut out[128 * n..];
        for l in 0..32 {
            let is = l / 16;
            let q1 = ((ql[l] & 0xF) | ((qh[l] & 3) << 4)) as i32 - 32;
            let q2 = ((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) as i32 - 32;
            let q3 = ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) as i32 - 32;
            let q4 = ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) as i32 - 32;
            y[l] = d * (sc[is] as i8) as f32 * q1 as f32;
            y[l + 32] = d * (sc[is + 2] as i8) as f32 * q2 as f32;
            y[l + 64] = d * (sc[is + 4] as i8) as f32 * q3 as f32;
            y[l + 96] = d * (sc[is + 6] as i8) as f32 * q4 as f32;
        }
    }
}

/// Dequantize `bytes` (whole blocks) of type `q` to f32.
pub fn dequantize(q: QType, bytes: &[u8]) -> Vec<f32> {
    let bb = q.block_bytes();
    assert_eq!(bytes.len() % bb, 0, "partial block");
    let mut out = vec![0f32; bytes.len() / bb * QK];
    for (blk, o) in bytes.chunks_exact(bb).zip(out.chunks_exact_mut(QK)) {
        match q {
            QType::F32 => {
                for (v, c) in o.iter_mut().zip(blk.chunks_exact(4)) {
                    *v = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                }
            }
            QType::Q4K => dequant_q4k_block(blk, o),
            QType::Q6K => dequant_q6k_block(blk, o),
        }
    }
    out
}

/// Deterministic xorshift bytes.
pub fn random_bytes(len: usize, seed: u32) -> Vec<u8> {
    let mut s = seed.wrapping_mul(0x9E37_79B9) | 1;
    (0..len)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            (s >> 11) as u8
        })
        .collect()
}

/// Random but well-formed weights: quant blocks get small positive scales so values stay
/// in a sane range (≈ ±0.5); F32 gets values in [-0.5, 0.5].
pub fn random_weights(q: QType, rows: usize, k: usize, seed: u32) -> Vec<u8> {
    let mut b = random_bytes(q.matrix_bytes(rows, k), seed);
    let bb = q.block_bytes();
    match q {
        QType::F32 => {
            for (i, c) in b.chunks_exact_mut(4).enumerate() {
                let v = ((i as u32).wrapping_mul(2_654_435_761) >> 8) as f32 / (1 << 24) as f32 - 0.5;
                c.copy_from_slice(&v.to_le_bytes());
            }
        }
        QType::Q4K => {
            for (i, blk) in b.chunks_exact_mut(bb).enumerate() {
                let d = 0.002 + (i % 7) as f32 * 0.0005;
                blk[0..2].copy_from_slice(&f32_to_f16(d).to_le_bytes());
                blk[2..4].copy_from_slice(&f32_to_f16(d * 0.5).to_le_bytes());
            }
        }
        QType::Q6K => {
            for (i, blk) in b.chunks_exact_mut(bb).enumerate() {
                let d = 0.0005 + (i % 5) as f32 * 0.0001;
                blk[208..210].copy_from_slice(&f32_to_f16(d).to_le_bytes());
            }
        }
    }
    b
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f16_round_trips() {
        for &x in &[0.0f32, 1.0, -2.5, 0.000_5, 65504.0, 1e-5, -3.14159] {
            let back = f16_to_f32(f32_to_f16(x));
            assert!((back - x).abs() <= x.abs() * 1e-3 + 1e-7, "{x} -> {back}");
        }
        assert_eq!(f16_to_f32(0x3c00), 1.0);
        assert_eq!(f32_to_f16(1.0), 0x3c00);
    }

    #[test]
    fn q4k_known_block() {
        // d = 1, dmin = 0, scale 1 for sub-block 0 → values equal the low nibbles.
        let mut b = vec![0u8; 144];
        b[0..2].copy_from_slice(&f32_to_f16(1.0).to_le_bytes());
        b[4] = 1; // scale for j = 0
        for (l, q) in b[16..48].iter_mut().enumerate() {
            *q = (l % 16) as u8 | 0xF0;
        }
        let mut out = vec![0f32; 256];
        dequant_q4k_block(&b, &mut out);
        for l in 0..32 {
            assert_eq!(out[l], (l % 16) as f32);
        }
        // Sub-block 1 (high nibbles of the same bytes) has scale 0.
        assert!(out[32..64].iter().all(|&v| v == 0.0));
    }

    #[test]
    fn q6k_known_block() {
        // All q = 0 → value (0 - 32) * d * scale.
        let mut b = vec![0u8; 210];
        b[192..208].fill(2);
        b[208..210].copy_from_slice(&f32_to_f16(0.5).to_le_bytes());
        let mut out = vec![0f32; 256];
        dequant_q6k_block(&b, &mut out);
        assert!(out.iter().all(|&v| v == -32.0));
    }
}
