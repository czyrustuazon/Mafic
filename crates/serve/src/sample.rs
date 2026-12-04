//! Host-side token sampling: penalties, then min-p and top-k, then top-p over the
//! survivors' renormalized probabilities at the temperature.

use std::collections::HashMap;

/// Sampling settings of one request. Defaults follow llama-server.
#[derive(Clone, Debug)]
pub struct SampleParams {
    /// ≤ 0: greedy (argmax).
    pub temperature: f32,
    /// 0 = off.
    pub top_k: usize,
    /// 1 = off.
    pub top_p: f32,
    /// 0 = off. Drops tokens below `min_p` × the top token's probability.
    pub min_p: f32,
    /// OpenAI penalties over the generated tokens: logit -= presence·[count > 0] + frequency·count.
    pub presence_penalty: f32,
    pub frequency_penalty: f32,
    pub seed: Option<u64>,
}

impl Default for SampleParams {
    fn default() -> Self {
        Self { temperature: 0.8, top_k: 40, top_p: 0.95, min_p: 0.05, presence_penalty: 0.0, frequency_penalty: 0.0, seed: None }
    }
}

impl SampleParams {
    pub fn greedy(&self) -> bool {
        self.temperature <= 0.0
    }

    /// Whether the full logits are needed (otherwise the GPU argmax is the answer).
    pub fn needs_logits(&self) -> bool {
        !self.greedy() || self.presence_penalty != 0.0 || self.frequency_penalty != 0.0
    }
}

/// SplitMix64: small, seedable, good enough for sampling.
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Self(seed)
    }

    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform in [0, 1).
    pub fn next_f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }
}

/// Per-request sampler state.
pub struct Sampler {
    pub params: SampleParams,
    rng: Rng,
    counts: HashMap<u32, u32>,
}

impl Sampler {
    pub fn new(params: SampleParams) -> Self {
        let seed = params.seed.unwrap_or_else(|| {
            let t = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap_or_default();
            t.as_nanos() as u64 ^ (std::process::id() as u64) << 32
        });
        Self { params, rng: Rng::new(seed), counts: HashMap::new() }
    }

    /// Record a generated token (for the penalties).
    pub fn accept(&mut self, tok: u32) {
        *self.counts.entry(tok).or_default() += 1;
    }

    /// Pick the next token from `logits` (modified in place by the penalties).
    pub fn sample(&mut self, logits: &mut [f32]) -> u32 {
        let p = &self.params;
        if p.presence_penalty != 0.0 || p.frequency_penalty != 0.0 {
            for (&t, &n) in &self.counts {
                if let Some(l) = logits.get_mut(t as usize) {
                    *l -= p.presence_penalty + p.frequency_penalty * n as f32;
                }
            }
        }
        if p.greedy() {
            return argmax(logits);
        }
        // Candidates: the top-k (or every token), best first. With min-p, tokens whose
        // probability is below min_p × the top one's (logit < max + T·ln(min_p)) can never
        // be picked, so they are dropped in one pass (usually leaving a handful).
        // (Plain comparisons, so the max pass vectorizes; NaN never compares greater.)
        let max = logits.iter().fold(f32::NEG_INFINITY, |m, &l| if l > m { l } else { m });
        if !max.is_finite() {
            return argmax(logits);
        }
        let mut floor = if p.min_p > 0.0 { max + p.temperature * p.min_p.min(1.0).ln() } else { f32::MIN };
        let by_logit = |a: &u32, b: &u32| logits[*b as usize].total_cmp(&logits[*a as usize]);
        // Gather candidates ≥ floor. With top-k, whenever the buffer reaches 2k, keep its best
        // k and raise the floor to the k-th logit, so most tokens fail one comparison.
        let cap = if p.top_k > 0 { 2 * p.top_k } else { usize::MAX };
        let mut idx: Vec<u32> = Vec::with_capacity(if p.top_k > 0 { cap } else { 1024 });
        for (i, &l) in logits.iter().enumerate() {
            if l >= floor && l <= max {
                idx.push(i as u32);
                if idx.len() == cap {
                    idx.select_nth_unstable_by(p.top_k - 1, by_logit);
                    idx.truncate(p.top_k);
                    floor = logits[idx[p.top_k - 1] as usize];
                }
            }
        }
        if p.top_k > 0 && p.top_k < idx.len() {
            idx.select_nth_unstable_by(p.top_k - 1, by_logit);
            idx.truncate(p.top_k);
        }
        idx.sort_unstable_by(by_logit);
        // Softmax at the temperature (max subtracted).
        let max = logits[idx[0] as usize];
        let mut probs: Vec<f64> = idx.iter().map(|&i| (((logits[i as usize] - max) / p.temperature) as f64).exp()).collect();
        let sum: f64 = probs.iter().sum();
        probs.iter_mut().for_each(|q| *q /= sum);
        // min-p, then top-p (keeping at least one token).
        let mut keep = probs.len();
        if p.min_p > 0.0 {
            let floor = probs[0] * p.min_p as f64;
            keep = probs.iter().take_while(|&&q| q >= floor).count().max(1);
        }
        if p.top_p < 1.0 {
            let mut acc = 0.0;
            for (i, &q) in probs[..keep].iter().enumerate() {
                acc += q;
                if acc >= p.top_p as f64 {
                    keep = i + 1;
                    break;
                }
            }
        }
        let total: f64 = probs[..keep].iter().sum();
        let mut r = self.rng.next_f64() * total;
        for (i, &q) in probs[..keep].iter().enumerate() {
            r -= q;
            if r < 0.0 {
                return idx[i];
            }
        }
        idx[keep - 1]
    }
}

pub fn argmax(logits: &[f32]) -> u32 {
    let mut best = 0;
    for (i, &l) in logits.iter().enumerate() {
        if l > logits[best] {
            best = i;
        }
    }
    best as u32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn greedy_and_penalties() {
        let mut s = Sampler::new(SampleParams { temperature: 0.0, ..Default::default() });
        assert_eq!(s.sample(&mut [0.0, 3.0, 1.0]), 1);
        s.params.frequency_penalty = 2.5;
        s.accept(1);
        assert_eq!(s.sample(&mut [0.0, 3.0, 1.0]), 2);
    }

    #[test]
    fn top_k_one_is_greedy_and_seed_repeats() {
        let logits = [0.5f32, 2.0, 1.9, -1.0];
        let mut s = Sampler::new(SampleParams { top_k: 1, seed: Some(7), ..Default::default() });
        for _ in 0..20 {
            assert_eq!(s.sample(&mut logits.clone()), 1);
        }
        let draw = |seed| {
            let mut s = Sampler::new(SampleParams { top_k: 0, top_p: 1.0, min_p: 0.0, temperature: 1.0, seed: Some(seed), ..Default::default() });
            (0..50).map(|_| s.sample(&mut logits.clone())).collect::<Vec<_>>()
        };
        assert_eq!(draw(3), draw(3));
        let d = draw(3);
        assert!(d.contains(&1) && d.contains(&2), "both near-tied tokens get sampled: {d:?}");
    }

    #[test]
    fn min_p_and_top_p_cut_the_tail() {
        // p ≈ [0.67, 0.24, 0.09, ~0]: min_p 0.2 keeps 2; top_p 0.5 keeps 1.
        let logits = [2.0f32, 1.0, 0.0, -20.0];
        let mut s = Sampler::new(SampleParams { top_k: 0, top_p: 1.0, min_p: 0.2, temperature: 1.0, seed: Some(1), ..Default::default() });
        for _ in 0..200 {
            assert!(s.sample(&mut logits.clone()) < 2);
        }
        s.params.min_p = 0.0;
        s.params.top_p = 0.5;
        for _ in 0..200 {
            assert_eq!(s.sample(&mut logits.clone()), 0);
        }
    }
}

#[cfg(test)]
mod bench {
    use super::*;

    #[test]
    #[ignore]
    fn sample_cost() {
        let mut rng = Rng::new(9);
        let logits: Vec<f32> = (0..151_936).map(|_| (rng.next_f64() * 20.0 - 10.0) as f32).collect();
        let mut buf = logits.clone();
        for (name, params) in [
            ("defaults", SampleParams::default()),
            ("top_k 40 only", SampleParams { min_p: 0.0, top_p: 1.0, ..Default::default() }),
            ("no top_k / min_p", SampleParams { min_p: 0.0, top_k: 0, ..Default::default() }),
        ] {
            let mut s = Sampler::new(SampleParams { seed: Some(1), ..params });
            let t = std::time::Instant::now();
            for _ in 0..200 {
                buf.copy_from_slice(&logits);
                s.sample(&mut buf);
            }
            println!("sample ({name}): {:.3} ms", t.elapsed().as_secs_f64() * 1e3 / 200.0);
        }
        let t = std::time::Instant::now();
        for _ in 0..200 {
            buf.copy_from_slice(&logits);
            std::hint::black_box(argmax(&buf));
        }
        println!("argmax: {:.3} ms", t.elapsed().as_secs_f64() * 1e3 / 200.0);
    }
}
