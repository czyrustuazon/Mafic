//! M4b: pick tuned kernel configs from the per-device profile DB at runtime.
//!
//! Rows are usable only when their `fingerprint` matches the running device + driver and
//! their `spv_hash` matches the SPIR-V embedded in this build; anything else is stale and
//! ignored. Lookup: exact shape → nearest shape of the same kernel + dtype (log-distance on
//! M, N, K) → built-in default. The defaults mirror the seeds in
//! `configs/tuning_profiles.yaml` (GEMM 64×64×16, 4×4 per thread).

use anyhow::Result;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use vulkan_llm_runtime::{shader, DeviceContext};

use crate::matmul::{GemmConfig, GemvConfig, WeightType};
use crate::quant::QType;
use crate::profile_db::{Entry, ProfileDb, Shape};

/// Env var overriding the directory that holds `<slug>.json` profiles.
pub const PROFILE_DIR_ENV: &str = "VULKAN_LLM_PROFILE_DIR";

pub fn gemv_params(c: &GemvConfig) -> BTreeMap<String, u32> {
    BTreeMap::from([("wg_size".into(), c.wg_size), ("rows".into(), c.rows)])
}

pub fn gemm_params(c: &GemmConfig) -> BTreeMap<String, u32> {
    BTreeMap::from([
        ("bm".into(), c.bm),
        ("bn".into(), c.bn),
        ("bk".into(), c.bk),
        ("tm".into(), c.tm),
        ("tn".into(), c.tn),
    ])
}

fn gemv_from_params(p: &BTreeMap<String, u32>) -> Option<GemvConfig> {
    Some(GemvConfig { wg_size: *p.get("wg_size")?, rows: *p.get("rows")? })
}

fn gemm_from_params(p: &BTreeMap<String, u32>) -> Option<GemmConfig> {
    Some(GemmConfig {
        bm: *p.get("bm")?,
        bn: *p.get("bn")?,
        bk: *p.get("bk")?,
        tm: *p.get("tm")?,
        tn: *p.get("tn")?,
    })
}

pub fn dtype_label(wtype: WeightType) -> String {
    format!("{}w_f32acc", wtype.label())
}

/// Where a selected config came from.
#[derive(Debug, Clone, PartialEq)]
pub enum Source {
    Exact,
    /// Nearest tuned shape (its bucket) of the same kernel + dtype.
    Nearest(String),
    Default,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Selected<C> {
    pub config: C,
    pub source: Source,
}

/// Usable rows of one device's profile.
#[derive(Debug, Default)]
pub struct KernelProfiles {
    entries: Vec<Entry>,
    /// Rows dropped for a fingerprint or `spv_hash` mismatch.
    pub stale: usize,
    pub path: Option<PathBuf>,
}

impl KernelProfiles {
    /// No profile: every lookup returns the default.
    pub fn empty() -> Self {
        Self::default()
    }

    /// `$VULKAN_LLM_PROFILE_DIR/<slug>.json`, else `<workspace>/profiles/autotune/<slug>.json`.
    pub fn default_path(ctx: &DeviceContext) -> PathBuf {
        let dir = std::env::var_os(PROFILE_DIR_ENV).map(PathBuf::from).unwrap_or_else(|| {
            let manifest = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
            manifest
                .parent()
                .and_then(|p| p.parent())
                .unwrap_or(&manifest)
                .join("profiles/autotune")
        });
        dir.join(format!("{}.json", ctx.slug()))
    }

    /// Load the default profile for `ctx`. A missing file is not an error (defaults are
    /// used, with a log line); a malformed one is.
    pub fn load_for(ctx: &DeviceContext) -> Result<Self> {
        let path = Self::default_path(ctx);
        if !path.exists() {
            log::info!("no autotune profile at {}; using default kernel configs", path.display());
            return Ok(Self::empty());
        }
        Self::load(ctx, &path)
    }

    pub fn load(ctx: &DeviceContext, path: &Path) -> Result<Self> {
        let text = std::fs::read_to_string(path)?;
        let db: ProfileDb = serde_json::from_str(&text)?;
        let fingerprint = ctx.fingerprint();
        let mut this = Self::from_entries(db.entries, &fingerprint, |kernel, dtype| {
            shader(&shader_name(kernel, dtype)?).map(|s| s.spv_hash)
        });
        this.path = Some(path.to_path_buf());
        log::info!(
            "autotune profile {}: {} usable row(s), {} stale",
            path.display(),
            this.entries.len(),
            this.stale
        );
        Ok(this)
    }

    /// Keep rows measured on `fingerprint` with the current SPIR-V (`spv_for(kernel, dtype)`).
    fn from_entries(
        entries: Vec<Entry>,
        fingerprint: &str,
        spv_for: impl Fn(&str, &str) -> Option<&'static str>,
    ) -> Self {
        let total = entries.len();
        let entries: Vec<Entry> = entries
            .into_iter()
            .filter(|e| {
                e.fingerprint == fingerprint
                    && spv_for(&e.kernel_id, &e.dtype).is_some_and(|h| h == e.spv_hash)
            })
            .collect();
        Self { stale: total - entries.len(), entries, path: None }
    }

    fn lookup<C>(
        &self,
        kernel: &str,
        dtype: &str,
        shape: Shape,
        parse: impl Fn(&BTreeMap<String, u32>) -> Option<C>,
        default: C,
    ) -> Selected<C> {
        let candidates = self
            .entries
            .iter()
            .filter(|e| e.kernel_id == kernel && e.dtype == dtype && e.variant == "scalar");
        let mut best: Option<(f64, &Entry)> = None;
        for e in candidates {
            let d = log_distance(shape, e.shape);
            if best.map_or(true, |(bd, _)| d < bd) {
                best = Some((d, e));
            }
        }
        match best.and_then(|(d, e)| parse(&e.params).map(|c| (d, e, c))) {
            Some((d, _, config)) if d == 0.0 => Selected { config, source: Source::Exact },
            Some((_, e, config)) => Selected { config, source: Source::Nearest(e.shape_bucket.clone()) },
            None => Selected { config: default, source: Source::Default },
        }
    }

    pub fn gemv(&self, wtype: WeightType, n: u32, k: u32) -> Selected<GemvConfig> {
        let dtype = dtype_label(wtype);
        self.lookup("gemv", &dtype, Shape { m: 1, n, k }, gemv_from_params, GemvConfig::default())
    }

    pub fn gemm(&self, wtype: WeightType, m: u32, n: u32, k: u32) -> Selected<GemmConfig> {
        let dtype = dtype_label(wtype);
        self.lookup("gemm", &dtype, Shape { m, n, k }, gemm_from_params, GemmConfig::default())
    }

    /// M6a: quantized/batched GEMV (`gemv_q_<type>` shaders), dtype = the weight type label.
    pub fn gemv_q(&self, q: QType, n: u32, k: u32, default: GemvConfig) -> Selected<GemvConfig> {
        self.lookup("gemv_q", q.label(), Shape { m: 1, n, k }, gemv_from_params, default)
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}

/// `gemv` + `f16w_f32acc` → `gemv_f16`; `gemv_q` + `q4k` → `gemv_q_q4k`.
fn shader_name(kernel: &str, dtype: &str) -> Option<String> {
    match dtype.strip_suffix("w_f32acc") {
        Some(w) => Some(format!("{kernel}_{w}")),
        None if kernel == "gemv_q" => Some(format!("{kernel}_{dtype}")),
        None => None,
    }
}

fn log_distance(a: Shape, b: Shape) -> f64 {
    let d = |x: u32, y: u32| ((x.max(1) as f64).ln() - (y.max(1) as f64).ln()).abs();
    d(a.m, b.m) + d(a.n, b.n) + d(a.k, b.k)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn row(kernel: &str, dtype: &str, shape: Shape, params: BTreeMap<String, u32>, fp: &str, spv: &str) -> Entry {
        Entry {
            kernel_id: kernel.into(),
            variant: "scalar".into(),
            dtype: dtype.into(),
            subgroup_size: None,
            shape,
            shape_bucket: shape.bucket(),
            tensor: String::new(),
            params,
            median_ns: 1.0,
            default_params: BTreeMap::new(),
            default_median_ns: 1.0,
            speedup_vs_default: 1.0,
            configs_tried: 1,
            configs_failed: 0,
            grid: "small".into(),
            warmup: 1,
            runs: 1,
            spv_hash: spv.into(),
            fingerprint: fp.into(),
            created_unix: 0,
        }
    }

    fn profiles() -> KernelProfiles {
        let gemv_a = GemvConfig { wg_size: 64, rows: 4 };
        let gemv_b = GemvConfig { wg_size: 256, rows: 1 };
        let gemm_a = GemmConfig { bm: 128, bn: 128, bk: 8, tm: 8, tn: 2 };
        let entries = vec![
            row("gemv", "f16w_f32acc", Shape { m: 1, n: 4096, k: 2048 }, gemv_params(&gemv_a), "dev", "h16"),
            row("gemv", "f16w_f32acc", Shape { m: 1, n: 128, k: 2048 }, gemv_params(&gemv_b), "dev", "h16"),
            row("gemm", "f16w_f32acc", Shape { m: 512, n: 4096, k: 2048 }, gemm_params(&gemm_a), "dev", "g16"),
            // Stale: other driver, and old SPIR-V.
            row("gemv", "f32w_f32acc", Shape { m: 1, n: 4096, k: 2048 }, gemv_params(&gemv_a), "old", "h32"),
            row("gemv", "f32w_f32acc", Shape { m: 1, n: 512, k: 2048 }, gemv_params(&gemv_a), "dev", "old"),
        ];
        KernelProfiles::from_entries(entries, "dev", |k, d| match (k, d) {
            ("gemv", "f16w_f32acc") => Some("h16"),
            ("gemv", "f32w_f32acc") => Some("h32"),
            ("gemm", "f16w_f32acc") => Some("g16"),
            _ => None,
        })
    }

    #[test]
    fn stale_rows_are_dropped() {
        let p = profiles();
        assert_eq!(p.len(), 3);
        assert_eq!(p.stale, 2);
        assert_eq!(p.gemv(WeightType::F32, 4096, 2048).source, Source::Default);
    }

    #[test]
    fn exact_then_nearest_then_default() {
        let p = profiles();
        let exact = p.gemv(WeightType::F16, 4096, 2048);
        assert_eq!(exact.source, Source::Exact);
        assert_eq!(exact.config, GemvConfig { wg_size: 64, rows: 4 });

        let near = p.gemv(WeightType::F16, 256, 2048); // closer to n=128 than 4096
        assert_eq!(near.source, Source::Nearest("m1_n128_k2048".into()));
        assert_eq!(near.config, GemvConfig { wg_size: 256, rows: 1 });

        let gemm = p.gemm(WeightType::F16, 300, 4096, 2048);
        assert!(matches!(gemm.source, Source::Nearest(_)));
        assert_eq!(p.gemm(WeightType::F32, 512, 4096, 2048).source, Source::Default);
        assert_eq!(p.gemm(WeightType::F32, 512, 4096, 2048).config, GemmConfig::default());
    }

    #[test]
    fn shader_names_follow_dtype() {
        assert_eq!(shader_name("gemv", "f16w_f32acc").as_deref(), Some("gemv_f16"));
        assert_eq!(shader_name("gemm", "bogus"), None);
    }
}
