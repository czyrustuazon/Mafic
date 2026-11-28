//! Profile DB v1: one JSON file per device, `profiles/autotune/<slug>.json`
//! (docs/strategy/autotuning.md § Profile DB).
//!
//! Rows are keyed by (kernel, variant, dtype, shape). A row is only valid for the
//! `fingerprint` (vendor:device:driver) and `spv_hash` it was measured with; the M4b loader
//! treats mismatches as stale. Re-tuning a key replaces its row; other rows are kept.

use anyhow::{ensure, Context, Result};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::Path;

pub const SCHEMA_VERSION: u32 = 1;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProfileDb {
    pub schema_version: u32,
    pub device: DeviceInfo,
    pub entries: Vec<Entry>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct DeviceInfo {
    pub name: String,
    pub slug: String,
    /// `vendor:device:driver_version` (hex).
    pub fingerprint: String,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, PartialOrd, Ord)]
pub struct Shape {
    pub m: u32,
    pub n: u32,
    pub k: u32,
}

impl Shape {
    /// v1 buckets are exact shapes; the loader (M4b) falls back to the nearest bucket.
    pub fn bucket(&self) -> String {
        format!("m{}_n{}_k{}", self.m, self.n, self.k)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Entry {
    /// `gemv` | `gemm`.
    pub kernel_id: String,
    /// SPIR-V variant family: `scalar` for now (later `coopmat`, `intdot`).
    pub variant: String,
    /// Weight storage + accumulation, e.g. `f16w_f32acc`.
    pub dtype: String,
    /// Required subgroup size the pipeline pins, if any.
    pub subgroup_size: Option<u32>,
    pub shape: Shape,
    pub shape_bucket: String,
    /// Model tensor this shape came from (informational).
    pub tensor: String,
    /// Winning specialization constants, by name.
    pub params: BTreeMap<String, u32>,
    pub median_ns: f64,
    /// The untuned default (YAML seed / M4 default) measured in the same sweep.
    pub default_params: BTreeMap<String, u32>,
    pub default_median_ns: f64,
    pub speedup_vs_default: f64,
    pub configs_tried: usize,
    /// Configs rejected (pipeline/validation error) or outside tolerance.
    pub configs_failed: usize,
    pub grid: String,
    pub warmup: usize,
    pub runs: usize,
    pub spv_hash: String,
    pub fingerprint: String,
    /// Seconds since the Unix epoch.
    pub created_unix: u64,
}

impl Entry {
    fn key(&self) -> (&str, &str, &str, Shape) {
        (&self.kernel_id, &self.variant, &self.dtype, self.shape)
    }
}

impl ProfileDb {
    pub fn new(device: DeviceInfo) -> Self {
        Self { schema_version: SCHEMA_VERSION, device, entries: Vec::new() }
    }

    /// Load `path` if it exists, else start empty. Refuses a file written for another
    /// device (different slug) or schema; a new driver (fingerprint change) is fine and
    /// is recorded, since rows carry their own fingerprint.
    pub fn load_or_new(path: &Path, device: DeviceInfo) -> Result<Self> {
        if !path.exists() {
            return Ok(Self::new(device));
        }
        let text = std::fs::read_to_string(path).with_context(|| format!("read {}", path.display()))?;
        let mut db: ProfileDb =
            serde_json::from_str(&text).with_context(|| format!("parse {}", path.display()))?;
        ensure!(
            db.schema_version == SCHEMA_VERSION,
            "{}: schema {} (expected {SCHEMA_VERSION})",
            path.display(),
            db.schema_version
        );
        ensure!(
            db.device.slug == device.slug,
            "{} belongs to {}, not {}",
            path.display(),
            db.device.slug,
            device.slug
        );
        db.device = device;
        Ok(db)
    }

    /// Insert or replace the row with the same (kernel, variant, dtype, shape).
    pub fn upsert(&mut self, entry: Entry) {
        match self.entries.iter_mut().find(|e| e.key() == entry.key()) {
            Some(slot) => *slot = entry,
            None => self.entries.push(entry),
        }
    }

    pub fn save(&mut self, path: &Path) -> Result<()> {
        self.entries.sort_by(|a, b| {
            (&a.kernel_id, &a.dtype, &a.variant, a.shape).cmp(&(&b.kernel_id, &b.dtype, &b.variant, b.shape))
        });
        if let Some(dir) = path.parent() {
            std::fs::create_dir_all(dir)?;
        }
        let mut json = serde_json::to_string_pretty(self)?;
        json.push('\n');
        std::fs::write(path, json).with_context(|| format!("write {}", path.display()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn entry(kernel: &str, n: u32, median_ns: f64) -> Entry {
        Entry {
            kernel_id: kernel.into(),
            variant: "scalar".into(),
            dtype: "f16w_f32acc".into(),
            subgroup_size: Some(32),
            shape: Shape { m: 1, n, k: 2048 },
            shape_bucket: Shape { m: 1, n, k: 2048 }.bucket(),
            tensor: "t".into(),
            params: BTreeMap::from([("rows".into(), 2)]),
            median_ns,
            default_params: BTreeMap::new(),
            default_median_ns: median_ns,
            speedup_vs_default: 1.0,
            configs_tried: 1,
            configs_failed: 0,
            grid: "small".into(),
            warmup: 1,
            runs: 1,
            spv_hash: "x".into(),
            fingerprint: "f".into(),
            created_unix: 0,
        }
    }

    #[test]
    fn upsert_replaces_same_key_and_keeps_others() {
        let dev = DeviceInfo { name: "d".into(), slug: "d-0001".into(), fingerprint: "f".into() };
        let mut db = ProfileDb::new(dev);
        db.upsert(entry("gemv", 4096, 10.0));
        db.upsert(entry("gemv", 512, 5.0));
        db.upsert(entry("gemv", 4096, 8.0));
        assert_eq!(db.entries.len(), 2);
        assert_eq!(db.entries.iter().find(|e| e.shape.n == 4096).unwrap().median_ns, 8.0);
    }

    #[test]
    fn round_trips_through_json() {
        let dev = DeviceInfo { name: "d".into(), slug: "d-0001".into(), fingerprint: "f".into() };
        let mut db = ProfileDb::new(dev);
        db.upsert(entry("gemm", 768, 3.0));
        let back: ProfileDb = serde_json::from_str(&serde_json::to_string(&db).unwrap()).unwrap();
        assert_eq!(back.entries[0].params["rows"], 2);
        assert_eq!(back.entries[0].shape_bucket, "m1_n768_k2048");
    }
}
