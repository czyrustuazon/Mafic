//! M10: VRAM budget. Every device-local allocation the runtime makes is reserved against a
//! budget before `vkAllocateMemory`, by class (weights, KV cache, activations, staging,
//! other). Going over the budget is an error that says what is using the memory, so a
//! capped run (e.g. the M13 16 GB cap on a 24 GB card) can never fall back to the driver
//! silently paging VRAM to system memory (WDDM demotion).
//!
//! The budget comes from [`VRAM_BUDGET_ENV`] (`16G`, `15.5GiB`, `16000M`, bytes) or
//! [`MemoryTracker::set_budget`]; by default it is what `VK_EXT_memory_budget` reports as
//! available to this process at startup (or 90% of the device-local heap without the
//! extension). [`crate::DeviceContext::memory_check`] compares the driver's own heap usage
//! against its budget, which is how overcommit by *other* processes shows up.
//!
//! Allocator decision (PLAN M10, `gpu-allocator` vs custom): custom. Allocations are few
//! and large (one per tensor: ~580 for Qwen3-30B-A3B, well under maxMemoryAllocationCount),
//! and M11's streamed-expert slots want a fixed-size slab pool, not general sub-allocation.

use anyhow::{bail, Result};
use std::sync::atomic::{AtomicU64, Ordering};

/// Environment variable with the VRAM budget, e.g. `16G`.
pub const VRAM_BUDGET_ENV: &str = "VULKAN_LLM_VRAM_BUDGET";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MemClass {
    Weights,
    KvCache,
    Activations,
    /// Host-visible memory that lives in VRAM (ReBAR window), and staging rings.
    Staging,
    Other,
}

const CLASSES: [MemClass; 5] = [MemClass::Weights, MemClass::KvCache, MemClass::Activations, MemClass::Staging, MemClass::Other];

impl MemClass {
    fn index(self) -> usize {
        self as usize
    }
    pub fn label(self) -> &'static str {
        match self {
            MemClass::Weights => "weights",
            MemClass::KvCache => "kv",
            MemClass::Activations => "activations",
            MemClass::Staging => "staging",
            MemClass::Other => "other",
        }
    }
}

/// Device-local memory accounting (all methods take `&self`; the context is shared).
pub struct MemoryTracker {
    budget: AtomicU64,
    total: AtomicU64,
    peak: AtomicU64,
    allocations: AtomicU64,
    by_class: [AtomicU64; 5],
    /// Pinned system memory (streamed weights), reported but not budgeted.
    pinned: AtomicU64,
}

impl MemoryTracker {
    pub(crate) fn new(budget: u64) -> Self {
        Self {
            budget: AtomicU64::new(budget),
            total: AtomicU64::new(0),
            peak: AtomicU64::new(0),
            allocations: AtomicU64::new(0),
            by_class: Default::default(),
            pinned: AtomicU64::new(0),
        }
    }

    pub fn budget(&self) -> u64 {
        self.budget.load(Ordering::Relaxed)
    }

    /// Set the VRAM budget in bytes. Fails if current usage already exceeds it.
    pub fn set_budget(&self, bytes: u64) -> Result<()> {
        let used = self.used();
        if used > bytes {
            bail!("VRAM budget {} is below what is already allocated ({})", fmt_bytes(bytes), fmt_bytes(used));
        }
        self.budget.store(bytes, Ordering::Relaxed);
        Ok(())
    }

    pub fn used(&self) -> u64 {
        self.total.load(Ordering::Relaxed)
    }

    pub fn used_by(&self, class: MemClass) -> u64 {
        self.by_class[class.index()].load(Ordering::Relaxed)
    }

    pub fn peak(&self) -> u64 {
        self.peak.load(Ordering::Relaxed)
    }

    pub fn allocations(&self) -> u64 {
        self.allocations.load(Ordering::Relaxed)
    }

    /// Reserve `bytes` of device-local memory for `class`; call before allocating.
    pub fn reserve(&self, class: MemClass, bytes: u64, what: &str) -> Result<()> {
        let budget = self.budget();
        let prev = self.total.fetch_add(bytes, Ordering::Relaxed);
        if prev + bytes > budget {
            self.total.fetch_sub(bytes, Ordering::Relaxed);
            bail!(
                "VRAM budget exceeded: {what} needs {} ({}), {} of {} already in use ({}); \
                 raise {VRAM_BUDGET_ENV} / --vram-budget or reduce the context",
                fmt_bytes(bytes),
                class.label(),
                fmt_bytes(prev),
                fmt_bytes(budget),
                self.breakdown()
            );
        }
        self.by_class[class.index()].fetch_add(bytes, Ordering::Relaxed);
        self.allocations.fetch_add(1, Ordering::Relaxed);
        self.peak.fetch_max(prev + bytes, Ordering::Relaxed);
        Ok(())
    }

    pub fn pinned(&self) -> u64 {
        self.pinned.load(Ordering::Relaxed)
    }

    pub(crate) fn add_pinned(&self, bytes: u64) {
        self.pinned.fetch_add(bytes, Ordering::Relaxed);
    }

    pub(crate) fn sub_pinned(&self, bytes: u64) {
        self.pinned.fetch_sub(bytes, Ordering::Relaxed);
    }

    pub fn release(&self, class: MemClass, bytes: u64) {
        self.total.fetch_sub(bytes, Ordering::Relaxed);
        self.by_class[class.index()].fetch_sub(bytes, Ordering::Relaxed);
        self.allocations.fetch_sub(1, Ordering::Relaxed);
    }

    /// "weights 15.2 GiB, kv 768.0 MiB, ..." (non-zero classes only).
    pub fn breakdown(&self) -> String {
        let parts: Vec<String> = CLASSES
            .iter()
            .filter(|c| self.used_by(**c) > 0)
            .map(|c| format!("{} {}", c.label(), fmt_bytes(self.used_by(*c))))
            .collect();
        if parts.is_empty() {
            "nothing".to_owned()
        } else {
            parts.join(", ")
        }
    }
}

/// Parse `16G`, `15.5GiB`, `16000M`, `512MiB`, `1024K` or plain bytes (binary units).
pub fn parse_size(s: &str) -> Result<u64> {
    let t = s.trim();
    let split = t.find(|c: char| c.is_ascii_alphabetic()).unwrap_or(t.len());
    let (num, unit) = t.split_at(split);
    let v: f64 = num.trim().parse().map_err(|_| anyhow::anyhow!("bad size {s:?}"))?;
    let mul = match unit.trim().to_ascii_lowercase().as_str() {
        "" | "b" => 1u64,
        "k" | "kb" | "kib" => 1 << 10,
        "m" | "mb" | "mib" => 1 << 20,
        "g" | "gb" | "gib" => 1 << 30,
        "t" | "tb" | "tib" => 1 << 40,
        other => bail!("bad size unit {other:?} in {s:?}"),
    };
    if !(v >= 0.0) {
        bail!("bad size {s:?}");
    }
    Ok((v * mul as f64) as u64)
}

pub fn fmt_bytes(b: u64) -> String {
    const G: f64 = (1u64 << 30) as f64;
    const M: f64 = (1u64 << 20) as f64;
    if b as f64 >= G {
        format!("{:.2} GiB", b as f64 / G)
    } else {
        format!("{:.1} MiB", b as f64 / M)
    }
}

/// One memory heap as the driver reports it.
#[derive(Debug, Clone)]
pub struct HeapStatus {
    pub index: u32,
    pub size: u64,
    pub device_local: bool,
    /// `VK_EXT_memory_budget`: what this process may use / currently uses.
    pub budget: Option<u64>,
    pub usage: Option<u64>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sizes() {
        assert_eq!(parse_size("16G").unwrap(), 16 << 30);
        assert_eq!(parse_size("15.5GiB").unwrap(), (15.5 * (1u64 << 30) as f64) as u64);
        assert_eq!(parse_size("512 MiB").unwrap(), 512 << 20);
        assert_eq!(parse_size("1234").unwrap(), 1234);
        assert!(parse_size("12X").is_err());
        assert!(parse_size("G").is_err());
    }

    #[test]
    fn budget_enforced() {
        let t = MemoryTracker::new(100);
        t.reserve(MemClass::Weights, 60, "a").unwrap();
        let e = t.reserve(MemClass::KvCache, 50, "b").unwrap_err().to_string();
        assert!(e.contains("budget exceeded") && e.contains("weights"), "{e}");
        assert_eq!(t.used(), 60);
        t.reserve(MemClass::KvCache, 40, "c").unwrap();
        assert_eq!(t.peak(), 100);
        t.release(MemClass::Weights, 60);
        assert_eq!((t.used(), t.used_by(MemClass::KvCache), t.allocations()), (40, 40, 1));
        assert!(t.set_budget(30).is_err());
        t.set_budget(40).unwrap();
    }
}
