//! Search grids (docs/strategy/autotuning.md § Search space). Bounded on purpose: at most
//! [`MAX_CONFIGS`] per kernel, subsampled deterministically when a grid is bigger.

use vulkan_llm_kernels::{GemmConfig, GemvConfig};
use vulkan_llm_runtime::SUBGROUP_SIZE;

pub const MAX_CONFIGS: usize = 200;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Grid {
    Small,
    Full,
}

impl Grid {
    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "small" => Some(Grid::Small),
            "full" => Some(Grid::Full),
            _ => None,
        }
    }
    pub fn label(self) -> &'static str {
        match self {
            Grid::Small => "small",
            Grid::Full => "full",
        }
    }
}

/// Device limits the grids are filtered against.
#[derive(Debug, Clone, Copy)]
pub struct Limits {
    pub max_invocations: u32,
    pub max_shared_bytes: u32,
}

pub fn gemv_grid(grid: Grid, limits: Limits) -> Vec<GemvConfig> {
    let (wgs, rows): (&[u32], &[u32]) = match grid {
        Grid::Small => (&[32, 64, 128, 256, 512], &[1, 2, 4, 8]),
        Grid::Full => (&[32, 64, 128, 256, 512, 1024], &[1, 2, 3, 4, 6, 8, 16]),
    };
    let configs = wgs
        .iter()
        .flat_map(|&wg_size| rows.iter().map(move |&rows| GemvConfig { wg_size, rows }))
        .filter(|c| c.wg_size % SUBGROUP_SIZE == 0 && c.wg_size <= limits.max_invocations)
        .collect();
    cap(configs, GemvConfig::default())
}

pub fn gemm_grid(grid: Grid, limits: Limits) -> Vec<GemmConfig> {
    let (bms, bks, ts): (&[u32], &[u32], &[u32]) = match grid {
        Grid::Small => (&[32, 64, 128], &[8, 16], &[2, 4, 8]),
        Grid::Full => (&[16, 32, 64, 128, 256], &[4, 8, 16, 32], &[1, 2, 4, 8]),
    };
    let mut configs = Vec::new();
    for &bm in bms {
        for &bn in bms {
            for &bk in bks {
                for &tm in ts {
                    for &tn in ts {
                        let c = GemmConfig { bm, bn, bk, tm, tn };
                        if gemm_plausible(&c, limits) {
                            configs.push(c);
                        }
                    }
                }
            }
        }
    }
    cap(configs, GemmConfig::default())
}

/// Structurally valid and not obviously wasteful: ≥ 64 threads (two subgroups), within
/// the device's invocation and shared-memory limits, micro-tile ≤ 64 accumulators.
fn gemm_plausible(c: &GemmConfig, limits: Limits) -> bool {
    c.bm % c.tm == 0
        && c.bn % c.tn == 0
        && (64..=limits.max_invocations.min(1024)).contains(&c.wg_size())
        && c.shared_bytes() <= limits.max_shared_bytes
        && c.tm * c.tn <= 64
}

/// Keep at most [`MAX_CONFIGS`]: evenly strided subsample, always including `default`
/// (the YAML seed / M4 default, so every DB row has a baseline from the same sweep).
fn cap<T: PartialEq + Copy>(mut configs: Vec<T>, default: T) -> Vec<T> {
    if configs.len() > MAX_CONFIGS {
        let n = configs.len();
        configs = (0..MAX_CONFIGS).map(|i| configs[i * n / MAX_CONFIGS]).collect();
    }
    if let Some(pos) = configs.iter().position(|c| *c == default) {
        configs.remove(pos);
    } else if configs.len() == MAX_CONFIGS {
        configs.pop();
    }
    configs.insert(0, default);
    configs
}

#[cfg(test)]
mod tests {
    use super::*;

    const LIMITS: Limits = Limits { max_invocations: 1024, max_shared_bytes: 32 * 1024 };

    #[test]
    fn grids_are_capped_and_start_with_the_default() {
        for grid in [Grid::Small, Grid::Full] {
            let gemv = gemv_grid(grid, LIMITS);
            let gemm = gemm_grid(grid, LIMITS);
            assert!(gemv.len() <= MAX_CONFIGS && gemm.len() <= MAX_CONFIGS);
            assert_eq!(gemv[0], GemvConfig::default());
            assert_eq!(gemm[0], GemmConfig::default());
            assert!(gemm.iter().all(|c| gemm_plausible(c, LIMITS)));
        }
    }

    #[test]
    fn small_grids_have_no_duplicates() {
        let gemm = gemm_grid(Grid::Small, LIMITS);
        for (i, a) in gemm.iter().enumerate() {
            assert!(!gemm[i + 1..].contains(a), "duplicate {a:?}");
        }
    }
}
