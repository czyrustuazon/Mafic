//! M4 integration tests: GEMV/GEMM vs the CPU at Qwen3-30B-A3B shapes, for both weight
//! types and two tunable configs each (same SPIR-V, different specialization constants).
//! Skips (passes with a note) when no Vulkan 1.3 device is available.

use vulkan_llm_kernels::shapes::QWEN3_30B_A3B;
use vulkan_llm_kernels::{run_gemm, run_gemv, Check, GemmConfig, GemvConfig, WeightType};
use vulkan_llm_runtime::DeviceContext;

fn device() -> Option<DeviceContext> {
    match DeviceContext::bootstrap() {
        Ok(ctx) => Some(ctx),
        Err(e) => {
            eprintln!("skipping: no usable Vulkan device ({e:#})");
            None
        }
    }
}

const WTYPES: [WeightType; 2] = [WeightType::F16, WeightType::F32];

#[test]
fn gemv_matches_cpu_on_qwen3_shapes() {
    let Some(ctx) = device() else { return };
    let configs = [GemvConfig { wg_size: 128, rows: 1 }, GemvConfig { wg_size: 256, rows: 4 }];
    for shape in QWEN3_30B_A3B.iter().filter(|s| s.n < 100_000) {
        for wtype in WTYPES {
            for cfg in configs {
                let r = run_gemv(&ctx, shape.n, shape.k, wtype, cfg, 1).unwrap();
                assert!(
                    r.ok(),
                    "{} {:?} {cfg:?}: error ratio {}",
                    shape.name,
                    wtype,
                    r.error_ratio
                );
            }
        }
    }
}

#[test]
fn gemv_handles_ragged_rows() {
    let Some(ctx) = device() else { return };
    // N not a multiple of rows per workgroup; small K (one partial subgroup stride).
    for (n, k) in [(1001u32, 2048u32), (7, 12), (33, 4)] {
        let r = run_gemv(&ctx, n, k, WeightType::F16, GemvConfig { wg_size: 128, rows: 3 }, 1).unwrap();
        assert!(r.ok(), "n={n} k={k}: error ratio {}", r.error_ratio);
    }
}

#[test]
fn gemm_matches_cpu_on_qwen3_shapes() {
    let Some(ctx) = device() else { return };
    let configs = [
        GemmConfig::default(),
        GemmConfig { bm: 32, bn: 128, bk: 8, tm: 2, tn: 8 },
    ];
    for shape in QWEN3_30B_A3B.iter().filter(|s| s.n < 100_000) {
        for wtype in WTYPES {
            for cfg in configs {
                // M = 72: one full 64-row tile plus a ragged one.
                let r = run_gemm(&ctx, 72, shape.n, shape.k, wtype, cfg, 1, Check::All).unwrap();
                assert!(
                    r.ok(),
                    "{} {:?} {cfg:?}: error ratio {}",
                    shape.name,
                    wtype,
                    r.error_ratio
                );
            }
        }
    }
}

#[test]
fn gemm_handles_ragged_edges() {
    let Some(ctx) = device() else { return };
    // Nothing divides the tiles, odd K exercises the f16 half-word path.
    for (m, n, k) in [(37u32, 101u32, 99u32), (1, 1, 1), (65, 3, 17)] {
        for wtype in WTYPES {
            let r = run_gemm(&ctx, m, n, k, wtype, GemmConfig::default(), 1, Check::All).unwrap();
            assert!(r.ok(), "{m}x{n}x{k} {wtype:?}: error ratio {}", r.error_ratio);
        }
    }
}
