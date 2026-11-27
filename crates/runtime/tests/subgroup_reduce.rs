//! M3 integration test: needs a Vulkan 1.3 GPU. Skips (passes with a note) when no usable
//! device is found so `cargo test` still works on headless machines.

use vulkan_llm_runtime::{run_subgroup_reduce, DeviceContext};

#[test]
fn subgroup_reduce_matches_cpu_and_pins_32_lanes() {
    let ctx = match DeviceContext::bootstrap() {
        Ok(ctx) => ctx,
        Err(e) => {
            eprintln!("skipping: no usable Vulkan device ({e:#})");
            return;
        }
    };
    // Odd n exercises the tail; both workgroup sizes go through the same SPIR-V.
    for (n, wg) in [(1_000_003u32, 64u32), (1 << 20, 256), (4097, 1024)] {
        let r = run_subgroup_reduce(&ctx, n, wg, 2).expect("run reduction");
        assert!(r.sums_match, "n={n} wg={wg}: gpu {} != cpu {}", r.gpu_sum, r.cpu_sum);
        assert_eq!(r.observed_subgroup_size, 32, "n={n} wg={wg}");
        assert_eq!(r.observed_num_subgroups, wg / 32, "n={n} wg={wg}");
        assert!(r.median_ns > 0.0, "timestamps should be non-zero");
    }
}
