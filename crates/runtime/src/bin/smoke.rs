use anyhow::Result;
use vulkan_llm_runtime::{run_vector_add_smoke, DeviceContext};

fn main() -> Result<()> {
    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("info")).init();

    let ctx = DeviceContext::bootstrap()?;
    log::info!("device: {}", ctx.device_name().to_string_lossy());
    log::info!(
        "subgroup_size={} max_compute_shared_memory={} KiB",
        ctx.summary.subgroup_size,
        ctx.summary.max_compute_shared_memory_size / 1024
    );

    let result = run_vector_add_smoke(&ctx)?;

    println!("vulkan-llm M1 smoke");
    println!("  device:          {}", result.device_name);
    println!("  subgroup_size:   {}", result.subgroup_size);
    println!("  samples_ok:      {}", result.samples_ok);
    println!("  first_values:    {:?}", result.first_values);
    println!("  dispatch_wall_ms: {:.3}", result.dispatch_wall_ms);

    if !result.samples_ok {
        anyhow::bail!("vector add verification failed");
    }

    Ok(())
}