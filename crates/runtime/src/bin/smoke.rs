use anyhow::Result;
use vulkan_llm_runtime::{run_vector_add_smoke, validation_issue_count, DeviceContext};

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
    let validation = ctx.validation_enabled();

    // Tear down before counting so object-leak reports from vkDestroyDevice/Instance are included.
    drop(ctx);
    let issues = validation_issue_count();

    println!("vulkan-llm M1 smoke");
    println!("  device:          {}", result.device_name);
    println!("  subgroup_size:   {}", result.subgroup_size);
    println!("  samples_ok:      {}", result.samples_ok);
    println!("  first_values:    {:?}", result.first_values);
    println!("  dispatch_wall_ms: {:.3}", result.dispatch_wall_ms);
    if validation {
        println!("  validation:      on, {issues} issue(s)");
    } else {
        println!("  validation:      off (set VULKAN_LLM_VALIDATION=1)");
    }

    if !result.samples_ok {
        anyhow::bail!("vector add verification failed");
    }
    if issues > 0 {
        anyhow::bail!("{issues} validation warning(s)/error(s); see log above");
    }

    Ok(())
}
