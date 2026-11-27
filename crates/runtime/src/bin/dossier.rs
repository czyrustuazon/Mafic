//! M2: dump a device dossier to `profiles/device/<slug>.json`.
//!
//! Device selection follows the smoke binary (`VULKAN_LLM_DEVICE_INDEX`,
//! `VULKAN_LLM_PREFER_VENDOR`).
//!
//! Usage: `vulkan-llm-dossier [--out <path>] [--stdout]`

use anyhow::{bail, Context, Result};
use std::path::PathBuf;
use vulkan_llm_runtime::{DeviceContext, DeviceDossier};

fn main() -> Result<()> {
    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("info")).init();

    let mut out: Option<PathBuf> = None;
    let mut stdout_only = false;
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--out" => out = Some(args.next().context("--out needs a path")?.into()),
            "--stdout" => stdout_only = true,
            "-h" | "--help" => {
                println!("usage: vulkan-llm-dossier [--out <path>] [--stdout]");
                return Ok(());
            }
            other => bail!("unknown argument {other:?}"),
        }
    }

    let ctx = DeviceContext::bootstrap()?;
    let dossier = DeviceDossier::collect(&ctx.entry, &ctx.instance, ctx.physical_device)?;
    drop(ctx);

    let json = serde_json::to_string_pretty(&dossier)? + "\n";
    if stdout_only {
        print!("{json}");
        return Ok(());
    }

    let path = out.unwrap_or_else(|| {
        // crates/runtime -> workspace root
        let manifest = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let root = manifest.parent().and_then(|p| p.parent()).unwrap_or(&manifest).to_path_buf();
        root.join("profiles/device")
            .join(format!("{}.json", dossier.device.slug))
    });
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir)?;
    }
    std::fs::write(&path, &json).with_context(|| format!("write {}", path.display()))?;

    let d = &dossier.device;
    let s = &dossier.subgroup;
    println!("vulkan-llm M2 dossier");
    println!("  device:       {} ({})", d.name, d.device_type);
    println!("  fingerprint:  {}", d.fingerprint);
    println!(
        "  driver:       {} {} ({})",
        d.driver_name.as_deref().unwrap_or("?"),
        d.driver_version,
        d.driver_info.as_deref().unwrap_or("")
    );
    println!("  api:          {}", d.api_version);
    println!(
        "  subgroup:     default={} range={:?}..={:?} required_stages={:?}",
        s.default_size, s.min_size, s.max_size, s.required_size_stages
    );
    println!("  coopmat:      {} shape(s)", dossier.cooperative_matrix.len());
    println!("  checks:");
    for c in &dossier.checks {
        println!(
            "    [{}] {:<32} {}",
            if c.ok { "ok" } else { "--" },
            c.name,
            c.detail
        );
    }
    println!("  wrote:        {}", path.display());
    Ok(())
}
