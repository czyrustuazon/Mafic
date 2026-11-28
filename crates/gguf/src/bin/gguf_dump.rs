//! Print a GGUF file's metadata (long arrays summarized), tensor-type histogram, and the
//! tensors of block 0 plus all non-block tensors.
//!
//! Usage: `vulkan-llm-gguf-dump <model.gguf> [--all-tensors]`

use anyhow::{Context, Result};
use std::collections::BTreeMap;
use vulkan_llm_gguf::{GgufFile, Value};

fn show(v: &Value) -> String {
    match v {
        Value::Array(a) if a.len() > 8 => format!("[array of {}; first: {}]", a.len(), show(&a[0])),
        Value::Array(a) => format!("[{}]", a.iter().map(show).collect::<Vec<_>>().join(", ")),
        Value::String(s) if s.len() > 120 => format!("{:?}… ({} chars)", &s[..s.floor_boundary(120)], s.len()),
        Value::String(s) => format!("{s:?}"),
        other => format!("{other:?}"),
    }
}

trait Floor {
    fn floor_boundary(&self, i: usize) -> usize;
}
impl Floor for str {
    fn floor_boundary(&self, mut i: usize) -> usize {
        while !self.is_char_boundary(i) {
            i -= 1;
        }
        i
    }
}

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let path = args.next().context("usage: vulkan-llm-gguf-dump <model.gguf> [--all-tensors]")?;
    let all = args.any(|a| a == "--all-tensors");
    let f = GgufFile::open(&path)?;
    println!("{path}: GGUF v{}, {} tensors, data at {}", f.version, f.tensors.len(), f.data_offset);
    for (k, v) in &f.metadata {
        println!("  {k} = {}", show(v));
    }
    let mut hist: BTreeMap<String, (usize, u64)> = BTreeMap::new();
    for t in &f.tensors {
        let e = hist.entry(format!("{:?}", t.ggml_type)).or_default();
        e.0 += 1;
        e.1 += t.bytes().unwrap_or(0);
    }
    println!("tensor types:");
    for (ty, (n, bytes)) in hist {
        println!("  {ty:<8} {n:>5} tensors {:>9.1} MiB", bytes as f64 / (1 << 20) as f64);
    }
    println!("tensors{}:", if all { "" } else { " (blk.0 + non-block)" });
    for t in &f.tensors {
        if all || t.name.starts_with("blk.0.") || !t.name.starts_with("blk.") {
            println!("  {:<32} {:?} {:?}", t.name, t.ggml_type, t.dims);
        }
    }
    Ok(())
}
