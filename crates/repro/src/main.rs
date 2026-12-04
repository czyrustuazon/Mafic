//! M15 repro bundle: reproduce the published numbers on your own machine.
//!
//! Reads `repro/manifest.json`: the models (file name, size, SHA-256, pinned download URL),
//! the suites (`vulkan-llm-batched` arguments for a correctness check and a throughput
//! run), and the expected tokens/s per device (bands, keyed by the device slug that also
//! names the autotune profile DB). For each selected suite it
//!
//! 1. finds the model under `--models` and checks its size and SHA-256 (hashes are cached
//!    in `target/repro-hash-cache.json` by path, size and mtime),
//! 2. runs `vulkan-llm-batched --verify` (batched greedy tokens must match running each
//!    sequence alone),
//! 3. runs the throughput bench `--runs` times (each a fresh process, so model load and
//!    pool warm-up are included the same way every time) and takes the median per row,
//! 4. compares each row with the band for this device: a row passes at ≥ (1 − tolerance)
//!    × expected; rows above (1 + tolerance) are flagged but pass.
//!
//! It prints a table per suite, writes a JSON report, and exits non-zero if a model is
//! missing or wrong, a verify fails, or a row is below its band. `--record` writes the
//! measured medians into the manifest as this device's band instead of judging them.
//!
//! Usage: vulkan-llm-repro --models DIR [--models DIR2] [--model KEY=PATH] [--suite NAME]
//!        [--runs 3] [--skip-hash] [--skip-verify] [--manifest PATH] [--report PATH]
//!        [--record [--host TEXT]] [--list]

use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::io::{BufRead, BufReader, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

#[derive(Serialize, Deserialize)]
struct Manifest {
    schema: u32,
    about: String,
    models: BTreeMap<String, ModelSpec>,
    suites: Vec<Suite>,
    /// `--bringup` parity checks against the committed llama.cpp outputs.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    parity: Option<Parity>,
    /// Device slug → expected numbers measured on that device.
    bands: BTreeMap<String, DeviceBand>,
}

#[derive(Serialize, Deserialize, Clone)]
struct ModelSpec {
    file: String,
    bytes: u64,
    sha256: String,
    url: String,
    /// VRAM the model needs fully resident (parity runs uncapped); smaller devices skip it.
    #[serde(default)]
    min_vram_gib: f64,
}

#[derive(Serialize, Deserialize)]
struct Parity {
    /// `vulkan-llm-parity` prompt arguments, one entry per `parity/out/<model>/p<i>.*.json`
    /// (paths relative to the workspace root).
    prompts: Vec<Vec<String>>,
    /// Extra arguments per mode: tensor-core path, exact path.
    modes: Vec<Vec<String>>,
}

#[derive(Serialize, Deserialize)]
struct Suite {
    name: String,
    model: String,
    about: String,
    /// `vulkan-llm-batched` arguments (besides `--model` and `--json`) for the
    /// correctness check; empty skips it.
    verify: Vec<String>,
    /// `vulkan-llm-batched` arguments for the throughput run.
    bench: Vec<String>,
    /// Available VRAM the suite needs; smaller devices skip it.
    #[serde(default)]
    min_vram_gib: f64,
}

#[derive(Serialize, Deserialize)]
struct DeviceBand {
    device: String,
    /// vendor:device:driver the band was measured with.
    fingerprint: String,
    measured: String,
    host: String,
    /// Allowed shortfall (and the "above band" flag) as a fraction of expected.
    tolerance: f64,
    runs: usize,
    suites: BTreeMap<String, Vec<BandRow>>,
}

#[derive(Serialize, Deserialize, Clone, Copy)]
struct BandRow {
    b: usize,
    pp: f64,
    tg: f64,
}

struct Args {
    manifest: PathBuf,
    models: Vec<PathBuf>,
    overrides: BTreeMap<String, PathBuf>,
    suites: Vec<String>,
    runs: usize,
    skip_hash: bool,
    skip_verify: bool,
    report: Option<PathBuf>,
    record: bool,
    host: String,
    list: bool,
    bringup: bool,
    skip_tune: bool,
}

const DEFAULT_TOLERANCE: f64 = 0.10;

fn workspace_root() -> PathBuf {
    let manifest = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    manifest.parent().and_then(|p| p.parent()).unwrap_or(&manifest).to_path_buf()
}

fn parse_args() -> Result<Args> {
    let mut a = Args {
        manifest: workspace_root().join("repro/manifest.json"),
        models: Vec::new(),
        overrides: BTreeMap::new(),
        suites: Vec::new(),
        runs: 3,
        skip_hash: false,
        skip_verify: false,
        report: None,
        record: false,
        host: String::new(),
        list: false,
        bringup: false,
        skip_tune: false,
    };
    let mut it = std::env::args().skip(1);
    while let Some(arg) = it.next() {
        let mut val = || it.next().with_context(|| format!("{arg} needs a value"));
        match arg.as_str() {
            "--manifest" => a.manifest = val()?.into(),
            "--models" => a.models.push(val()?.into()),
            "--model" => {
                let v = val()?;
                let (k, p) = v.split_once('=').context("--model wants KEY=PATH")?;
                a.overrides.insert(k.to_string(), p.into());
            }
            "--suite" => a.suites.extend(val()?.split(',').map(str::to_string)),
            "--runs" => a.runs = val()?.parse()?,
            "--skip-hash" => a.skip_hash = true,
            "--skip-verify" => a.skip_verify = true,
            "--report" => a.report = Some(val()?.into()),
            "--record" => a.record = true,
            "--host" => a.host = val()?,
            "--list" => a.list = true,
            "--bringup" => a.bringup = true,
            "--skip-tune" => a.skip_tune = true,
            "-h" | "--help" => {
                println!(
                    "usage: vulkan-llm-repro --models DIR [--models DIR2] [--model KEY=PATH] [--suite NAME[,NAME]] \
                     [--runs N] [--skip-hash] [--skip-verify] [--manifest PATH] [--report PATH] \
                     [--record [--host TEXT]] [--list] [--bringup [--skip-tune]]"
                );
                std::process::exit(0);
            }
            other => bail!("unknown argument {other:?} (try --help)"),
        }
    }
    if a.runs == 0 {
        bail!("--runs must be at least 1");
    }
    Ok(a)
}

fn main() {
    if let Err(e) = run() {
        eprintln!("error: {e:#}");
        std::process::exit(2);
    }
}

fn run() -> Result<()> {
    let args = parse_args()?;
    let text = std::fs::read_to_string(&args.manifest).with_context(|| format!("read {}", args.manifest.display()))?;
    let mut manifest: Manifest = serde_json::from_str(&text).with_context(|| format!("parse {}", args.manifest.display()))?;
    if manifest.schema != 1 {
        bail!("unsupported manifest schema {}", manifest.schema);
    }
    if args.list {
        list(&manifest);
        return Ok(());
    }
    let selected: Vec<&Suite> = if args.suites.is_empty() {
        manifest.suites.iter().collect()
    } else {
        args.suites
            .iter()
            .map(|n| manifest.suites.iter().find(|s| &s.name == n).with_context(|| format!("no suite {n:?} (see --list)")))
            .collect::<Result<_>>()?
    };
    let batched = sibling_exe("vulkan-llm-batched")?;
    let dev = device_info()?;
    println!(
        "device: {} ({}, driver {}), {:.1} GiB VRAM available",
        dev.name,
        dev.slug,
        dev.fingerprint,
        dev.vram as f64 / GIB
    );
    // A bring-up on a device without a band records one.
    let record = args.record || (args.bringup && !manifest.bands.contains_key(&dev.slug));

    let mut failed = false;
    let mut bringup_report = Value::Null;
    if args.bringup {
        let (rep, ok) = bringup(&args, &manifest, &dev)?;
        failed |= !ok;
        bringup_report = rep;
    }

    let mut suite_reports = Vec::new();
    let mut recorded: BTreeMap<String, Vec<BandRow>> = BTreeMap::new();
    let mut device: Option<Value> = None;
    for suite in selected {
        println!("\n=== suite {}: {}", suite.name, suite.about);
        if suite.min_vram_gib * GIB > dev.vram as f64 {
            println!("skipped: needs {:.1} GiB of VRAM, this device has {:.1} GiB available", suite.min_vram_gib, dev.vram as f64 / GIB);
            suite_reports.push(json!({"suite": suite.name, "status": "skipped", "reason": "vram"}));
            continue;
        }
        let spec = manifest.models.get(&suite.model).with_context(|| format!("suite {} names unknown model {}", suite.name, suite.model))?;
        let model = match locate_and_check(&suite.model, spec, &args) {
            Ok(p) => p,
            Err(e) => {
                println!("FAIL model {}: {e:#}", suite.model);
                failed = true;
                suite_reports.push(json!({"suite": suite.name, "status": "model", "error": format!("{e:#}")}));
                continue;
            }
        };

        // Correctness first: a fast wrong runtime is not a reproduction.
        let mut verify_report = Vec::new();
        let mut verify_ok = true;
        if !args.skip_verify && !suite.verify.is_empty() {
            let (recs, ok) = run_batched(&batched, &model, &suite.verify)?;
            for r in recs.iter().filter(|r| r["kind"] == "verify") {
                let exact = r["exact_expected"].as_bool().unwrap_or(true);
                println!(
                    "verify B={}: {}/{} sequences identical to running alone{}",
                    r["b"],
                    r["matched"],
                    r["b"],
                    if exact { "" } else { " (tensor-core path, near-tie flips allowed)" }
                );
                verify_report.push(r.clone());
            }
            if !ok || verify_report.is_empty() {
                println!("FAIL verify");
                verify_ok = false;
                failed = true;
            }
        }

        // Throughput: `runs` fresh processes, median per row.
        let mut per_b: BTreeMap<usize, (Vec<f64>, Vec<f64>)> = BTreeMap::new();
        let mut setup = Value::Null;
        let mut peak = 0u64;
        let mut bench_ok = true;
        for i in 0..args.runs {
            println!("bench run {}/{} ...", i + 1, args.runs);
            let t = Instant::now();
            let (recs, ok) = run_batched(&batched, &model, &suite.bench)?;
            if !ok {
                println!("FAIL bench run {} (see the log above)", i + 1);
                bench_ok = false;
                break;
            }
            for r in &recs {
                match r["kind"].as_str() {
                    Some("setup") if setup.is_null() => setup = r.clone(),
                    Some("row") => {
                        let b = r["b"].as_u64().context("row without b")? as usize;
                        let e = per_b.entry(b).or_default();
                        e.0.push(r["pp_tok_s"].as_f64().context("pp_tok_s")?);
                        e.1.push(r["tg_tok_s"].as_f64().context("tg_tok_s")?);
                        peak = peak.max(r["peak_vram_bytes"].as_u64().unwrap_or(0));
                    }
                    _ => {}
                }
            }
            println!("  done in {:.0} s", t.elapsed().as_secs_f64());
        }
        if !bench_ok || per_b.is_empty() {
            failed = true;
            suite_reports.push(json!({"suite": suite.name, "status": "bench", "verify": verify_report}));
            continue;
        }
        let measured: Vec<BandRow> = per_b
            .iter()
            .map(|(&b, (pp, tg))| BandRow { b, pp: round1(median(pp)), tg: round1(median(tg)) })
            .collect();
        let slug = setup["slug"].as_str().unwrap_or("unknown").to_string();
        let fingerprint = setup["fingerprint"].as_str().unwrap_or("").to_string();
        if device.is_none() {
            device = Some(json!({"name": setup["device"], "slug": slug, "fingerprint": fingerprint}));
        }
        let n_expert = setup["n_expert"].as_u64().unwrap_or(0);
        println!(
            "device {} ({slug}, {fingerprint}); peak VRAM {:.2} GiB of budget {:.2} GiB{}",
            setup["device"].as_str().unwrap_or("?"),
            peak as f64 / GIB,
            setup["budget_bytes"].as_f64().unwrap_or(0.0) / GIB,
            if n_expert > 0 {
                format!("; {} of {n_expert} experts per layer cold", setup["cold_experts"])
            } else {
                String::new()
            }
        );
        let profile_rows = setup["profile_rows"].as_u64().unwrap_or(0);
        if profile_rows == 0 {
            println!(
                "WARNING: no usable autotune rows for this device and driver ({} stale). Kernels run with default \
                 configs; tune first: vulkan-llm-tune --kernel all --grid small, then vulkan-llm-tune --kernel gemv_q --grid full",
                setup["profile_stale"]
            );
        }

        let band = manifest.bands.get(&slug);
        let expected = band.and_then(|d| d.suites.get(&suite.name));
        let tol = band.map_or(DEFAULT_TOLERANCE, |d| d.tolerance);
        if let Some(d) = band {
            if d.fingerprint != fingerprint {
                println!("note: driver differs from the reference ({fingerprint} here, {} there)", d.fingerprint);
            }
        }
        let (mut rows, ok) = judge(&measured, expected, tol, record);
        for r in &mut rows {
            let b = r["b"].as_u64().unwrap_or(0) as usize;
            if let Some((pp, tg)) = per_b.get(&b) {
                r["runs_pp"] = json!(pp.iter().copied().map(round1).collect::<Vec<_>>());
                r["runs_tg"] = json!(tg.iter().copied().map(round1).collect::<Vec<_>>());
            }
        }
        let status = if record {
            "recorded"
        } else if expected.is_none() {
            println!("no reference band for {slug} / {}: numbers reported, not judged", suite.name);
            "unrated"
        } else if ok && verify_ok {
            "pass"
        } else {
            "fail"
        };
        if !ok && !record {
            failed = true;
        }
        println!("suite {}: {}", suite.name, status.to_uppercase());
        if record {
            recorded.insert(suite.name.clone(), measured.clone());
        }
        suite_reports.push(json!({
            "suite": suite.name,
            "model": {"key": suite.model, "path": model, "sha256": spec.sha256},
            "status": status,
            "tolerance": tol,
            "verify": verify_report,
            "setup": setup,
            "peak_vram_bytes": peak,
            "rows": rows,
        }));
    }

    let date = today();
    let report = json!({
        "tool": "vulkan-llm-repro",
        "version": env!("CARGO_PKG_VERSION"),
        "date": date,
        "os": std::env::consts::OS,
        "runs": args.runs,
        "device": device,
        "suites": suite_reports,
        "bringup": bringup_report,
        "result": if failed { "fail" } else { "pass" },
    });
    let slug = device.as_ref().and_then(|d| d["slug"].as_str()).unwrap_or("unknown").to_string();
    let report_path = args.report.clone().unwrap_or_else(|| {
        let secs = SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs());
        workspace_root().join("repro/out").join(format!("{slug}-{date}-{secs}.json"))
    });
    if let Some(dir) = report_path.parent() {
        std::fs::create_dir_all(dir)?;
    }
    std::fs::write(&report_path, serde_json::to_string_pretty(&report)? + "\n")?;
    println!("\nreport: {}", report_path.display());

    if record && !recorded.is_empty() {
        let d = device.as_ref().context("no device recorded")?;
        let entry = manifest.bands.entry(slug.clone()).or_insert_with(|| DeviceBand {
            device: String::new(),
            fingerprint: String::new(),
            measured: String::new(),
            host: String::new(),
            tolerance: DEFAULT_TOLERANCE,
            runs: 0,
            suites: BTreeMap::new(),
        });
        entry.device = d["name"].as_str().unwrap_or("").to_string();
        entry.fingerprint = d["fingerprint"].as_str().unwrap_or("").to_string();
        entry.measured = date;
        if !args.host.is_empty() {
            entry.host = args.host.clone();
        }
        entry.runs = args.runs;
        entry.suites.extend(recorded);
        std::fs::write(&args.manifest, serde_json::to_string_pretty(&manifest)? + "\n")?;
        println!("recorded the band for {slug} in {}", args.manifest.display());
    }
    println!("result: {}", if failed { "FAIL" } else { "PASS" });
    if failed {
        std::process::exit(1);
    }
    Ok(())
}

const GIB: f64 = (1u64 << 30) as f64;

/// Print the measured rows against the band; returns the report rows and whether every
/// row is at or above (1 − tol) × expected.
fn judge(measured: &[BandRow], expected: Option<&Vec<BandRow>>, tol: f64, record: bool) -> (Vec<Value>, bool) {
    let mut all_ok = true;
    let mut out = Vec::new();
    println!("|    B |  PP tok/s | expected |  ratio |  TG tok/s | expected |  ratio | status |");
    println!("|------|-----------|----------|--------|-----------|----------|--------|--------|");
    for m in measured {
        let e = expected.and_then(|rows| rows.iter().find(|r| r.b == m.b));
        let (status, rpp, rtg) = match e {
            Some(e) => {
                let (rpp, rtg) = (m.pp / e.pp, m.tg / e.tg);
                let low = rpp < 1.0 - tol || rtg < 1.0 - tol;
                let high = rpp > 1.0 + tol || rtg > 1.0 + tol;
                if low && !record {
                    all_ok = false;
                }
                (if low { "LOW" } else if high { "high" } else { "ok" }, Some(rpp), Some(rtg))
            }
            None => ("-", None, None),
        };
        let fmt_e = |v: Option<f64>| v.map_or("-".to_string(), |v| format!("{v:.0}"));
        let fmt_r = |v: Option<f64>| v.map_or("-".to_string(), |v| format!("{v:.2}×"));
        println!(
            "| {:>4} | {:>9.1} | {:>8} | {:>6} | {:>9.1} | {:>8} | {:>6} | {:>6} |",
            m.b,
            m.pp,
            fmt_e(e.map(|e| e.pp)),
            fmt_r(rpp),
            m.tg,
            fmt_e(e.map(|e| e.tg)),
            fmt_r(rtg),
            status
        );
        out.push(json!({
            "b": m.b, "pp_tok_s": m.pp, "tg_tok_s": m.tg,
            "expected_pp": e.map(|e| e.pp), "expected_tg": e.map(|e| e.tg),
            "status": status,
        }));
    }
    (out, all_ok)
}

/// Run `vulkan-llm-batched --model M --json ARGS`; stderr goes to the terminal, stdout's
/// JSON lines are returned with whether the process succeeded.
fn run_batched(bin: &Path, model: &Path, args: &[String]) -> Result<(Vec<Value>, bool)> {
    println!("$ {} --model {} {} --json", bin.display(), model.display(), args.join(" "));
    let mut child = Command::new(bin)
        .arg("--model")
        .arg(model)
        .args(args)
        .arg("--json")
        .stdout(Stdio::piped())
        .stderr(Stdio::inherit())
        .spawn()
        .with_context(|| format!("start {}", bin.display()))?;
    let mut recs = Vec::new();
    for line in BufReader::new(child.stdout.take().context("stdout")?).lines() {
        let line = line?;
        match serde_json::from_str::<Value>(&line) {
            Ok(v) => recs.push(v),
            Err(_) => println!("{line}"),
        }
    }
    let status = child.wait()?;
    Ok((recs, status.success()))
}

/// The device the runtime will pick (same selection rules and env vars as every tool).
struct DeviceInfo {
    name: String,
    slug: String,
    fingerprint: String,
    /// VRAM available to us: the VK_EXT_memory_budget figure, or `VULKAN_LLM_VRAM_BUDGET`.
    vram: u64,
}

fn device_info() -> Result<DeviceInfo> {
    let ctx = vulkan_llm_runtime::DeviceContext::bootstrap().context("create the Vulkan device")?;
    Ok(DeviceInfo {
        name: ctx.device_name().to_string_lossy().into_owned(),
        slug: ctx.slug(),
        fingerprint: ctx.fingerprint(),
        vram: ctx.memory.budget(),
    })
}

/// One bring-up step: a sibling binary with arguments and extra environment.
struct Step {
    name: String,
    bin: &'static str,
    args: Vec<String>,
    env: Vec<(&'static str, &'static str)>,
}

impl Step {
    fn new(name: impl Into<String>, bin: &'static str, args: &[&str]) -> Self {
        Self { name: name.into(), bin, args: args.iter().map(|s| s.to_string()).collect(), env: Vec::new() }
    }
}

/// M16 bring-up of a new device: the checklist from docs/testing-amd.md as one command.
/// Steps run in order and the rest continue after a failure; each logs to
/// `repro/out/bringup-<slug>-<date>/NN-<step>.log`. Writes the device dossier and the
/// autotune profile into `profiles/` (the files to commit).
fn bringup(args: &Args, manifest: &Manifest, dev: &DeviceInfo) -> Result<(Value, bool)> {
    let root = workspace_root();
    let dir = root.join("repro/out").join(format!("bringup-{}-{}", dev.slug, today()));
    std::fs::create_dir_all(&dir)?;
    println!("\n=== bring-up of {} (logs in {})", dev.name, dir.display());

    // Models present and fitting, smallest first (the smallest also runs under validation).
    let mut models: Vec<(&String, &ModelSpec, PathBuf)> = Vec::new();
    for (key, spec) in &manifest.models {
        if spec.min_vram_gib * GIB > dev.vram as f64 {
            println!("model {key}: skipped, needs {:.1} GiB of VRAM", spec.min_vram_gib);
            continue;
        }
        match locate_and_check(key, spec, args) {
            Ok(p) => models.push((key, spec, p)),
            Err(e) => println!("model {key}: not used ({e:#})"),
        }
    }
    models.sort_by_key(|m| m.1.bytes);

    let mut steps = vec![
        Step { env: vec![("VULKAN_LLM_VALIDATION", "1")], ..Step::new("smoke", "vulkan-llm-smoke", &[]) },
        Step::new("dossier", "vulkan-llm-dossier", &[]),
        Step { env: vec![("VULKAN_LLM_VALIDATION", "1")], ..Step::new("subgroup-reduce", "vulkan-llm-reduce", &[]) },
    ];
    if !args.skip_tune {
        steps.push(Step::new("tune", "vulkan-llm-tune", &["--kernel", "all", "--grid", "small"]));
        steps.push(Step::new("tune-gemv_q", "vulkan-llm-tune", &["--kernel", "gemv_q", "--grid", "full"]));
    }
    if let Some((_, _, path)) = models.first() {
        // Every pipeline the model uses, under the validation layers, on a short batched run.
        let p = path.display().to_string();
        let a = ["--model", p.as_str(), "--npl", "4", "--npp", "32", "--ntg", "8", "--verify"];
        steps.push(Step { env: vec![("VULKAN_LLM_VALIDATION", "1")], ..Step::new("validation", "vulkan-llm-batched", &a) });
    }
    if let Some(par) = &manifest.parity {
        for (key, spec, path) in &models {
            let stem = spec.file.trim_end_matches(".gguf");
            let out = root.join("parity/out").join(stem);
            if !out.is_dir() {
                println!("parity {key}: no llama.cpp outputs in {}", out.display());
                continue;
            }
            for mode in &par.modes {
                for (pi, prompt) in par.prompts.iter().enumerate() {
                    let i = pi + 1;
                    let mut a: Vec<String> = vec!["--model".into(), path.display().to_string()];
                    a.extend(prompt.iter().cloned());
                    a.push("--llama".into());
                    a.push(out.join(format!("p{i}.cuda.json")).display().to_string());
                    a.push("--floor".into());
                    a.push(out.join(format!("p{i}.cpu_tf.json")).display().to_string());
                    a.extend(mode.iter().cloned());
                    let label = if mode.iter().any(|m| m == "--no-coopmat") { "exact" } else { "default" };
                    steps.push(Step { name: format!("parity-{key}-{label}-p{i}"), bin: "vulkan-llm-parity", args: a, env: Vec::new() });
                }
            }
        }
    }

    let mut report = Vec::new();
    let mut all_ok = true;
    for (n, step) in steps.iter().enumerate() {
        let log = dir.join(format!("{:02}-{}.log", n + 1, step.name));
        let bin = sibling_exe(step.bin)?;
        print!("[{:>2}/{}] {:<40} ", n + 1, steps.len(), step.name);
        std::io::stdout().flush()?;
        let t = Instant::now();
        let file = std::fs::File::create(&log)?;
        let status = Command::new(&bin)
            .args(&step.args)
            .envs(step.env.iter().copied())
            .current_dir(&root)
            .stdout(file.try_clone()?)
            .stderr(file)
            .status()
            .with_context(|| format!("start {}", bin.display()))?;
        let secs = t.elapsed().as_secs_f64();
        let ok = status.success();
        all_ok &= ok;
        println!("{} ({secs:.0} s)", if ok { "ok" } else { "FAIL" });
        if !ok {
            // The end of the log is usually the error.
            let text = std::fs::read_to_string(&log).unwrap_or_default();
            let lines: Vec<&str> = text.lines().collect();
            for l in &lines[lines.len().saturating_sub(8)..] {
                println!("      | {l}");
            }
        }
        report.push(json!({"step": step.name, "ok": ok, "seconds": secs, "log": log}));
    }
    println!(
        "bring-up: {}. Files to commit: profiles/device/{slug}.json, profiles/autotune/{slug}.json{}",
        if all_ok { "all steps passed" } else { "SOME STEPS FAILED" },
        if manifest.bands.contains_key(&dev.slug) { "" } else { ", repro/manifest.json (new band)" },
        slug = dev.slug
    );
    Ok((json!({"dir": dir, "steps": report, "ok": all_ok}), all_ok))
}

fn sibling_exe(name: &str) -> Result<PathBuf> {
    let me = std::env::current_exe()?;
    let p = me.with_file_name(format!("{name}{}", std::env::consts::EXE_SUFFIX));
    if !p.exists() {
        bail!("{} not found; build the workspace first: cargo build --release --workspace", p.display());
    }
    Ok(p)
}

/// Find the model (an explicit `--model KEY=PATH`, else by file name under each
/// `--models` directory, up to 4 levels deep) and check its size and SHA-256.
fn locate_and_check(key: &str, spec: &ModelSpec, args: &Args) -> Result<PathBuf> {
    let path = match args.overrides.get(key) {
        Some(p) => p.clone(),
        None => args.models.iter().find_map(|d| find_file(d, &spec.file, 4)).with_context(|| {
            format!(
                "{} not found under {}. Download it (pinned revision):\n  curl -L -o {} {}",
                spec.file,
                if args.models.is_empty() {
                    "any directory (pass --models DIR)".to_string()
                } else {
                    args.models.iter().map(|d| d.display().to_string()).collect::<Vec<_>>().join(", ")
                },
                spec.file,
                spec.url
            )
        })?,
    };
    let meta = std::fs::metadata(&path).with_context(|| format!("stat {}", path.display()))?;
    if meta.len() != spec.bytes {
        bail!("{}: {} bytes, expected {} (a different file or quantization)", path.display(), meta.len(), spec.bytes);
    }
    if args.skip_hash {
        println!("model {}: size ok, hash not checked (--skip-hash)", path.display());
        return Ok(path);
    }
    let hash = cached_sha256(&path, &meta)?;
    if !hash.eq_ignore_ascii_case(&spec.sha256) {
        bail!("{}: SHA-256 {hash}, expected {}", path.display(), spec.sha256);
    }
    println!("model {}: SHA-256 ok", path.display());
    Ok(path)
}

fn find_file(dir: &Path, name: &str, depth: usize) -> Option<PathBuf> {
    let direct = dir.join(name);
    if direct.is_file() {
        return Some(direct);
    }
    if depth == 0 {
        return None;
    }
    let mut subdirs: Vec<PathBuf> =
        std::fs::read_dir(dir).ok()?.filter_map(|e| e.ok()).map(|e| e.path()).filter(|p| p.is_dir()).collect();
    subdirs.sort();
    subdirs.into_iter().find_map(|d| find_file(&d, name, depth - 1))
}

/// SHA-256 of `path`, cached in `target/repro-hash-cache.json` by (path, size, mtime).
fn cached_sha256(path: &Path, meta: &std::fs::Metadata) -> Result<String> {
    let cache_path = workspace_root().join("target/repro-hash-cache.json");
    let mut cache: BTreeMap<String, Value> =
        std::fs::read_to_string(&cache_path).ok().and_then(|t| serde_json::from_str(&t).ok()).unwrap_or_default();
    let key = std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf()).display().to_string();
    let mtime = meta.modified().ok().and_then(|t| t.duration_since(UNIX_EPOCH).ok()).map_or(0, |d| d.as_secs());
    if let Some(c) = cache.get(&key) {
        if c["bytes"].as_u64() == Some(meta.len()) && c["mtime"].as_u64() == Some(mtime) {
            if let Some(h) = c["sha256"].as_str() {
                return Ok(h.to_string());
            }
        }
    }
    let t = Instant::now();
    let mut f = std::fs::File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 8 << 20];
    let (mut done, mut last) = (0u64, Instant::now());
    loop {
        let n = f.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
        done += n as u64;
        if last.elapsed().as_secs_f64() > 2.0 {
            print!("\r  hashing {}: {:>3.0}%", path.display(), 100.0 * done as f64 / meta.len().max(1) as f64);
            std::io::stdout().flush()?;
            last = Instant::now();
        }
    }
    let hash: String = hasher.finalize().iter().map(|b| format!("{b:02x}")).collect();
    // Clear the progress line (it is longer than "hashed ... in N s").
    println!("\r  hashed {} in {:.1} s{:10}", path.display(), t.elapsed().as_secs_f64(), "");
    cache.insert(key, json!({"bytes": meta.len(), "mtime": mtime, "sha256": hash}));
    if let Some(dir) = cache_path.parent() {
        let _ = std::fs::create_dir_all(dir);
    }
    let _ = std::fs::write(&cache_path, serde_json::to_string_pretty(&cache)?);
    Ok(hash)
}

fn round1(v: f64) -> f64 {
    (v * 10.0).round() / 10.0
}

fn median(v: &[f64]) -> f64 {
    let mut s = v.to_vec();
    s.sort_by(f64::total_cmp);
    let n = s.len();
    if n % 2 == 1 {
        s[n / 2]
    } else {
        (s[n / 2 - 1] + s[n / 2]) / 2.0
    }
}

/// UTC date as YYYY-MM-DD (civil-from-days, Howard Hinnant's algorithm).
fn today() -> String {
    let days = SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs() / 86400) as i64;
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = yoe + era * 400 + i64::from(m <= 2);
    format!("{y:04}-{m:02}-{d:02}")
}

fn list(m: &Manifest) {
    println!("{}\n", m.about);
    println!("models:");
    for (k, s) in &m.models {
        println!("  {k}: {} ({:.2} GB)\n    sha256 {}\n    {}", s.file, s.bytes as f64 / 1e9, s.sha256, s.url);
    }
    println!("\nsuites:");
    for s in &m.suites {
        println!("  {} [{}]: {}\n    verify: {}\n    bench:  {}", s.name, s.model, s.about, s.verify.join(" "), s.bench.join(" "));
    }
    println!("\nreference bands:");
    for (slug, d) in &m.bands {
        println!("  {slug}: {} (driver {}, {}, {} runs, ±{:.0}%) {}", d.device, d.fingerprint, d.measured, d.runs, d.tolerance * 100.0, d.host);
        for (suite, rows) in &d.suites {
            let pp: Vec<String> = rows.iter().map(|r| format!("{}:{:.0}", r.b, r.pp)).collect();
            let tg: Vec<String> = rows.iter().map(|r| format!("{}:{:.0}", r.b, r.tg)).collect();
            println!("    {suite}: PP {}  TG {}", pp.join(" "), tg.join(" "));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn median_odd_even() {
        assert_eq!(median(&[3.0, 1.0, 2.0]), 2.0);
        assert_eq!(median(&[4.0, 1.0]), 2.5);
    }

    #[test]
    fn judge_bands() {
        let exp = vec![BandRow { b: 1, pp: 100.0, tg: 100.0 }, BandRow { b: 8, pp: 100.0, tg: 100.0 }];
        let ok = [BandRow { b: 1, pp: 91.0, tg: 115.0 }, BandRow { b: 8, pp: 100.0, tg: 100.0 }];
        let (rows, pass) = judge(&ok, Some(&exp), 0.10, false);
        assert!(pass);
        assert_eq!(rows[0]["status"], "high");
        let low = [BandRow { b: 1, pp: 100.0, tg: 89.0 }];
        assert!(!judge(&low, Some(&exp), 0.10, false).1);
        // Recording never fails; an unknown device is unrated, not failed.
        assert!(judge(&low, Some(&exp), 0.10, true).1);
        assert!(judge(&low, None, 0.10, false).1);
    }

    #[test]
    fn shipped_manifest_parses() {
        let text = std::fs::read_to_string(workspace_root().join("repro/manifest.json")).unwrap();
        let m: Manifest = serde_json::from_str(&text).unwrap();
        for s in &m.suites {
            assert!(m.models.contains_key(&s.model), "suite {} names unknown model {}", s.name, s.model);
        }
        for d in m.bands.values() {
            for name in d.suites.keys() {
                assert!(m.suites.iter().any(|s| &s.name == name), "band for unknown suite {name}");
            }
        }
    }
}
