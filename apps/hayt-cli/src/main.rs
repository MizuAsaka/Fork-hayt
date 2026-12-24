//! `hayt`: unified native macOS host CLI for Hayt.
//!
//! Replaces sprawling shell launchers with a single typed front end backed by
//! `hayt_core::run_config`:
//! - `hayt run`: resolve profile/hardware policy, print `hayt-run:` manifest, launch ARM64 Wine
//! - `hayt config`: inspect effective config (`text|env|toml|json`), explain provenance, list profiles
//! - `hayt prewarm`: offline shader + Metal archive prebuild for a profile
//! - `hayt doctor`: host environment, ARM64 Wine/SDK/bridge, Low Power Mode, and Chromium checks
//! - `hayt bench`: clean-room `scenario.jsonl` benchmark runner, scorer, visual comparator, flicker check, and A/B harness
//! - `hayt test`: run Tier 1/2/3 regression test suites

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode};

use anyhow::{Context, Result, bail};
use clap::{Parser, Subcommand, ValueEnum};
use hayt_core::run_config::{
    HostCaps, ResolveInput, ResolvedConfig, WineRuntime, collect_process_env, list_profiles,
    load_profile, parse_settings_ini, resolve,
};

#[derive(Parser)]
#[command(
    name = "hayt",
    version,
    about = "Native Apple Silicon ARM64/Metal compatibility layer CLI"
)]
struct Cli {
    #[command(subcommand)]
    command: TopCommand,
}

#[derive(Subcommand)]
enum TopCommand {
    /// Launch a title under Native ARM64 Wine using a declarative profile & hardware policy.
    Run {
        /// Path to the title executable (macOS path or Wine Z:\ path).
        exe: PathBuf,
        /// Declarative profile name under profiles/*.toml or path to a TOML profile.
        #[arg(long, default_value = "default")]
        profile: String,
        /// Override output resolution (e.g. 1920x1080, 2560x1440, 3840x2160).
        #[arg(long)]
        output: Option<String>,
        /// Lighting / ray tracing mode: off, compute, hw.
        #[arg(long)]
        rays: Option<String>,
        /// Frame generation toggle: on or off.
        #[arg(long)]
        fg: Option<String>,
        /// HDR10 toggle: on or off.
        #[arg(long)]
        hdr: Option<String>,
        /// ARM64 Wine translator runtime: crossarch or fex.
        #[arg(long)]
        runtime: Option<String>,
        /// Launch through a macOS app bundle to trigger macOS Game Mode (HAYT_APP=1).
        #[arg(long)]
        app: bool,
        /// Explicit KEY=VAL environment overrides (repeatable).
        #[arg(long = "set", value_name = "KEY=VAL")]
        overrides: Vec<String>,
        /// Permit an unregistered opt-in HAYT_* variable under --strict (repeatable).
        #[arg(long = "allow-var", value_name = "KEY")]
        allow_vars: Vec<String>,
        /// Fail on unknown variables or config conflicts.
        #[arg(long)]
        strict: bool,
        /// Print the resolved manifest and command without executing Wine.
        #[arg(long)]
        dry_run: bool,
        /// Optional log file path for session output.
        #[arg(long)]
        log: Option<PathBuf>,
        /// Optional path to F10 settings.ini.
        #[arg(long)]
        settings_ini: Option<PathBuf>,
    },

    /// Inspect effective run configuration, simulate hosts, or list declarative profiles.
    Config {
        #[command(subcommand)]
        sub: Option<ConfigSub>,
        /// Resolve and print the effective configuration.
        #[arg(long)]
        effective: bool,
        /// Profile name under profiles/*.toml or explicit path.
        #[arg(long, default_value = "default")]
        profile: String,
        /// Simulate a host (e.g. gpu=apple9,ram=16,macos=26,runtime=crossarch,fsr4=0).
        #[arg(long)]
        host: Option<String>,
        /// Optional path to F10 settings.ini.
        #[arg(long)]
        settings_ini: Option<PathBuf>,
        /// Output format.
        #[arg(long, value_enum, default_value_t = ConfigFormat::Text)]
        format: ConfigFormat,
        /// Annotate each setting with its precedence layer provenance.
        #[arg(long)]
        explain: bool,
        /// Fail with non-zero exit if any unknown variable or conflict is present.
        #[arg(long)]
        strict: bool,
        /// Permit an unregistered opt-in HAYT_* variable under --strict (repeatable).
        #[arg(long = "allow-var", value_name = "KEY")]
        allow_vars: Vec<String>,
        /// Explicit KEY=VAL overrides (repeatable).
        #[arg(long = "set", value_name = "KEY=VAL")]
        overrides: Vec<String>,
    },

    /// Prebuild translated shaders and Metal binary archives ahead of gameplay.
    Prewarm {
        /// Path to the title executable.
        exe: PathBuf,
        /// Declarative profile name under profiles/*.toml.
        #[arg(long, default_value = "default")]
        profile: String,
        /// Rebuild existing cached entries.
        #[arg(long)]
        force: bool,
        /// Prebuild compute pipelines only.
        #[arg(long)]
        compute_only: bool,
        /// Print the resolved prewarm plan without executing.
        #[arg(long)]
        dry_run: bool,
    },

    /// Check Apple Silicon host, ARM64 Wine, SDK, Metal bridge, Low Power Mode, and Chromium contention.
    Doctor {
        /// Emit machine-readable JSON output.
        #[arg(long)]
        json: bool,
    },

    /// Clean-room standardized benchmarking, visual A/B, and temporal flicker checks.
    Bench {
        /// Subcommand: run, ab, score, compare, flicker.
        subcommand: String,
        /// Arguments forwarded directly to tools/bench/<subcommand>.py.
        #[arg(trailing_var_arg = true, allow_hyphen_values = true)]
        args: Vec<String>,
    },

    /// Run Hayt regression test tiers (Tier 1 static/unit, Tier 2 matrix/shader, Tier 3 macOS/Metal).
    Test {
        #[arg(long)]
        tier1: bool,
        #[arg(long)]
        tier2: bool,
        #[arg(long)]
        tier3: bool,
        #[arg(long)]
        all: bool,
    },
}

#[derive(Subcommand)]
enum ConfigSub {
    /// List available declarative profiles in profiles/*.toml.
    Profiles,
}

#[derive(Clone, Copy, Debug, ValueEnum)]
enum ConfigFormat {
    Text,
    Env,
    Toml,
    Json,
}

fn find_repo_root() -> Result<PathBuf> {
    if let Ok(env_root) = std::env::var("HAYT_REPO_ROOT") {
        let p = PathBuf::from(env_root);
        if p.join(".hayt-root").is_file() {
            return Ok(p);
        }
    }
    let mut cur = std::env::current_dir().context("reading current directory")?;
    loop {
        if cur.join(".hayt-root").is_file() {
            return Ok(cur);
        }
        if !cur.pop() {
            break;
        }
    }
    if let Ok(exe) = std::env::current_exe()
        && let Some(mut dir) = exe.parent().map(Path::to_path_buf)
    {
        loop {
            if dir.join(".hayt-root").is_file() {
                return Ok(dir);
            }
            if !dir.pop() {
                break;
            }
        }
    }
    bail!("could not locate repository root (.hayt-root); run inside a Hayt checkout or set HAYT_REPO_ROOT")
}

fn parse_kv_overrides(pairs: &[String]) -> Result<BTreeMap<String, String>> {
    let mut map = BTreeMap::new();
    for item in pairs {
        let Some((k, v)) = item.split_once('=') else {
            bail!("invalid --set '{item}' (expected KEY=VAL)");
        };
        map.insert(k.trim().to_owned(), v.trim().to_owned());
    }
    Ok(map)
}

fn parse_on_off(flag: &str, raw: &str) -> Result<&'static str> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "1" | "on" | "true" | "yes" => Ok("1"),
        "0" | "off" | "false" | "no" => Ok("0"),
        other => bail!("invalid --{flag} '{other}' (expected on or off)"),
    }
}

#[allow(clippy::too_many_arguments)]
fn resolve_cli_config(
    repo_root: &Path,
    profile_name: &str,
    host_override: Option<&str>,
    settings_ini_path: Option<&Path>,
    cli_overrides: BTreeMap<String, String>,
    allow_vars: &[String],
    include_process_env: bool,
) -> Result<ResolvedConfig> {
    let mut host = HostCaps::detect(repo_root, None);
    if let Some(spec) = host_override {
        host = HostCaps::parse_override(spec, &host)?;
    }
    let profile_file = if profile_name.is_empty() {
        None
    } else {
        Some(load_profile(repo_root, profile_name)?)
    };
    let settings_ini = match settings_ini_path {
        Some(p) => parse_settings_ini(p)?,
        None => BTreeMap::new(),
    };
    let mut explicit_env = if include_process_env {
        collect_process_env()
    } else {
        BTreeMap::new()
    };
    for (k, v) in cli_overrides {
        explicit_env.insert(k, v);
    }
    if !profile_name.is_empty() {
        explicit_env
            .entry("HAYT_PROFILE".to_owned())
            .or_insert_with(|| profile_name.to_owned());
    }
    let allow_unknown: BTreeSet<String> = allow_vars.iter().cloned().collect();
    Ok(resolve(&ResolveInput {
        host,
        profile_name: Some(profile_name.to_owned()),
        profile_file,
        settings_ini,
        explicit_env,
        allow_unknown,
    }))
}

fn find_arm64_wine(repo_root: &Path) -> Option<PathBuf> {
    if let Ok(explicit) = std::env::var("HAYT_WINE_DIR") {
        let p = PathBuf::from(explicit).join("bin/wine");
        if p.is_file() {
            return Some(p);
        }
    }
    let home = std::env::var("HOME").unwrap_or_default();
    let candidates = [
        repo_root.join("target/wine-arm64/bin/wine"),
        PathBuf::from(&home).join("Library/Caches/hayt-macos-arm64/target/wine-arm64/bin/wine"),
        PathBuf::from(&home).join("Library/Caches/winmac-macos-arm64/target/wine-arm64/bin/wine"),
        PathBuf::from(&home).join("Library/Caches/victory-macos-arm64/target/wine-arm64/bin/wine"),
    ];
    candidates.into_iter().find(|p| p.is_file())
}

fn find_arm64ec_sdk(repo_root: &Path) -> Option<PathBuf> {
    if let Ok(explicit) = std::env::var("HAYT_ARM64EC_SDK") {
        let p = PathBuf::from(explicit);
        if p.join("crt/lib/arm64ec/msvcrt.lib").is_file() {
            return Some(p);
        }
    }
    let home = std::env::var("HOME").unwrap_or_default();
    let candidates = [
        repo_root.join("target/arm64ec-sdk"),
        PathBuf::from(&home).join("Library/Caches/hayt-macos-arm64/arm64ec-sdk"),
        PathBuf::from(&home).join("Library/Caches/winmac-macos-arm64/arm64ec-sdk"),
        PathBuf::from(&home).join("Library/Caches/victory-macos-arm64/arm64ec-sdk"),
    ];
    candidates
        .into_iter()
        .find(|p| p.join("crt/lib/arm64ec/msvcrt.lib").is_file())
}

fn find_wine_prefix(repo_root: &Path, runtime: WineRuntime) -> PathBuf {
    if let Ok(pfx) = std::env::var("WINEPREFIX")
        && !pfx.is_empty()
    {
        return PathBuf::from(pfx);
    }
    let suffix = match runtime {
        WineRuntime::Arm64CrossArch => "wineprefix-arm64-play-crossarch",
        WineRuntime::Arm64Fex => "wineprefix-arm64-play",
    };
    let home = std::env::var("HOME").unwrap_or_default();
    for base in [
        repo_root.join("target"),
        PathBuf::from(&home).join("Library/Caches/hayt-macos-arm64/target"),
        PathBuf::from(&home).join("Library/Caches/winmac-macos-arm64/target"),
        PathBuf::from(&home).join("Library/Caches/victory-macos-arm64/target"),
    ] {
        let cand = base.join(suffix);
        if cand.is_dir() {
            return cand;
        }
    }
    repo_root.join("target").join(suffix)
}

fn low_power_mode_on() -> Option<bool> {
    let out = Command::new("pmset").arg("-g").output().ok()?;
    let text = String::from_utf8_lossy(&out.stdout);
    for line in text.lines() {
        let trimmed = line.trim();
        if let Some(rest) = trimmed.strip_prefix("lowpowermode") {
            return Some(rest.trim() == "1");
        }
    }
    None
}

fn detect_chromium_gpu_helpers() -> Vec<String> {
    let Ok(out) = Command::new("ps").args(["-axo", "comm="]).output() else {
        return Vec::new();
    };
    let text = String::from_utf8_lossy(&out.stdout);
    let mut found = BTreeSet::new();
    for line in text.lines() {
        for name in ["Google Chrome Helper (GPU)", "Arc Helper (GPU)", "Brave Browser Helper (GPU)", "Microsoft Edge Helper (GPU)"] {
            if line.contains(name) {
                found.insert(name.to_owned());
            }
        }
    }
    found.into_iter().collect()
}

fn run_doctor(repo_root: &Path, as_json: bool) -> Result<()> {
    let host = HostCaps::detect(repo_root, None);
    let wine = find_arm64_wine(repo_root);
    let sdk = find_arm64ec_sdk(repo_root);
    let bridge_so = repo_root.join("target/metal-arm64/aarch64-unix/hayt_metal.so");
    let bridge_dll = repo_root.join("target/metal-arm64/aarch64-windows/hayt_metal.dll");
    let low_power = low_power_mode_on();
    let chromium = detect_chromium_gpu_helpers();

    if as_json {
        println!(
            "{{\n  \"host\": \"{}\",\n  \"gpu_family\": {},\n  \"ram_gb\": {},\n  \"macos_major\": {},\n  \"runtime\": \"{}\",\n  \"arm64_wine\": {},\n  \"arm64ec_sdk\": {},\n  \"bridge_so\": {},\n  \"bridge_dll\": {},\n  \"fsr4_installed\": {},\n  \"low_power_mode\": {},\n  \"chromium_gpu_helpers\": {}\n}}",
            host.summary(),
            host.gpu_family,
            host.ram_gb,
            host.macos_major,
            host.runtime.as_str(),
            wine.is_some(),
            sdk.is_some(),
            bridge_so.is_file(),
            bridge_dll.is_file(),
            host.fsr4_installed,
            low_power.map(|b| b.to_string()).unwrap_or_else(|| "null".to_owned()),
            chromium.len(),
        );
        return Ok(());
    }

    println!("Hayt Doctor");
    println!("  host:           {}", host.summary());
    println!(
        "  arm64 wine:     {}",
        wine.as_ref()
            .map(|p| p.display().to_string())
            .unwrap_or_else(|| "MISSING (run ./setup.sh)".to_owned())
    );
    println!(
        "  arm64ec sdk:    {}",
        sdk.as_ref()
            .map(|p| p.display().to_string())
            .unwrap_or_else(|| "MISSING (run ./setup.sh)".to_owned())
    );
    println!(
        "  metal bridge:   so={} dll={}",
        if bridge_so.is_file() { "ok" } else { "missing" },
        if bridge_dll.is_file() { "ok" } else { "missing" }
    );
    println!(
        "  fsr4 runtime:   {}",
        if host.fsr4_installed { "installed" } else { "not installed (optional)" }
    );
    if let Some(lp) = low_power {
        println!(
            "  low power mode: {}",
            if lp { "ON (disable for benchmarking)" } else { "off" }
        );
    }
    if !chromium.is_empty() {
        println!(
            "  warning:        active Chromium GPU helper(s) detected ({}) — close before A/B benchmarking",
            chromium.join(", ")
        );
    }
    Ok(())
}

fn run_bench(repo_root: &Path, subcommand: &str, args: &[String]) -> Result<ExitCode> {
    let script = match subcommand {
        "run" => "run_bench.py",
        "ab" => "ab_pr.py",
        "score" => "score_log.py",
        "compare" => "compare_visuals.py",
        "flicker" => "check_burst_flicker.py",
        other => bail!("unknown bench subcommand '{other}' (expected: run, ab, score, compare, flicker)"),
    };
    let path = repo_root.join("tools/bench").join(script);
    if !path.is_file() {
        bail!("benchmark script missing at {}", path.display());
    }
    let status = Command::new("python3")
        .arg(&path)
        .args(args)
        .env("HAYT_REPO_ROOT", repo_root)
        .status()
        .with_context(|| format!("executing {}", path.display()))?;
    Ok(ExitCode::from(status.code().unwrap_or(1) as u8))
}

fn run_tests(repo_root: &Path, tier1: bool, tier2: bool, tier3: bool, all: bool) -> Result<ExitCode> {
    let run_all = all || (!tier1 && !tier2 && !tier3);
    if run_all || tier1 {
        let s = Command::new("cargo")
            .args(["xtask", "policy"])
            .current_dir(repo_root)
            .env("CARGO_INCREMENTAL", "0")
            .status()?;
        if !s.success() {
            return Ok(ExitCode::from(1));
        }
        let s = Command::new("cargo")
            .args(["test", "--workspace", "--exclude", "hayt-gpu"])
            .current_dir(repo_root)
            .env("CARGO_INCREMENTAL", "0")
            .status()?;
        if !s.success() {
            return Ok(ExitCode::from(1));
        }
    }
    if run_all || tier2 {
        let s = Command::new("cargo")
            .args(["test", "-p", "hayt-core", "run_config"])
            .current_dir(repo_root)
            .env("CARGO_INCREMENTAL", "0")
            .status()?;
        if !s.success() {
            return Ok(ExitCode::from(1));
        }
        let s = Command::new("cargo")
            .args(["test", "-p", "hayt-shader"])
            .current_dir(repo_root)
            .env("CARGO_INCREMENTAL", "0")
            .status()?;
        if !s.success() {
            return Ok(ExitCode::from(1));
        }
    }
    if run_all || tier3 {
        let host_runner = repo_root.join("tools/tests/run-host.sh");
        let s = Command::new("sh")
            .arg(&host_runner)
            .current_dir(repo_root)
            .status()
            .with_context(|| format!("running {}", host_runner.display()))?;
        if !s.success() {
            return Ok(ExitCode::from(1));
        }
    }
    Ok(ExitCode::SUCCESS)
}

fn main() -> Result<ExitCode> {
    let cli = Cli::parse();
    let repo_root = find_repo_root()?;

    match cli.command {
        TopCommand::Config {
            sub,
            effective: _,
            profile,
            host,
            settings_ini,
            format,
            explain,
            strict,
            allow_vars,
            overrides,
        } => {
            if matches!(sub, Some(ConfigSub::Profiles)) {
                for name in list_profiles(&repo_root) {
                    println!("{name}");
                }
                return Ok(ExitCode::SUCCESS);
            }
            let kv = parse_kv_overrides(&overrides)?;
            let resolved = resolve_cli_config(
                &repo_root,
                &profile,
                host.as_deref(),
                settings_ini.as_deref(),
                kv,
                &allow_vars,
                true,
            )?;
            let rendered = match format {
                ConfigFormat::Text => resolved.format_text(explain),
                ConfigFormat::Env => resolved.format_env(),
                ConfigFormat::Toml => resolved.format_toml(),
                ConfigFormat::Json => resolved.format_json(),
            };
            print!("{rendered}");
            if strict && resolved.has_conflicts() {
                for d in &resolved.diagnostics {
                    eprintln!("config {}: {}: {}", d.severity.as_str(), d.key, d.message);
                }
                return Ok(ExitCode::from(2));
            }
            Ok(ExitCode::SUCCESS)
        }
        TopCommand::Run {
            exe,
            profile,
            output,
            rays,
            fg,
            hdr,
            runtime,
            app,
            overrides,
            allow_vars,
            strict,
            dry_run,
            log,
            settings_ini,
        } => {
            let mut kv = parse_kv_overrides(&overrides)?;
            if let Some(v) = output {
                kv.insert("HAYT_OUTPUT".to_owned(), v);
            }
            if let Some(v) = rays {
                let norm = match v.trim().to_ascii_lowercase().as_str() {
                    "0" | "off" => "0",
                    "compute" => "compute",
                    "1" | "hw" | "hardware" => "1",
                    "hybrid" => "hybrid",
                    other => bail!("invalid --rays '{other}' (expected off, compute, hw, or hybrid)"),
                };
                kv.insert("HAYT_RAYS".to_owned(), norm.to_owned());
            }
            if let Some(v) = fg {
                kv.insert("HAYT_METALFX_FG".to_owned(), parse_on_off("fg", &v)?.to_owned());
            }
            if let Some(v) = hdr {
                kv.insert("HAYT_HDR".to_owned(), parse_on_off("hdr", &v)?.to_owned());
            }
            let host_override = runtime.as_deref().map(|r| format!("runtime={r}"));
            if app {
                kv.insert("HAYT_APP".to_owned(), "1".to_owned());
            }
            let resolved = resolve_cli_config(
                &repo_root,
                &profile,
                host_override.as_deref(),
                settings_ini.as_deref(),
                kv,
                &allow_vars,
                true,
            )?;
            println!("{}", resolved.manifest_line());
            if strict && resolved.has_conflicts() {
                for d in &resolved.diagnostics {
                    eprintln!("config {}: {}: {}", d.severity.as_str(), d.key, d.message);
                }
                return Ok(ExitCode::from(2));
            }
            let prefix = find_wine_prefix(&repo_root, resolved.host.runtime);
            let wine = find_arm64_wine(&repo_root);
            let rt_exe = repo_root.join("target/arm64ec-pc-windows-msvc/release/hayt-rt.exe");
            let bridge_dir = repo_root.join("target/metal-arm64");
            if dry_run {
                println!("wine:       {}", wine.as_ref().map(|p| p.display().to_string()).unwrap_or_else(|| "<auto>".to_owned()));
                println!("wineprefix: {}", prefix.display());
                println!("runtime:    {}", rt_exe.display());
                println!("bridge:     {}", bridge_dir.display());
                println!("exe:        {}", exe.display());
                if let Some(l) = &log {
                    println!("log:        {}", l.display());
                }
                return Ok(ExitCode::SUCCESS);
            }
            let wine_bin = wine.context("ARM64 Wine not found; run ./setup.sh or set HAYT_WINE_DIR")?;
            if !rt_exe.is_file() {
                bail!("ARM64EC runtime missing at {} (run ./setup.sh to build hayt-rt.exe)", rt_exe.display());
            }
            let mut launch_wine = wine_bin.clone();
            if resolved.get_bool("HAYT_APP") {
                let game_app = repo_root.join("tools/macos/game-app.sh");
                if game_app.is_file()
                    && let Ok(out) = Command::new("sh")
                        .arg(&game_app)
                        .arg(&wine_bin)
                        .arg(resolved.get("HAYT_APP_NAME"))
                        .output()
                    && out.status.success()
                {
                    let candidate = String::from_utf8_lossy(&out.stdout).trim().to_owned();
                    if !candidate.is_empty() {
                        launch_wine = PathBuf::from(candidate);
                    }
                }
            }
            let mut cmd = Command::new(&launch_wine);
            cmd.arg(&rt_exe)
                .arg("run")
                .arg("--console")
                .arg(resolved.get("HAYT_CONSOLE"))
                .arg(&exe)
                .env("WINEPREFIX", &prefix)
                .env("WINEMSYNC", "1")
                .env("WINEDLLPATH", &bridge_dir)
                .env(
                    "HAYT_METAL_DLL",
                    bridge_dir.join("aarch64-windows/hayt_metal.dll"),
                )
                .envs(resolved.env_map());
            if let Some(log_path) = log {
                if let Some(parent) = log_path.parent() {
                    std::fs::create_dir_all(parent)?;
                }
                let file = std::fs::File::create(&log_path)?;
                let err_file = file.try_clone()?;
                cmd.stdout(file).stderr(err_file);
            }
            let status = cmd.status().context("launching ARM64 Wine")?;
            Ok(ExitCode::from(status.code().unwrap_or(1) as u8))
        }
        TopCommand::Prewarm {
            exe,
            profile,
            force,
            compute_only,
            dry_run,
        } => {
            let mut kv = BTreeMap::new();
            if compute_only {
                kv.insert("HAYT_PREBUILD_COMPUTE_ONLY".to_owned(), "1".to_owned());
            }
            let mut allow = Vec::new();
            if compute_only {
                allow.push("HAYT_PREBUILD_COMPUTE_ONLY".to_owned());
            }
            let resolved =
                resolve_cli_config(&repo_root, &profile, None, None, kv, &allow, true)?;
            println!("{}", resolved.manifest_line());
            let rt_exe = repo_root.join("target/arm64ec-pc-windows-msvc/release/hayt-rt.exe");
            if dry_run {
                println!(
                    "prewarm: exe={} profile={} force={} compute_only={}",
                    exe.display(),
                    resolved.profile_name,
                    force,
                    compute_only
                );
                return Ok(ExitCode::SUCCESS);
            }
            let wine_bin = find_arm64_wine(&repo_root)
                .context("ARM64 Wine not found; run ./setup.sh or set HAYT_WINE_DIR")?;
            let prefix = find_wine_prefix(&repo_root, resolved.host.runtime);
            let bridge_dir = repo_root.join("target/metal-arm64");
            let mut cmd = Command::new(&wine_bin);
            cmd.arg(&rt_exe)
                .arg("translate")
                .arg("--cache")
                .arg("--pipelines")
                .arg(&exe)
                .env("WINEPREFIX", &prefix)
                .env("WINEDLLPATH", &bridge_dir)
                .envs(resolved.env_map());
            if force {
                cmd.env("HAYT_PREWARM_FORCE", "1");
            }
            let status = cmd.status().context("running offline prewarm")?;
            Ok(ExitCode::from(status.code().unwrap_or(1) as u8))
        }
        TopCommand::Doctor { json } => {
            run_doctor(&repo_root, json)?;
            Ok(ExitCode::SUCCESS)
        }
        TopCommand::Bench { subcommand, args } => run_bench(&repo_root, &subcommand, &args),
        TopCommand::Test {
            tier1,
            tier2,
            tier3,
            all,
        } => run_tests(&repo_root, tier1, tier2, tier3, all),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn workspace_root() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .parent()
            .unwrap()
            .to_path_buf()
    }

    #[test]
    fn lists_all_builtin_profiles() {
        let names = list_profiles(&workspace_root());
        for expected in [
            "default",
            "16gb-safe",
            "series-s-1080p-rt",
            "seriesx-1440p-rt",
            "seriesx-1440p-high-rt",
            "seriesx-4k-rt",
            "bench-seriesx-1440p-nofg",
        ] {
            assert!(names.iter().any(|n| n == expected), "missing profile {expected}");
        }
    }

    #[test]
    fn resolves_every_builtin_profile_cleanly() {
        let root = workspace_root();
        for name in list_profiles(&root) {
            let resolved = resolve_cli_config(
                &root,
                &name,
                Some("gpu=apple9,ram=64,macos=27,runtime=crossarch"),
                None,
                BTreeMap::new(),
                &[],
                false,
            )
            .unwrap_or_else(|e| panic!("profile {name} failed: {e}"));
            assert!(!resolved.has_conflicts(), "profile {name} had conflicts: {:?}", resolved.diagnostics);
            assert!(resolved.manifest_line().starts_with("hayt-run: profile="));
            let json = resolved.format_json();
            assert!(json.contains("\"effective_hash\""));
            assert!(json.contains("\"manifest\""));
        }
    }

    #[test]
    fn strict_rejects_typos_and_accepts_allow_var() {
        let root = workspace_root();
        let mut bad = BTreeMap::new();
        bad.insert("HAYT_OUTPT".to_owned(), "2560x1440".to_owned());
        let r = resolve_cli_config(
            &root,
            "default",
            Some("gpu=apple9,ram=36,macos=27"),
            None,
            bad,
            &[],
            false,
        )
        .unwrap();
        assert!(r.has_conflicts());

        let mut ok = BTreeMap::new();
        ok.insert("HAYT_EXPERIMENTAL_PR".to_owned(), "1".to_owned());
        let r2 = resolve_cli_config(
            &root,
            "default",
            Some("gpu=apple9,ram=36,macos=27"),
            None,
            ok,
            &["HAYT_EXPERIMENTAL_PR".to_owned()],
            false,
        )
        .unwrap();
        assert!(!r2.has_conflicts());
        assert_eq!(r2.get("HAYT_EXPERIMENTAL_PR"), "1");
    }

    #[test]
    fn cli_subcommands_parse_cleanly() {
        let parsed = Cli::try_parse_from([
            "hayt",
            "run",
            "--profile",
            "seriesx-1440p-rt",
            "--fg",
            "off",
            "--rays",
            "hw",
            "--strict",
            "--dry-run",
            "/tmp/title.exe",
        ])
        .unwrap();
        assert!(matches!(parsed.command, TopCommand::Run { dry_run: true, strict: true, .. }));

        let parsed_doc = Cli::try_parse_from(["hayt", "doctor", "--json"]).unwrap();
        assert!(matches!(parsed_doc.command, TopCommand::Doctor { json: true }));
    }
}
