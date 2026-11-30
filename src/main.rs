use clap::{Args, Parser, Subcommand};
use fitcheck::bench::{self, BenchError, Event, RateSource, TokenSource};
use fitcheck::catalog::{self, Catalog, Model};
use fitcheck::estimate::{self, Budget, KvCache, ModelFit, Settings, Verdict};
use fitcheck::hw::{self, GpuKind, Hardware, Note, Overrides};
use fitcheck::i18n::{fill, Lang};
use fitcheck::render::{wrap, Color, Style, Table};
use serde_json::{json, Value};
use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Duration;

// Printing to a closed pipe (`fitcheck list | head`) ends quietly instead of panicking.
macro_rules! println {
    () => { out(format_args!("\n")) };
    ($($arg:tt)*) => { out(format_args!("{}\n", format_args!($($arg)*))) };
}
macro_rules! print {
    ($($arg:tt)*) => { out(format_args!($($arg)*)) };
}

fn out(args: std::fmt::Arguments) {
    use std::io::Write;
    if let Err(e) = std::io::stdout().write_fmt(args) {
        if e.kind() == std::io::ErrorKind::BrokenPipe {
            std::process::exit(0);
        }
    }
}

const EXIT_HELP: &str = "\
Exit codes:
  0  success
  1  something could not be done (RAM unknown, model not found, benchmark failed)
  2  invalid usage or an invalid catalog file";

#[derive(Parser)]
#[command(
    name = "fitcheck",
    version,
    about = "Which local AI models will run on this machine, and how fast.",
    long_about = "Which local AI models will run on this machine, and how fast.\n\n\
        Without a command, fitcheck detects RAM, CPU and GPU and lists the models \
        from its catalog that fit, with the best quantization for each.",
    after_help = EXIT_HELP
)]
struct Cli {
    #[command(subcommand)]
    command: Option<Command>,
    #[command(flatten)]
    g: Global,
}

#[derive(Args, Clone)]
#[command(next_help_heading = "Global options")]
struct Global {
    /// Total RAM in GiB instead of the detected value ("what if" for another machine)
    #[arg(long, global = true, value_name = "GiB")]
    ram: Option<f64>,
    /// GPU memory in GiB instead of the detected GPUs; 0 means no GPU
    #[arg(long, global = true, value_name = "GiB")]
    vram: Option<f64>,
    /// Treat the machine as Apple Silicon (unified memory); --vram then sets the GPU share
    #[arg(long, global = true)]
    unified: bool,
    /// Context length in tokens that the estimate plans for
    #[arg(long, global = true, value_name = "TOKENS", default_value_t = estimate::DEFAULT_CTX)]
    ctx: u64,
    /// Type of the KV cache: f16, q8_0 or q4_0
    #[arg(
        long = "kv-cache",
        global = true,
        value_name = "TYPE",
        default_value = "f16"
    )]
    kv_cache: String,
    /// Merge this catalog file into the built-in one (instead of the user catalog)
    #[arg(long, global = true, value_name = "FILE", env = "FITCHECK_CATALOG")]
    catalog: Option<PathBuf>,
    /// Use only the built-in catalog, ignoring the user catalog file
    #[arg(long = "builtin-only", global = true)]
    builtin_only: bool,
    /// Output language: en or tr (default: FITCHECK_LANG, then LANG)
    #[arg(long, global = true, value_name = "LANG")]
    lang: Option<String>,
    /// Print JSON instead of text
    #[arg(long, global = true)]
    json: bool,
    /// Do not use colors (also: NO_COLOR environment variable)
    #[arg(long = "no-color", global = true)]
    no_color: bool,
}

#[derive(Subcommand)]
enum Command {
    /// List catalog models with their verdict on this machine
    List(ListArgs),
    /// Show the arithmetic behind the verdict for one model
    Why(WhyArgs),
    /// Show the detected hardware and what could not be detected
    Hw,
    /// Measure generation speed against a running local runtime
    Bench(BenchArgs),
    /// Inspect or check model catalogs
    Catalog {
        #[command(subcommand)]
        action: CatalogCmd,
    },
}

#[derive(Args)]
struct ListArgs {
    /// Only models whose id or name contains this text
    filter: Option<String>,
    /// Only this family (llama, qwen, gemma, mistral, phi, deepseek, gpt-oss, ...)
    #[arg(long)]
    family: Option<String>,
    /// Only models with this tag (chat, code, reasoning, vision, moe)
    #[arg(long)]
    tag: Option<String>,
    /// Only this verdict: gpu, partial, cpu or too-large
    #[arg(long)]
    verdict: Option<String>,
    /// Only models that run here (any verdict except too-large)
    #[arg(long)]
    fits: bool,
    /// Only models with at least this many billion parameters
    #[arg(long, value_name = "B")]
    min_params: Option<f64>,
    /// Only models with at most this many billion parameters
    #[arg(long, value_name = "B")]
    max_params: Option<f64>,
    /// Evaluate every model at this quantization instead of picking the best
    #[arg(long, value_name = "QUANT")]
    quant: Option<String>,
    /// Sort order: catalog, size, memory, name or verdict
    #[arg(long, default_value = "catalog")]
    sort: String,
}

#[derive(Args)]
struct WhyArgs {
    /// Model id, Ollama tag or name (see `fitcheck list`)
    model: String,
    /// Explain this quantization instead of the recommended one
    #[arg(long, value_name = "QUANT")]
    quant: Option<String>,
}

#[derive(Args)]
struct BenchArgs {
    /// Model name as the runtime knows it (e.g. llama3.2:3b for Ollama)
    #[arg(short, long)]
    model: Option<String>,
    /// Runtime URL; default: try Ollama (11434), llama.cpp (8080), LM Studio (1234) on 127.0.0.1
    #[arg(long)]
    url: Option<String>,
    /// API to use: ollama or openai; default: detect
    #[arg(long)]
    api: Option<String>,
    /// Prompt to send
    #[arg(long)]
    prompt: Option<String>,
    /// Tokens to generate per run
    #[arg(long, default_value_t = 128)]
    max_tokens: u32,
    /// Number of measured runs
    #[arg(long, default_value_t = 3)]
    runs: u32,
    /// Skip the short warm-up request (which also loads the model)
    #[arg(long)]
    no_warmup: bool,
    /// Timeout per request in seconds
    #[arg(long, default_value_t = 300)]
    timeout: u64,
    /// Bearer token, if the server needs one
    #[arg(long, env = "FITCHECK_API_KEY", hide_env_values = true)]
    api_key: Option<String>,
}

#[derive(Subcommand)]
enum CatalogCmd {
    /// Print where the user catalog file is looked for
    Path,
    /// Print the built-in catalog (a starting point for your own)
    Dump,
    /// Check a catalog file, as it would be merged into the built-in one
    Check {
        /// The file to check
        file: PathBuf,
    },
}

struct AppError {
    code: u8,
    msg: String,
    hints: Vec<String>,
}

impl AppError {
    fn new(code: u8, msg: impl Into<String>) -> Self {
        AppError {
            code,
            msg: msg.into(),
            hints: Vec::new(),
        }
    }
    fn hint(mut self, h: impl Into<String>) -> Self {
        self.hints.push(h.into());
        self
    }
}

type Res<T> = Result<T, AppError>;

fn main() -> ExitCode {
    let cli = Cli::parse();
    let lang = match cli.g.lang.as_deref() {
        Some(l) => match Lang::parse(l) {
            Some(l) => l,
            None => {
                eprintln!("error: --lang must be en or tr, not {l:?}");
                return ExitCode::from(2);
            }
        },
        None => Lang::from_env(),
    };
    let st = Style::detect(cli.g.no_color, lang);
    match run(cli, &st) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            let t = st.t();
            let err_style = Style {
                color: st.color && std::io::IsTerminal::is_terminal(&std::io::stderr()),
                ..st
            };
            eprintln!("{}: {}", err_style.paint(t.error, Color::Red), e.msg);
            for h in e.hints {
                eprintln!("{}: {h}", err_style.paint(t.hint, Color::Dim));
            }
            ExitCode::from(e.code)
        }
    }
}

fn run(cli: Cli, st: &Style) -> Res<()> {
    let g = cli.g;
    match cli.command {
        Some(Command::Catalog { action }) => cmd_catalog(action, &g, st),
        Some(Command::Hw) => {
            let ctx = Ctx::new(&g, st)?;
            cmd_hw(&ctx)
        }
        Some(Command::List(a)) => {
            let ctx = Ctx::new(&g, st)?;
            cmd_list(&ctx, a)
        }
        Some(Command::Why(a)) => {
            let ctx = Ctx::new(&g, st)?;
            cmd_why(&ctx, a)
        }
        Some(Command::Bench(a)) => cmd_bench(a, &g, st),
        None => {
            let ctx = Ctx::new(&g, st)?;
            cmd_summary(&ctx)
        }
    }
}

/// Everything the estimate commands share.
struct Ctx<'a> {
    st: &'a Style,
    json: bool,
    catalog: Catalog,
    hw: Hardware,
    settings: Settings,
    budget: Option<Budget>,
}

impl<'a> Ctx<'a> {
    fn new(g: &Global, st: &'a Style) -> Res<Ctx<'a>> {
        if let Some(r) = g.ram {
            if !(r.is_finite() && r > 0.0 && r <= 1_048_576.0) {
                return Err(AppError::new(
                    2,
                    format!("--ram must be a positive number of GiB, not {r}"),
                ));
            }
        }
        if let Some(v) = g.vram {
            if !(v.is_finite() && (0.0..=1_048_576.0).contains(&v)) {
                return Err(AppError::new(
                    2,
                    format!("--vram must be 0 or a positive number of GiB, not {v}"),
                ));
            }
        }
        if !(256..=100_000_000).contains(&g.ctx) {
            return Err(AppError::new(
                2,
                format!("--ctx must be between 256 and 100000000, not {}", g.ctx),
            ));
        }
        let kv = KvCache::parse(&g.kv_cache).ok_or_else(|| {
            AppError::new(
                2,
                format!("--kv-cache must be f16, q8_0 or q4_0, not {:?}", g.kv_cache),
            )
        })?;
        let catalog = load_catalog(g)?;
        let mut hw = hw::detect();
        hw::apply_overrides(
            &mut hw,
            &Overrides {
                ram_gib: g.ram,
                vram_gib: g.vram,
                unified: g.unified,
            },
        );
        let budget = Budget::from_hardware(&hw, &catalog.estimate);
        Ok(Ctx {
            st,
            json: g.json,
            catalog,
            hw,
            settings: Settings { ctx: g.ctx, kv },
            budget,
        })
    }

    fn budget(&self) -> Res<Budget> {
        self.budget
            .ok_or_else(|| AppError::new(1, self.st.t().ram_unknown_error))
    }

    fn fits(&self, b: &Budget) -> Vec<ModelFit> {
        self.catalog
            .models
            .iter()
            .map(|m| estimate::evaluate(&self.catalog, m, &self.settings, b))
            .collect()
    }
}

fn load_catalog(g: &Global) -> Res<Catalog> {
    let base = Catalog::builtin();
    let bad = |e: catalog::CatalogError| {
        AppError::new(2, format!("invalid catalog {e}"))
            .hint("`fitcheck catalog check <FILE>` shows every problem in a file")
    };
    if let Some(p) = &g.catalog {
        return base.merge_file(p).map_err(bad);
    }
    if !g.builtin_only {
        if let Some(p) = catalog::user_catalog_path().filter(|p| p.is_file()) {
            return base.merge_file(&p).map_err(bad);
        }
    }
    Ok(base)
}

fn print_json(v: &impl serde::Serialize) -> Res<()> {
    let s = serde_json::to_string_pretty(v).map_err(|e| AppError::new(1, e.to_string()))?;
    println!("{s}");
    Ok(())
}

fn settings_json(s: &Settings) -> Value {
    json!({ "ctx": s.ctx, "kv_cache": s.kv.name() })
}

// ---------------------------------------------------------------- hardware

fn note_text(st: &Style, n: &Note) -> String {
    let t = st.t();
    match n {
        Note::RamUnknown => t.n_ram_unknown.into(),
        Note::AvailableRamUnknown => t.n_avail_unknown.into(),
        Note::ContainerLimit { limit_bytes } => fill(t.n_container, &[&st.gib(*limit_bytes)]),
        Note::CpuModelUnknown => t.n_cpu_model.into(),
        Note::PhysicalCoresUnknown => t.n_phys_cores.into(),
        Note::NvidiaSmiFailed { error } => fill(t.n_nvidia_failed, &[error]),
        Note::VramUnknown { gpu } => fill(t.n_vram_unknown, &[gpu]),
        Note::NoGpuFound => t.n_no_gpu.into(),
        Note::GpuDetectionLimited { os } => fill(t.n_detect_limited, &[os]),
        Note::IntegratedOnly { gpu } => fill(t.n_integrated, &[gpu]),
        Note::UnsupportedGpu { gpu } => fill(t.n_unsupported, &[gpu]),
        Note::AppleGpuLimit {
            limit_bytes,
            from_sysctl,
        } => fill(
            if *from_sysctl {
                t.n_apple_sysctl
            } else {
                t.n_apple_default
            },
            &[&st.gib(*limit_bytes)],
        ),
        Note::NoAvx2 => t.n_no_avx2.into(),
        Note::MultiGpu { count } => fill(t.n_multi_gpu, &[count]),
    }
}

fn hw_json(ctx: &Ctx) -> Value {
    let mut v = serde_json::to_value(&ctx.hw).unwrap_or(Value::Null);
    if let Some(notes) = v.get_mut("notes").and_then(Value::as_array_mut) {
        for (n, note) in notes.iter_mut().zip(&ctx.hw.notes) {
            if let Some(o) = n.as_object_mut() {
                o.insert("message".into(), Value::String(note_text(ctx.st, note)));
            }
        }
    }
    v
}

fn ram_line(st: &Style, hw: &Hardware) -> String {
    let t = st.t();
    match &hw.ram {
        None => t.unknown.to_string(),
        Some(r) if r.overridden => fill(t.given_with_ram, &[&st.gib(r.total_bytes)]),
        Some(r) => {
            let mut s = match r.available_bytes {
                Some(a) => fill(t.ram_total_avail, &[&st.gib(r.total_bytes), &st.gib(a)]),
                None => fill(t.ram_total, &[&st.gib(r.total_bytes)]),
            };
            if let Some(l) = r.limit_bytes {
                s = format!("{s}, {}", fill(t.container_limit_short, &[&st.gib(l)]));
            }
            s
        }
    }
}

fn cpu_line(st: &Style, hw: &Hardware) -> String {
    let t = st.t();
    let model = hw
        .cpu
        .model
        .clone()
        .unwrap_or_else(|| t.unknown.to_string());
    let cores = match hw.cpu.physical_cores {
        Some(p) => fill(t.cores_threads, &[&p, &hw.cpu.logical_cores]),
        None => fill(t.threads, &[&hw.cpu.logical_cores]),
    };
    format!("{model}, {cores}")
}

fn gpu_lines(st: &Style, hw: &Hardware) -> Vec<String> {
    let t = st.t();
    if hw.gpus.is_empty() {
        return vec![t.none_found.to_string()];
    }
    hw.gpus
        .iter()
        .map(|g| {
            let detail = match (g.kind, g.vram_bytes) {
                (GpuKind::Unified, Some(v)) => fill(t.gpu_unified, &[&st.gib(v)]),
                (GpuKind::Integrated, _) => t.gpu_integrated.to_string(),
                (_, Some(v)) => {
                    let mut s = st.gib(v);
                    if g.source == "override" {
                        return format!("{} ({})", st.gib(v), t.given_with_vram);
                    }
                    if let Some(u) = g.vram_used_bytes {
                        s = format!("{s}, {}", fill(t.vram_in_use, &[&st.gib(u)]));
                    }
                    if !g.usable {
                        s = format!("{s}, {}", t.gpu_not_used);
                    }
                    s
                }
                (_, None) => t.vram_unknown.to_string(),
            };
            format!("{}, {detail}", g.name)
        })
        .collect()
}

fn budget_line(st: &Style, b: &Budget, s: &Settings) -> String {
    let t = st.t();
    if b.unified {
        fill(
            t.budget_unified,
            &[&st.gib(b.ram_budget), &st.gib(b.gpu_budget), &s.ctx],
        )
    } else if b.gpu_budget > 0 {
        fill(
            t.budget_gpu,
            &[&st.gib(b.gpu_budget), &st.gib(b.ram_budget), &s.ctx],
        )
    } else {
        fill(t.budget_cpu, &[&st.gib(b.ram_budget), &s.ctx])
    }
}

fn print_machine(ctx: &Ctx, b: &Budget) {
    let st = ctx.st;
    let t = st.t();
    let label = |s: &str| st.paint(&format!("{s:<4}"), Color::Bold);
    println!("{}  {}", label(t.ram), ram_line(st, &ctx.hw));
    println!("{}  {}", label(t.cpu), cpu_line(st, &ctx.hw));
    for (i, l) in gpu_lines(st, &ctx.hw).into_iter().enumerate() {
        let lab = if i == 0 { label(t.gpu) } else { " ".repeat(4) };
        println!("{lab}  {l}");
    }
    println!(
        "{}",
        st.paint(&budget_line(st, b, &ctx.settings), Color::Dim)
    );
}

fn cmd_hw(ctx: &Ctx) -> Res<()> {
    if ctx.json {
        return print_json(&json!({
            "hardware": hw_json(ctx),
            "budget": ctx.budget,
            "settings": settings_json(&ctx.settings),
        }));
    }
    let st = ctx.st;
    let t = st.t();
    let label = |s: &str| st.paint(&format!("{s:<7}"), Color::Bold);
    println!(
        "{}",
        st.paint(
            &format!("fitcheck {}", env!("CARGO_PKG_VERSION")),
            Color::Accent
        )
    );
    println!("{}  {} {}", label(t.system), ctx.hw.os, ctx.hw.arch);
    println!("{}  {}", label(t.ram), ram_line(st, &ctx.hw));
    println!("{}  {}", label(t.cpu), cpu_line(st, &ctx.hw));
    let simd = if ctx.hw.cpu.features.is_empty() {
        t.none_word.to_string()
    } else {
        ctx.hw.cpu.features.join(" ")
    };
    println!("{}  {}", label(t.simd), simd);
    for (i, l) in gpu_lines(st, &ctx.hw).into_iter().enumerate() {
        let lab = if i == 0 { label(t.gpu) } else { " ".repeat(7) };
        let src = ctx
            .hw
            .gpus
            .get(i)
            .map(|g| format!(" [{}]", g.source))
            .unwrap_or_default();
        println!("{lab}  {l}{}", st.paint(&src, Color::Dim));
    }
    if let Some(b) = &ctx.budget {
        println!();
        println!("{}", budget_line(st, b, &ctx.settings));
    }
    println!();
    println!("{}", st.paint(t.notes_title, Color::Bold));
    if ctx.hw.notes.is_empty() {
        println!("  {}", t.n_nothing);
    }
    for n in &ctx.hw.notes {
        println!("  - {}", wrap(&note_text(st, n), 92, "    "));
    }
    Ok(())
}

// ---------------------------------------------------------------- summary

fn cmd_summary(ctx: &Ctx) -> Res<()> {
    let b = ctx.budget()?;
    let fits = ctx.fits(&b);
    let rec = estimate::recommend(&fits);
    let runs = fits.iter().filter(|f| f.verdict.runs()).count();
    let too_large = fits.len() - runs;
    if ctx.json {
        return print_json(&json!({
            "fitcheck": env!("CARGO_PKG_VERSION"),
            "hardware": hw_json(ctx),
            "budget": b,
            "settings": settings_json(&ctx.settings),
            "counts": { "models": fits.len(), "run": runs, "too_large": too_large },
            "recommended": rec,
        }));
    }
    let st = ctx.st;
    let t = st.t();
    println!(
        "{}",
        st.paint(
            &format!("fitcheck {}", env!("CARGO_PKG_VERSION")),
            Color::Accent
        )
    );
    print_machine(ctx, &b);
    println!();
    if rec.is_empty() {
        println!(
            "{}",
            fill(t.nothing_runs, &[&fits.len(), &ctx.settings.ctx])
        );
        println!("{}", t.nothing_runs_hint);
        print_summary_notes(ctx);
        return Ok(());
    }
    println!("{}", st.paint(t.recommended_title, Color::Bold));
    let mut table = Table::new(&[
        t.col_model,
        t.col_quant,
        t.col_memory,
        t.col_runs,
        t.col_ollama,
    ])
    .align_right(2);
    for f in &rec {
        let e = f.best.as_ref().expect("recommended models run");
        let (v, c) = st.estimate_verdict(e);
        table.row(vec![
            (f.name.clone(), Color::Plain),
            (e.quant.clone(), Color::Plain),
            (st.gib(e.total_bytes), Color::Plain),
            (v, c),
            (f.ollama.clone().unwrap_or_default(), Color::Dim),
        ]);
    }
    print!("{}", table.render(st));
    println!();
    let used: Vec<Verdict> = rec.iter().map(|f| f.verdict).collect();
    let any_tight = rec
        .iter()
        .any(|f| f.best.as_ref().is_some_and(|e| e.tight.is_some()));
    for (v, line) in [
        (Verdict::Gpu, t.legend_gpu),
        (Verdict::Partial, t.legend_partial),
        (Verdict::Cpu, t.legend_cpu),
    ] {
        if used.contains(&v) {
            println!("{}", st.paint(line, Color::Dim));
        }
    }
    if any_tight {
        println!("{}", st.paint(t.legend_tight, Color::Dim));
    }
    let any_low = rec.iter().any(|f| {
        f.best
            .as_ref()
            .is_some_and(|e| catalog::quality_preference(&e.quality) > 0)
    });
    if any_low {
        println!("{}", st.paint(t.legend_low, Color::Dim));
    }
    println!();
    let counts = fill(t.footer_counts, &[&runs, &fits.len(), &too_large]);
    println!("{}", wrap(&counts, 96, ""));
    println!("{}", wrap(t.footer_more, 96, ""));
    println!("{}", wrap(t.footer_speed, 96, ""));
    print_summary_notes(ctx);
    Ok(())
}

/// The notes that change how the summary should be read.
fn print_summary_notes(ctx: &Ctx) {
    let st = ctx.st;
    let shown: Vec<&Note> = ctx
        .hw
        .notes
        .iter()
        .filter(|n| {
            !matches!(
                n,
                Note::AvailableRamUnknown
                    | Note::PhysicalCoresUnknown
                    | Note::CpuModelUnknown
                    | Note::AppleGpuLimit { .. }
                    | Note::GpuDetectionLimited { .. }
            )
        })
        .collect();
    if shown.is_empty() {
        return;
    }
    println!();
    for n in shown {
        println!(
            "{} {}",
            st.paint(&format!("{}:", st.t().hint), Color::Dim),
            note_text(st, n)
        );
    }
}

// ---------------------------------------------------------------- list

fn find_quant<'c>(c: &'c Catalog, name: &str, st: &Style) -> Res<&'c catalog::Quant> {
    c.quant(name).ok_or_else(|| {
        let known: Vec<&str> = c.quants.iter().map(|q| q.name.as_str()).collect();
        AppError::new(2, fill(st.t().quant_unknown, &[&name, &known.join(", ")]))
    })
}

fn params_cell(st: &Style, f: &ModelFit) -> String {
    match f.active_params_b {
        Some(a) => format!("{}/{}", st.params(f.params_b), st.params(a)),
        None => st.params(f.params_b),
    }
}

fn cmd_list(ctx: &Ctx, a: ListArgs) -> Res<()> {
    let st = ctx.st;
    let t = st.t();
    let b = ctx.budget()?;
    let verdict = match a.verdict.as_deref() {
        Some(v) => Some(Verdict::parse(v).ok_or_else(|| {
            AppError::new(
                2,
                format!("--verdict must be gpu, partial, cpu or too-large, not {v:?}"),
            )
        })?),
        None => None,
    };
    let sort = a.sort.to_ascii_lowercase();
    if !["catalog", "size", "memory", "name", "verdict"].contains(&sort.as_str()) {
        return Err(AppError::new(
            2,
            format!(
                "--sort must be catalog, size, memory, name or verdict, not {:?}",
                a.sort
            ),
        ));
    }
    let quant = match &a.quant {
        Some(q) => Some(find_quant(&ctx.catalog, q, st)?),
        None => None,
    };
    let lower = |s: &Option<String>| s.as_ref().map(|x| x.to_ascii_lowercase());
    let (filter, family, tag) = (lower(&a.filter), lower(&a.family), lower(&a.tag));

    let keep = |m: &Model| {
        filter.as_ref().is_none_or(|f| {
            m.id.contains(f.as_str()) || m.name.to_ascii_lowercase().contains(f.as_str())
        }) && family
            .as_ref()
            .is_none_or(|f| m.family.eq_ignore_ascii_case(f))
            && tag
                .as_ref()
                .is_none_or(|x| m.tags.iter().any(|t| t.eq_ignore_ascii_case(x)))
            && a.min_params.is_none_or(|p| m.params_b >= p)
            && a.max_params.is_none_or(|p| m.params_b <= p)
    };
    let mut rows: Vec<ModelFit> = ctx
        .catalog
        .models
        .iter()
        .filter(|m| keep(m))
        .filter_map(|m| match quant {
            Some(q) => estimate::evaluate_at(&ctx.catalog, m, q, &ctx.settings, &b),
            None => Some(estimate::evaluate(&ctx.catalog, m, &ctx.settings, &b)),
        })
        .filter(|f| verdict.is_none_or(|v| f.verdict == v))
        .filter(|f| !a.fits || f.verdict.runs())
        .collect();
    let mem = |f: &ModelFit| {
        f.best
            .as_ref()
            .or(f.estimates.first())
            .map(|e| e.total_bytes)
            .unwrap_or(0)
    };
    match sort.as_str() {
        "size" => rows.sort_by(|x, y| x.params_b.total_cmp(&y.params_b)),
        "memory" => rows.sort_by_key(|f| mem(f)),
        "name" => rows.sort_by(|x, y| {
            x.name
                .to_ascii_lowercase()
                .cmp(&y.name.to_ascii_lowercase())
        }),
        "verdict" => rows.sort_by(|x, y| {
            x.verdict
                .cmp(&y.verdict)
                .then(y.params_b.total_cmp(&x.params_b))
        }),
        _ => {}
    }

    if ctx.json {
        return print_json(&json!({
            "budget": b,
            "settings": settings_json(&ctx.settings),
            "quant": quant.map(|q| q.name.clone()),
            "models": rows,
        }));
    }
    println!(
        "{}",
        st.paint(&budget_line(st, &b, &ctx.settings), Color::Dim)
    );
    println!();
    if rows.is_empty() {
        println!("{}", t.list_empty);
        return Ok(());
    }
    let mut table = Table::new(&[
        t.col_id,
        t.col_params,
        t.col_quant,
        t.col_memory,
        t.col_runs,
        t.col_tags,
    ])
    .align_right(1)
    .align_right(3);
    for f in &rows {
        // When nothing fits, show the smallest option so the gap is visible.
        let e = f.best.as_ref().or(f.estimates.first());
        let (quant, mem, (v, c)) = match e {
            Some(e) => (
                e.quant.clone(),
                st.gib(e.total_bytes),
                st.estimate_verdict(e),
            ),
            None => (
                String::new(),
                String::new(),
                st.verdict(Verdict::TooLarge, 0.0),
            ),
        };
        let (v, c) = if f.verdict.runs() {
            (v, c)
        } else {
            st.verdict(Verdict::TooLarge, 0.0)
        };
        table.row(vec![
            (f.id.clone(), Color::Plain),
            (params_cell(st, f), Color::Plain),
            (
                quant,
                if f.verdict.runs() {
                    Color::Plain
                } else {
                    Color::Dim
                },
            ),
            (
                mem,
                if f.verdict.runs() {
                    Color::Plain
                } else {
                    Color::Dim
                },
            ),
            (v, c),
            (f.tags.join(","), Color::Dim),
        ]);
    }
    print!("{}", table.render(st));
    println!();
    println!(
        "{}",
        fill(t.list_count, &[&rows.len(), &ctx.catalog.models.len()])
    );
    if let Some(q) = quant {
        println!("{}", fill(t.at_quant, &[&q.name]));
    }
    Ok(())
}

// ---------------------------------------------------------------- why

fn cmd_why(ctx: &Ctx, a: WhyArgs) -> Res<()> {
    let st = ctx.st;
    let t = st.t();
    let c = &ctx.catalog;
    let m = c.find(&a.model).ok_or_else(|| {
        let s = c.suggest(&a.model, 4);
        let e = AppError::new(1, fill(t.not_found, &[&a.model]));
        if s.is_empty() {
            e.hint(t.see_list)
        } else {
            e.hint(fill(t.did_you_mean, &[&s.join(", ")]))
        }
    })?;
    let b = ctx.budget()?;
    let fit = estimate::evaluate(c, m, &ctx.settings, &b);
    let quants = c.quants_for(m);
    let focus = match &a.quant {
        Some(q) => {
            let q = find_quant(c, q, st)?;
            if !quants.iter().any(|x| x.name == q.name) {
                let offered: Vec<&str> = quants.iter().map(|q| q.name.as_str()).collect();
                return Err(AppError::new(
                    2,
                    fill(t.quant_not_offered, &[&m.id, &q.name, &offered.join(", ")]),
                ));
            }
            fit.estimates.iter().find(|e| e.quant == q.name).cloned()
        }
        None => fit.best.clone(),
    }
    // Nothing fits: explain the smallest one.
    .or_else(|| fit.estimates.first().cloned())
    .ok_or_else(|| AppError::new(1, "no quantization applies to this model"))?;

    if ctx.json {
        return print_json(&json!({
            "model": m,
            "settings": settings_json(&ctx.settings),
            "budget": b,
            "estimate_params": c.estimate,
            "recommended_quant": fit.best.as_ref().map(|e| e.quant.clone()),
            "focus": focus,
            "estimates": fit.estimates,
        }));
    }

    let ctx_used = estimate::effective_ctx(m, &ctx.settings);
    println!(
        "{} {}",
        st.paint(&m.name, Color::Accent),
        st.paint(&format!("({})", m.id), Color::Dim)
    );
    let mut facts = vec![format!("{} {}", st.params(m.params_b), t.w_params)];
    if let Some(act) = m.active_params_b {
        facts.push(fill(t.w_active, &[&st.params(act)]));
    }
    facts.push(format!("{} {}", m.layers, t.w_layers));
    match (m.kv_values_per_layer, m.kv_heads, m.head_dim) {
        (None, Some(h), Some(d)) => facts.push(fill(t.w_kv_layout, &[&h, &d])),
        _ => facts.push(fill(t.w_kv_values, &[&m.kv_values()])),
    }
    facts.push(fill(t.w_max_ctx, &[&m.context]));
    println!("  {}", facts.join(" · "));
    let mut meta = Vec::new();
    if !m.license.is_empty() {
        meta.push(format!("{}: {}", t.w_license, m.license));
    }
    if !m.released.is_empty() {
        meta.push(fill(t.w_released, &[&m.released]));
    }
    if let Some(o) = &m.ollama {
        meta.push(format!("{}: {o}", t.w_ollama));
    }
    if !meta.is_empty() {
        println!("  {}", meta.join(" · "));
    }
    if let Some(n) = &m.note {
        println!("  {}", wrap(&format!("{}: {n}", t.w_note), 96, "  "));
    }
    if ctx_used < ctx.settings.ctx {
        println!(
            "  {}",
            st.paint(
                &fill(t.ctx_capped, &[&ctx_used, &ctx.settings.ctx]),
                Color::Yellow
            )
        );
    }
    println!();

    let e = &focus;
    let p = &c.estimate;
    println!(
        "{}",
        st.paint(
            &fill(
                t.w_memory_at,
                &[
                    &e.quant,
                    &st.num(e.bits, 2),
                    &e.ctx,
                    &ctx.settings.kv.name()
                ]
            ),
            Color::Bold
        )
    );
    let bpv = ctx.settings.kv.bytes_per_value();
    let gib_f = |bytes: u64| st.num(bytes as f64 / (1u64 << 30) as f64, 2);
    let lines = [
        (
            t.w_weights,
            format!(
                "{} × 10⁹ × {} / 8",
                st.num(m.params_b, 2),
                st.num(e.bits, 2)
            ),
            e.weights_bytes,
        ),
        (
            t.w_kv,
            fill(
                t.w_kv_formula,
                &[
                    &m.layers,
                    &m.kv_values(),
                    &e.ctx,
                    &st.num(bpv, if bpv.fract() == 0.0 { 0 } else { 4 }),
                ],
            ),
            e.kv_bytes,
        ),
        (
            t.w_overhead,
            format!(
                "{} GiB + {} × ({} + {}) GiB",
                st.num(p.overhead_gib, 2),
                st.percent(p.overhead_fraction),
                gib_f(e.weights_bytes),
                gib_f(e.kv_bytes)
            ),
            e.overhead_bytes,
        ),
    ];
    let lw = lines
        .iter()
        .map(|l| l.0.chars().count())
        .max()
        .unwrap_or(0)
        .max(t.w_total.chars().count());
    let fw = lines.iter().map(|l| l.1.chars().count()).max().unwrap_or(0);
    for (name, formula, bytes) in &lines {
        let pad_n = lw - name.chars().count();
        let pad_f = fw - formula.chars().count();
        println!(
            "  {name}{}  {formula}{}  = {:>9}",
            " ".repeat(pad_n),
            " ".repeat(pad_f),
            st.gib(*bytes)
        );
    }
    let pad_n = lw - t.w_total.chars().count();
    println!(
        "  {}{}  {}  = {}",
        st.paint(t.w_total, Color::Bold),
        " ".repeat(pad_n),
        " ".repeat(fw),
        st.paint(&format!("{:>9}", st.gib(e.total_bytes)), Color::Bold)
    );
    println!();

    println!("{}", st.paint(t.this_machine, Color::Bold));
    let budget_row = |name: &str, total: u64, reserve: u64, budget: u64| {
        format!(
            "  {name}: {} − {} {} = {}",
            st.gib(total),
            st.gib(reserve),
            t.w_reserve,
            st.gib(budget)
        )
    };
    if b.gpu_budget > 0 {
        println!(
            "{}",
            budget_row(t.w_gpu_budget, b.gpu_total, b.gpu_reserve, b.gpu_budget)
        );
    } else {
        println!("  {}: {}", t.w_gpu_budget, t.w_none);
    }
    let mut ram_row = budget_row(t.w_ram_budget, b.ram_total, b.ram_reserve, b.ram_budget);
    if let Some(a) = b.ram_available {
        ram_row = format!("{ram_row} ({})", fill(t.w_free_now, &[&st.gib(a)]));
    }
    println!("{ram_row}");
    let conclusion = match e.verdict {
        Verdict::Gpu => fill(t.c_gpu, &[&st.gib(e.total_bytes), &st.gib(b.gpu_budget)]),
        Verdict::Partial => fill(
            t.c_partial,
            &[&st.percent(e.gpu_share), &st.gib(e.ram_bytes)],
        ),
        Verdict::Cpu => fill(t.c_cpu, &[&st.gib(e.total_bytes), &st.gib(b.ram_budget)]),
        Verdict::TooLarge => {
            let most = if b.unified {
                b.ram_budget
            } else {
                b.ram_budget + b.gpu_budget
            };
            fill(t.c_too_large, &[&st.gib(e.total_bytes), &st.gib(most)])
        }
    };
    let (_, color) = st.verdict(e.verdict, e.gpu_share);
    println!("{}", st.paint(&conclusion, color));
    if let Some(tight) = e.tight {
        println!(
            "{}",
            st.paint(&st.tight_text(tight, b.ram_available), Color::Yellow)
        );
    }
    println!();

    println!("{}", st.paint(t.all_quants, Color::Bold));
    let mut table = Table::new(&[
        t.col_quant,
        t.col_bits,
        t.col_quality,
        t.col_weights,
        t.col_kv,
        t.col_total,
        t.col_runs,
        "",
    ])
    .align_right(1)
    .align_right(3)
    .align_right(4)
    .align_right(5);
    for x in &fit.estimates {
        let (v, c) = st.estimate_verdict(x);
        let mark = if fit.best.as_ref().is_some_and(|b| b.quant == x.quant) {
            format!("← {}", t.recommended)
        } else {
            String::new()
        };
        table.row(vec![
            (x.quant.clone(), Color::Plain),
            (st.num(x.bits, 2), Color::Plain),
            (st.quality(&x.quality), Color::Dim),
            (st.gib(x.weights_bytes), Color::Plain),
            (st.gib(x.kv_bytes), Color::Plain),
            (st.gib(x.total_bytes), Color::Plain),
            (v, c),
            (mark, Color::Accent),
        ]);
    }
    print!("{}", table.render(st));
    println!();
    println!(
        "{}",
        wrap(&fill(t.w_bandwidth, &[&st.gib(e.bytes_per_token)]), 96, "")
    );
    Ok(())
}

// ---------------------------------------------------------------- bench

fn bench_error(st: &Style, e: BenchError, tried: &str) -> AppError {
    let t = st.t();
    match e {
        BenchError::Https => AppError::new(2, t.b_https),
        BenchError::Unreachable { url, detail } => {
            AppError::new(1, fill(t.b_unreachable, &[&url, &detail]))
        }
        BenchError::NoServer => {
            AppError::new(1, fill(t.b_no_server, &[&tried])).hint(t.b_no_server_hint)
        }
        BenchError::NotRecognized { url } => AppError::new(1, fill(t.b_not_recognized, &[&url])),
        BenchError::Http { status, message } => {
            AppError::new(1, fill(t.b_http, &[&status, &message]))
        }
        BenchError::NoModels => AppError::new(1, t.b_no_models),
        BenchError::PickModel { available } => {
            AppError::new(2, t.b_pick).hint(fill(t.b_available, &[&available.join(", ")]))
        }
        BenchError::ModelNotFound { model, available } => {
            let mut err = AppError::new(1, fill(t.b_not_found, &[&model]));
            if !available.is_empty() {
                err = err.hint(fill(t.b_available, &[&available.join(", ")]));
            }
            err.hint(fill(t.b_pull_hint, &[&model]))
        }
        BenchError::Protocol(s) => AppError::new(1, fill(t.b_protocol, &[&s])),
        BenchError::NoTokens => AppError::new(1, t.b_no_tokens),
    }
}

fn cmd_bench(a: BenchArgs, g: &Global, st: &Style) -> Res<()> {
    let t = st.t();
    let api = match a.api.as_deref() {
        Some(s) => Some(bench::Api::parse(s).ok_or_else(|| {
            AppError::new(2, format!("--api must be ollama or openai, not {s:?}"))
        })?),
        None => None,
    };
    if a.max_tokens == 0 || a.max_tokens > 100_000 {
        return Err(AppError::new(
            2,
            "--max-tokens must be between 1 and 100000",
        ));
    }
    if a.runs == 0 || a.runs > 100 {
        return Err(AppError::new(2, "--runs must be between 1 and 100"));
    }
    let cfg = bench::Config {
        url: a.url.clone(),
        api,
        model: a.model.clone(),
        prompt: a
            .prompt
            .clone()
            .unwrap_or_else(|| bench::DEFAULT_PROMPT.to_string()),
        max_tokens: a.max_tokens,
        runs: a.runs,
        warmup: !a.no_warmup,
        timeout: Duration::from_secs(a.timeout.max(1)),
        api_key: a.api_key.clone(),
    };
    let tried = match &a.url {
        Some(u) => u.clone(),
        None => bench::DEFAULT_URLS
            .iter()
            .map(|(u, _)| *u)
            .collect::<Vec<_>>()
            .join(", "),
    };
    let json = g.json;
    // Progress goes to stderr with --json, so stdout stays valid JSON.
    let say = |s: String| {
        if json {
            eprintln!("{s}");
        } else {
            println!("{s}");
        }
    };
    let tok_s = |v: f64| fill(t.tok_s, &[&st.num(v, 1)]);
    let report = bench::run(&cfg, |ev| match ev {
        Event::Connected { url, api, model } => {
            say(st.paint(
                &fill(t.b_connected, &[&model, &url, &api.label()]),
                Color::Accent,
            ));
        }
        Event::WarmupDone(r) => {
            let line = match r.load_ms {
                Some(ms) => fill(t.b_warmup_load, &[&st.duration_ms(ms)]),
                None => t.b_warmup.to_string(),
            };
            say(st.paint(&format!("  {line}"), Color::Dim));
        }
        Event::RunDone { index, result } => {
            say(format!(
                "  {}",
                fill(
                    t.b_run,
                    &[
                        &index,
                        &tok_s(result.gen_tps),
                        &st.duration_ms(result.ttft_ms),
                        &result.completion_tokens
                    ]
                )
            ));
        }
    })
    .map_err(|e| bench_error(st, e, &tried))?;

    if json {
        return print_json(&report);
    }
    println!();
    println!(
        "{}",
        st.paint(&fill(t.b_result, &[&report.runs.len()]), Color::Bold)
    );
    let mut rows = vec![
        (t.b_gen, tok_s(report.median_gen_tps)),
        (t.b_ttft, st.duration_ms(report.median_ttft_ms)),
    ];
    if let Some(p) = report.median_prompt_tps {
        rows.push((t.b_prompt, tok_s(p)));
    }
    let w = rows.iter().map(|r| r.0.chars().count()).max().unwrap_or(0);
    for (k, v) in rows {
        let pad = w - k.chars().count();
        println!("  {k}{}  {}", " ".repeat(pad), st.paint(&v, Color::Bold));
    }
    println!();
    let tokens_server = report
        .runs
        .iter()
        .all(|r| r.token_source == TokenSource::Server);
    let rate_server = report
        .runs
        .iter()
        .all(|r| r.gen_tps_source == RateSource::Server);
    let src = match (tokens_server, rate_server) {
        (_, true) => t.b_src_server,
        (true, false) => t.b_src_stream,
        (false, false) => t.b_src_chunks,
    };
    println!("{}", st.paint(src, Color::Dim));
    println!(
        "{}",
        st.paint(&fill(t.b_ttft_note, &[&report.prompt_chars]), Color::Dim)
    );
    Ok(())
}

// ---------------------------------------------------------------- catalog

fn cmd_catalog(action: CatalogCmd, g: &Global, st: &Style) -> Res<()> {
    let t = st.t();
    match action {
        CatalogCmd::Path => {
            let p = catalog::user_catalog_path();
            if g.json {
                return print_json(&json!({
                    "path": p,
                    "exists": p.as_ref().is_some_and(|p| p.is_file()),
                }));
            }
            match p {
                Some(p) if p.is_file() => println!("{}", fill(t.cat_exists, &[&p.display()])),
                Some(p) => println!("{}", fill(t.cat_missing, &[&p.display()])),
                None => return Err(AppError::new(1, t.cat_no_path)),
            }
            Ok(())
        }
        CatalogCmd::Dump => {
            print!("{}", catalog::BUILTIN);
            Ok(())
        }
        CatalogCmd::Check { file } => {
            let c = Catalog::builtin()
                .merge_file(&file)
                .map_err(|e| AppError::new(2, format!("invalid catalog {e}")))?;
            if g.json {
                return print_json(&json!({
                    "ok": true,
                    "models": c.models.len(),
                    "quants": c.quants.len(),
                }));
            }
            println!("{}", fill(t.cat_ok, &[&c.models.len(), &c.quants.len()]));
            Ok(())
        }
    }
}
