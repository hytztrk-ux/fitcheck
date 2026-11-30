//! Runs the real `fitcheck` binary. `--ram` and `--vram` make the output
//! independent of the machine the tests run on.

use std::path::Path;
use std::process::{Command, Output};

/// A command with a clean environment: no user catalog, English, no colors.
fn fitcheck(home: &Path) -> Command {
    let mut c = Command::new(env!("CARGO_BIN_EXE_fitcheck"));
    c.env("NO_COLOR", "1")
        .env("FITCHECK_LANG", "en")
        .env_remove("FITCHECK_CATALOG")
        .env_remove("FITCHECK_NVIDIA_SMI")
        .env("HOME", home)
        .env("XDG_CONFIG_HOME", home.join(".config"))
        .env("APPDATA", home.join("AppData"));
    c
}

fn run(home: &Path, args: &[&str]) -> Output {
    fitcheck(home).args(args).output().unwrap()
}

fn stdout(o: &Output) -> String {
    String::from_utf8_lossy(&o.stdout).into_owned()
}

fn stderr(o: &Output) -> String {
    String::from_utf8_lossy(&o.stderr).into_owned()
}

fn json(o: &Output) -> serde_json::Value {
    assert!(o.status.success(), "{o:?}");
    serde_json::from_slice(&o.stdout).unwrap_or_else(|e| panic!("{e}: {}", stdout(o)))
}

#[test]
fn summary_for_a_machine_without_gpu() {
    let home = tempfile::tempdir().unwrap();
    let o = run(home.path(), &["--ram", "16", "--vram", "0"]);
    assert!(o.status.success(), "{o:?}");
    let s = stdout(&o);
    assert!(s.contains("RAM   16.0 GiB (given with --ram)"), "{s}");
    assert!(
        s.contains("Usable for a model: 14.0 GiB of RAM (no GPU in use). Context: 8192 tokens."),
        "{s}"
    );
    assert!(s.contains("Recommended for this machine"));
    assert!(s.contains("CPU only"));
    assert!(!s.contains("partial"));
    assert!(s.contains("fitcheck bench --model"));
}

#[test]
fn summary_for_a_machine_with_gpu() {
    let home = tempfile::tempdir().unwrap();
    let o = run(home.path(), &["--ram", "32", "--vram", "12"]);
    let s = stdout(&o);
    assert!(s.contains("GPU   12.0 GiB (given with --vram)"), "{s}");
    assert!(
        s.contains("Llama 3.1 8B Instruct         Q8_0    9.89 GiB  GPU"),
        "{s}"
    );
    assert!(s.contains("llama3.1:8b"));
}

#[test]
fn summary_json() {
    let home = tempfile::tempdir().unwrap();
    let v = json(&run(
        home.path(),
        &["--ram", "32", "--vram", "12", "--json"],
    ));
    let counts = &v["counts"];
    assert_eq!(
        counts["models"].as_u64().unwrap(),
        counts["run"].as_u64().unwrap() + counts["too_large"].as_u64().unwrap()
    );
    let rec = v["recommended"].as_array().unwrap();
    assert!(!rec.is_empty());
    for m in rec {
        assert_ne!(m["verdict"], "too_large");
        assert!(m["best"]["total_bytes"].as_u64().unwrap() > 0);
    }
    assert_eq!(v["budget"]["gpu_budget"].as_u64().unwrap(), 23 << 29);
    assert_eq!(v["settings"]["ctx"], 8192);
}

#[test]
fn nothing_fits_on_a_tiny_machine() {
    let home = tempfile::tempdir().unwrap();
    let o = run(home.path(), &["--ram", "1", "--vram", "0"]);
    assert!(o.status.success());
    assert!(stdout(&o).contains("None of the"), "{}", stdout(&o));
}

#[test]
fn turkish_output() {
    let home = tempfile::tempdir().unwrap();
    let o = run(home.path(), &["--ram", "16", "--vram", "8", "--lang", "tr"]);
    let s = stdout(&o);
    assert!(s.contains("Bu makine için öneriler"), "{s}");
    assert!(s.contains("16,0 GiB (--ram ile verildi)"), "{s}");
    assert!(s.contains("ÇALIŞTIĞI YER"));

    // From the environment, too.
    let o = fitcheck(home.path())
        .env_remove("FITCHECK_LANG")
        .env_remove("LC_ALL")
        .env_remove("LC_MESSAGES")
        .env("LANG", "tr_TR.UTF-8")
        .args(["hw", "--ram", "8"])
        .output()
        .unwrap();
    assert!(stdout(&o).contains("Sistem"), "{}", stdout(&o));
}

#[test]
fn list_with_filters() {
    let home = tempfile::tempdir().unwrap();
    let v = json(&run(
        home.path(),
        &[
            "list", "--family", "gemma", "--ram", "16", "--vram", "0", "--json",
        ],
    ));
    let models = v["models"].as_array().unwrap();
    assert!(models.len() >= 4);
    assert!(models.iter().all(|m| m["family"] == "gemma"));

    let v = json(&run(
        home.path(),
        &[
            "list", "--tag", "code", "--fits", "--ram", "16", "--vram", "0", "--json",
        ],
    ));
    let models = v["models"].as_array().unwrap();
    assert!(!models.is_empty());
    for m in models {
        assert!(m["tags"].as_array().unwrap().iter().any(|t| t == "code"));
        assert_ne!(m["verdict"], "too_large");
    }

    let v = json(&run(
        home.path(),
        &[
            "list",
            "--verdict",
            "too-large",
            "--ram",
            "8",
            "--vram",
            "0",
            "--json",
        ],
    ));
    assert!(v["models"]
        .as_array()
        .unwrap()
        .iter()
        .all(|m| m["verdict"] == "too_large"));

    let v = json(&run(
        home.path(),
        &[
            "list",
            "qwen3",
            "--quant",
            "q8_0",
            "--max-params",
            "5",
            "--sort",
            "size",
            "--ram",
            "8",
            "--json",
        ],
    ));
    let models = v["models"].as_array().unwrap();
    let ids: Vec<&str> = models.iter().map(|m| m["id"].as_str().unwrap()).collect();
    assert_eq!(ids, ["qwen3-0.6b", "qwen3-1.7b", "qwen3-4b"]);
    assert!(models.iter().all(|m| m["estimates"][0]["quant"] == "Q8_0"));

    let o = run(home.path(), &["list", "--family", "nothing", "--ram", "8"]);
    assert!(o.status.success());
    assert!(stdout(&o).contains("No model matches"));
}

#[test]
fn list_table_marks_too_large_models() {
    let home = tempfile::tempdir().unwrap();
    let o = run(
        home.path(),
        &["list", "llama3.1", "--ram", "16", "--vram", "0"],
    );
    let s = stdout(&o);
    assert!(s.contains("llama3.1-405b"), "{s}");
    let line = s.lines().find(|l| l.starts_with("llama3.1-405b")).unwrap();
    assert!(line.contains("too large"), "{line}");
    assert!(s.contains("3 of 50 models shown."), "{s}");
}

#[test]
fn why_shows_the_arithmetic() {
    let home = tempfile::tempdir().unwrap();
    let o = run(
        home.path(),
        &["why", "llama3.1:8b", "--ram", "16", "--vram", "8"],
    );
    assert!(o.status.success(), "{o:?}");
    let s = stdout(&o);
    assert!(s.contains("Llama 3.1 8B Instruct (llama3.1-8b)"));
    assert!(s.contains("8.03 × 10⁹ × 4.85 / 8"), "{s}");
    assert!(
        s.contains("32 layers × 2048 values × 8192 tokens × 2 bytes  =  1.00 GiB"),
        "{s}"
    );
    assert!(
        s.contains("GPU budget: 8.00 GiB − 0.50 GiB reserve = 7.50 GiB"),
        "{s}"
    );
    assert!(s.contains("→ Runs on the GPU"), "{s}");
    assert!(s.contains("← recommended"));

    let v = json(&run(
        home.path(),
        &[
            "why",
            "llama3.1-8b",
            "--quant",
            "F16",
            "--ram",
            "16",
            "--vram",
            "8",
            "--json",
        ],
    ));
    assert_eq!(v["focus"]["quant"], "F16");
    assert_eq!(v["focus"]["verdict"], "partial");
    assert_eq!(v["recommended_quant"], "Q4_K_M");
    assert_eq!(v["model"]["layers"], 32);
}

#[test]
fn why_errors() {
    let home = tempfile::tempdir().unwrap();
    let o = run(home.path(), &["why", "llama3-8b", "--ram", "16"]);
    assert_eq!(o.status.code(), Some(1));
    let e = stderr(&o);
    assert!(e.contains("no model \"llama3-8b\" in the catalog"), "{e}");
    assert!(e.contains("did you mean: llama3.1-8b"), "{e}");

    let o = run(
        home.path(),
        &["why", "llama3.1-8b", "--quant", "Q9", "--ram", "16"],
    );
    assert_eq!(o.status.code(), Some(2));
    assert!(stderr(&o).contains("unknown quantization"));

    let o = run(
        home.path(),
        &["why", "gpt-oss-20b", "--quant", "Q4_K_M", "--ram", "16"],
    );
    assert_eq!(o.status.code(), Some(2));
    assert!(stderr(&o).contains("MXFP4, Q8_0, F16"), "{}", stderr(&o));
}

#[test]
fn context_option_and_cap() {
    let home = tempfile::tempdir().unwrap();
    let v = json(&run(
        home.path(),
        &["why", "phi4-14b", "--ctx", "65536", "--ram", "64", "--json"],
    ));
    // Phi-4 supports 16k tokens.
    assert_eq!(v["focus"]["ctx"], 16384);
    let o = run(
        home.path(),
        &["why", "phi4-14b", "--ctx", "65536", "--ram", "64"],
    );
    assert!(stdout(&o).contains("supports at most 16384 tokens"));
}

#[test]
fn hw_report() {
    let home = tempfile::tempdir().unwrap();
    let o = run(home.path(), &["hw"]);
    assert!(o.status.success(), "{o:?}");
    let s = stdout(&o);
    assert!(s.contains("System"));
    assert!(s.contains("Not detected, or worth knowing"));

    let v = json(&run(
        home.path(),
        &["hw", "--json", "--ram", "24", "--unified"],
    ));
    assert_eq!(v["hardware"]["ram"]["total_bytes"], 24u64 << 30);
    assert_eq!(v["hardware"]["gpus"][0]["kind"], "unified");
    assert_eq!(v["budget"]["unified"], true);
    assert_eq!(v["budget"]["gpu_budget"], 16u64 << 30);
    for n in v["hardware"]["notes"].as_array().unwrap() {
        assert!(n["code"].is_string() && n["message"].is_string());
    }
}

#[cfg(target_os = "linux")]
#[test]
fn hw_uses_nvidia_smi_output() {
    use std::os::unix::fs::PermissionsExt;
    let home = tempfile::tempdir().unwrap();
    let script = home.path().join("fake-nvidia-smi");
    std::fs::write(
        &script,
        "#!/bin/sh\necho '0, NVIDIA GeForce RTX 3090, 24576, 512, 550.54.14'\n",
    )
    .unwrap();
    std::fs::set_permissions(&script, std::fs::Permissions::from_mode(0o755)).unwrap();
    let o = fitcheck(home.path())
        .env("FITCHECK_NVIDIA_SMI", &script)
        .args(["hw", "--json"])
        .output()
        .unwrap();
    let v = json(&o);
    let gpu = &v["hardware"]["gpus"][0];
    assert_eq!(gpu["name"], "NVIDIA GeForce RTX 3090");
    assert_eq!(gpu["vram_bytes"], 24u64 << 30);
    assert_eq!(gpu["usable"], true);
    assert_eq!(v["budget"]["gpu_budget"], (24u64 << 30) - (1u64 << 29));

    // nvidia-smi that fails: a note, not a crash.
    std::fs::write(&script, "#!/bin/sh\necho 'NVIDIA-SMI has failed because it could not communicate with the driver' >&2\nexit 9\n").unwrap();
    let o = fitcheck(home.path())
        .env("FITCHECK_NVIDIA_SMI", &script)
        .args(["hw", "--json"])
        .output()
        .unwrap();
    let v = json(&o);
    let notes = v["hardware"]["notes"].as_array().unwrap();
    assert!(
        notes.iter().any(|n| n["code"] == "nvidia_smi_failed"
            && n["message"]
                .as_str()
                .unwrap()
                .contains("could not communicate")),
        "{notes:?}"
    );
}

#[test]
fn custom_catalog_file_is_merged() {
    let home = tempfile::tempdir().unwrap();
    let file = home.path().join("mine.toml");
    std::fs::write(
        &file,
        r#"
[[model]]
id = "my-model-7b"
name = "My Model 7B"
family = "custom"
params_b = 7.0
context = 32768
layers = 32
kv_heads = 8
head_dim = 128
tags = ["chat"]
"#,
    )
    .unwrap();
    let f = file.to_str().unwrap();
    let v = json(&run(
        home.path(),
        &[
            "list",
            "--catalog",
            f,
            "--family",
            "custom",
            "--ram",
            "16",
            "--json",
        ],
    ));
    assert_eq!(v["models"][0]["id"], "my-model-7b");

    // The same file as the user catalog is picked up automatically...
    let user = if cfg!(windows) {
        home.path().join("AppData").join("fitcheck")
    } else if cfg!(target_os = "macos") {
        home.path()
            .join("Library")
            .join("Application Support")
            .join("fitcheck")
    } else {
        home.path().join(".config").join("fitcheck")
    };
    std::fs::create_dir_all(&user).unwrap();
    std::fs::copy(&file, user.join("catalog.toml")).unwrap();
    let o = run(home.path(), &["why", "my-model-7b", "--ram", "16"]);
    assert!(o.status.success(), "{o:?}");
    let o = run(home.path(), &["catalog", "path"]);
    assert!(stdout(&o).contains("exists"), "{}", stdout(&o));
    // ...unless --builtin-only is given.
    let o = run(
        home.path(),
        &["why", "my-model-7b", "--ram", "16", "--builtin-only"],
    );
    assert_eq!(o.status.code(), Some(1));
}

#[test]
fn invalid_catalog_is_rejected_with_every_problem() {
    let home = tempfile::tempdir().unwrap();
    let file = home.path().join("bad.toml");
    std::fs::write(
        &file,
        "[[model]]\nid = \"x\"\nname = \"X\"\nfamily = \"f\"\nparams_b = 0\ncontext = 4096\nlayers = 0\n",
    )
    .unwrap();
    let f = file.to_str().unwrap();
    let o = run(home.path(), &["--catalog", f, "--ram", "8"]);
    assert_eq!(o.status.code(), Some(2));
    let e = stderr(&o);
    assert!(e.contains("params_b = 0"), "{e}");
    assert!(e.contains("layers = 0"), "{e}");
    assert!(e.contains("needs kv_heads"), "{e}");

    let o = run(home.path(), &["catalog", "check", f]);
    assert_eq!(o.status.code(), Some(2));

    let o = run(
        home.path(),
        &[
            "catalog",
            "check",
            home.path().join("missing.toml").to_str().unwrap(),
        ],
    );
    assert_eq!(o.status.code(), Some(2));
}

#[test]
fn catalog_dump_is_a_valid_catalog() {
    let home = tempfile::tempdir().unwrap();
    let o = run(home.path(), &["catalog", "dump"]);
    assert!(o.status.success());
    let file = home.path().join("dump.toml");
    std::fs::write(&file, &o.stdout).unwrap();
    let o = run(home.path(), &["catalog", "check", file.to_str().unwrap()]);
    assert!(o.status.success(), "{o:?}");
    assert!(
        stdout(&o).contains("Catalog OK: 50 models, 9 quantization levels."),
        "{}",
        stdout(&o)
    );
}

#[test]
fn usage_errors_exit_with_2() {
    let home = tempfile::tempdir().unwrap();
    for args in [
        &["--ctx", "10"][..],
        &["--lang", "de"],
        &["--ram", "-4"],
        &["--vram", "abc"],
        &["--kv-cache", "q2"],
        &["list", "--verdict", "maybe", "--ram", "8"],
        &["list", "--sort", "random", "--ram", "8"],
        &["no-such-command"],
    ] {
        let o = run(home.path(), args);
        assert_eq!(o.status.code(), Some(2), "{args:?}: {o:?}");
    }
}

#[test]
fn help_and_version() {
    let home = tempfile::tempdir().unwrap();
    for args in [
        &["--help"][..],
        &["list", "--help"],
        &["why", "--help"],
        &["hw", "--help"],
        &["bench", "--help"],
        &["catalog", "--help"],
        &["catalog", "check", "--help"],
    ] {
        let o = run(home.path(), args);
        assert!(o.status.success(), "{args:?}");
        assert!(stdout(&o).contains("Usage:"), "{args:?}");
    }
    assert!(stdout(&run(home.path(), &["--help"])).contains("Exit codes:"));
    let o = run(home.path(), &["--version"]);
    assert_eq!(
        stdout(&o).trim(),
        format!("fitcheck {}", env!("CARGO_PKG_VERSION"))
    );
}
