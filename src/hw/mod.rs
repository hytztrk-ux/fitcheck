//! Hardware detection: memory, CPU and GPUs.
//!
//! Detection never fails as a whole. Whatever cannot be found is left empty
//! and explained in [`Hardware::notes`], so the caller can tell the user and
//! suggest `--ram` / `--vram`.

pub mod cmd;
mod linux;
mod macos;
pub mod parse;
mod windows;

use serde::Serialize;
use std::time::Duration;

pub const GIB: f64 = 1024.0 * 1024.0 * 1024.0;

/// GPUs with less dedicated memory than this are treated as integrated
/// graphics that share system RAM, and are not used for the estimate.
pub const MIN_USABLE_VRAM: u64 = 2 * 1024 * 1024 * 1024;

pub(crate) const CMD_TIMEOUT: Duration = Duration::from_secs(8);

#[derive(Debug, Clone, Default, Serialize)]
pub struct Hardware {
    pub os: String,
    pub arch: String,
    pub ram: Option<Ram>,
    pub cpu: Cpu,
    pub gpus: Vec<Gpu>,
    pub notes: Vec<Note>,
}

#[derive(Debug, Clone, Default, Serialize, PartialEq)]
pub struct Ram {
    pub total_bytes: u64,
    /// Memory the OS considers available right now, if known.
    pub available_bytes: Option<u64>,
    /// A container (cgroup) limit lower than the physical RAM, if any.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub limit_bytes: Option<u64>,
    /// Set when the value comes from `--ram`.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub overridden: bool,
}

impl Ram {
    /// Total RAM, or the container limit if that is lower.
    pub fn effective_total(&self) -> u64 {
        match self.limit_bytes {
            Some(l) if l < self.total_bytes => l,
            _ => self.total_bytes,
        }
    }
}

#[derive(Debug, Clone, Default, Serialize, PartialEq)]
pub struct Cpu {
    pub model: Option<String>,
    pub physical_cores: Option<u32>,
    pub logical_cores: u32,
    /// SIMD features that matter for CPU inference and were found.
    pub features: Vec<String>,
}

#[derive(Debug, Clone, Copy, Serialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum Vendor {
    Nvidia,
    Amd,
    Intel,
    Apple,
    Other,
}

impl Vendor {
    pub fn from_pci_id(id: u32) -> Vendor {
        match id {
            0x10de => Vendor::Nvidia,
            0x1002 | 0x1022 => Vendor::Amd,
            0x8086 => Vendor::Intel,
            0x106b => Vendor::Apple,
            _ => Vendor::Other,
        }
    }

    pub fn from_name(name: &str) -> Vendor {
        let n = name.to_ascii_lowercase();
        if n.contains("nvidia") || n.contains("geforce") || n.contains("quadro") {
            Vendor::Nvidia
        } else if n.contains("amd") || n.contains("radeon") || n.contains("ati ") {
            Vendor::Amd
        } else if n.contains("intel") {
            Vendor::Intel
        } else if n.starts_with("apple") {
            Vendor::Apple
        } else {
            Vendor::Other
        }
    }
}

#[derive(Debug, Clone, Copy, Serialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum GpuKind {
    /// Own video memory.
    Discrete,
    /// Shares system RAM, too little dedicated memory to be useful.
    Integrated,
    /// Apple Silicon: CPU and GPU share one memory pool.
    Unified,
}

#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct Gpu {
    pub name: String,
    pub vendor: Vendor,
    pub kind: GpuKind,
    /// Dedicated video memory. For unified memory: the share of RAM the GPU
    /// may use.
    pub vram_bytes: Option<u64>,
    pub vram_used_bytes: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub driver: Option<String>,
    /// Whether the estimate uses this GPU.
    pub usable: bool,
    /// Where the information came from.
    pub source: String,
}

impl Gpu {
    /// Fills in `kind` and `usable` from vendor and memory size.
    pub fn classify(mut self) -> Gpu {
        if self.kind != GpuKind::Unified {
            let big = self.vram_bytes.is_some_and(|v| v >= MIN_USABLE_VRAM);
            self.kind = if big || (self.vram_bytes.is_none() && self.vendor == Vendor::Nvidia) {
                GpuKind::Discrete
            } else {
                GpuKind::Integrated
            };
            self.usable = big;
        } else {
            self.usable = self.vram_bytes.is_some();
        }
        self
    }
}

/// Something detection could not do, or that the user should know.
#[derive(Debug, Clone, Serialize, PartialEq)]
#[serde(tag = "code", rename_all = "snake_case")]
pub enum Note {
    RamUnknown,
    AvailableRamUnknown,
    ContainerLimit { limit_bytes: u64 },
    CpuModelUnknown,
    PhysicalCoresUnknown,
    NvidiaSmiFailed { error: String },
    VramUnknown { gpu: String },
    NoGpuFound,
    GpuDetectionLimited { os: String },
    IntegratedOnly { gpu: String },
    UnsupportedGpu { gpu: String },
    AppleGpuLimit { limit_bytes: u64, from_sysctl: bool },
    NoAvx2,
    MultiGpu { count: usize },
}

/// Detects the hardware of this machine.
pub fn detect() -> Hardware {
    let mut hw = Hardware {
        os: std::env::consts::OS.to_string(),
        arch: std::env::consts::ARCH.to_string(),
        ..Hardware::default()
    };
    hw.cpu.logical_cores = std::thread::available_parallelism()
        .map(|n| n.get() as u32)
        .unwrap_or(1);
    hw.cpu.features = cpu_features();

    if cfg!(target_os = "linux") || cfg!(target_os = "android") {
        linux::detect(&mut hw);
    } else if cfg!(target_os = "macos") {
        macos::detect(&mut hw);
    } else if cfg!(windows) {
        windows::detect(&mut hw);
    } else {
        hw.notes
            .push(Note::GpuDetectionLimited { os: hw.os.clone() });
        if let Ok(gpus) = nvidia_smi() {
            hw.gpus = gpus;
        }
    }

    finish_notes(&mut hw);
    hw
}

/// Notes that depend on the complete picture.
pub(crate) fn finish_notes(hw: &mut Hardware) {
    if hw.ram.is_none() {
        hw.notes.push(Note::RamUnknown);
    } else if hw.ram.as_ref().is_some_and(|r| r.available_bytes.is_none()) {
        hw.notes.push(Note::AvailableRamUnknown);
    }
    if hw.cpu.model.is_none() {
        hw.notes.push(Note::CpuModelUnknown);
    }
    if hw.cpu.physical_cores.is_none() {
        hw.notes.push(Note::PhysicalCoresUnknown);
    }
    if hw.arch == "x86_64" && !hw.cpu.features.iter().any(|f| f == "avx2") {
        hw.notes.push(Note::NoAvx2);
    }
    for g in &hw.gpus {
        if g.vram_bytes.is_none() && g.kind != GpuKind::Integrated {
            hw.notes.push(Note::VramUnknown {
                gpu: g.name.clone(),
            });
        }
    }
    let usable = hw.gpus.iter().filter(|g| g.usable).count();
    if usable > 1 {
        hw.notes.push(Note::MultiGpu { count: usable });
    }
    if usable == 0 {
        if let Some(g) = hw.gpus.iter().find(|g| g.kind == GpuKind::Integrated) {
            hw.notes.push(Note::IntegratedOnly {
                gpu: g.name.clone(),
            });
        } else if hw.gpus.is_empty() {
            hw.notes.push(Note::NoGpuFound);
        }
    }
}

/// Runs nvidia-smi. `FITCHECK_NVIDIA_SMI` can point to a different binary.
pub(crate) fn nvidia_smi() -> Result<Vec<Gpu>, cmd::CmdError> {
    let program = std::env::var("FITCHECK_NVIDIA_SMI").unwrap_or_else(|_| "nvidia-smi".into());
    let out = cmd::run(
        &program,
        &[
            "--query-gpu=index,name,memory.total,memory.used,driver_version",
            "--format=csv,noheader,nounits",
        ],
        CMD_TIMEOUT,
    )?;
    Ok(parse::nvidia_smi(&out))
}

/// Shared NVIDIA step for Linux and Windows: returns the GPUs and records a
/// note if nvidia-smi exists but fails.
pub(crate) fn detect_nvidia(hw: &mut Hardware) -> Vec<Gpu> {
    match nvidia_smi() {
        Ok(g) => g,
        Err(cmd::CmdError::NotFound) => Vec::new(),
        Err(e) => {
            hw.notes.push(Note::NvidiaSmiFailed {
                error: e.to_string(),
            });
            Vec::new()
        }
    }
}

/// SIMD features relevant to llama.cpp-style CPU inference.
pub fn cpu_features() -> Vec<String> {
    #[allow(unused_mut)]
    let mut f: Vec<&str> = Vec::new();
    #[cfg(target_arch = "x86_64")]
    {
        macro_rules! check {
            ($($name:tt),*) => { $( if std::is_x86_feature_detected!($name) { f.push($name); } )* };
        }
        check!(
            "sse4.2",
            "avx",
            "avx2",
            "fma",
            "f16c",
            "avx512f",
            "avx512bw",
            "avx512vnni"
        );
    }
    #[cfg(target_arch = "aarch64")]
    {
        macro_rules! check {
            ($($name:tt),*) => { $( if std::arch::is_aarch64_feature_detected!($name) { f.push($name); } )* };
        }
        check!("neon", "fp16", "dotprod", "i8mm", "sve");
    }
    f.into_iter().map(String::from).collect()
}

/// What-if values given on the command line.
#[derive(Debug, Clone, Copy, Default)]
pub struct Overrides {
    /// Total RAM in GiB.
    pub ram_gib: Option<f64>,
    /// Video memory in GiB; 0 means "no GPU".
    pub vram_gib: Option<f64>,
    /// Treat the machine as unified memory (Apple Silicon). With
    /// `vram_gib`, that is the GPU share; without it, the macOS default.
    pub unified: bool,
}

impl Overrides {
    pub fn is_empty(&self) -> bool {
        self.ram_gib.is_none() && self.vram_gib.is_none() && !self.unified
    }
}

/// Applies `--ram`, `--vram` and `--unified` to detected (or empty) hardware.
pub fn apply_overrides(hw: &mut Hardware, o: &Overrides) {
    if let Some(r) = o.ram_gib {
        hw.ram = Some(Ram {
            total_bytes: (r * GIB) as u64,
            available_bytes: None,
            limit_bytes: None,
            overridden: true,
        });
        hw.notes.retain(|n| {
            !matches!(
                n,
                Note::RamUnknown | Note::AvailableRamUnknown | Note::ContainerLimit { .. }
            )
        });
    }
    if o.unified {
        let total = hw.ram.as_ref().map(|r| r.total_bytes).unwrap_or(0);
        let limit = match o.vram_gib {
            Some(v) => (v * GIB) as u64,
            None => parse::apple_default_gpu_limit(total),
        };
        hw.gpus = vec![Gpu {
            name: "unified memory (--unified)".into(),
            vendor: Vendor::Apple,
            kind: GpuKind::Unified,
            vram_bytes: Some(limit),
            vram_used_bytes: None,
            driver: None,
            usable: true,
            source: "override".into(),
        }];
    } else if let Some(v) = o.vram_gib {
        hw.gpus = if v > 0.0 {
            vec![Gpu {
                name: format!("GPU with {v} GiB (--vram)"),
                vendor: Vendor::Other,
                kind: GpuKind::Discrete,
                vram_bytes: Some((v * GIB) as u64),
                vram_used_bytes: None,
                driver: None,
                usable: true,
                source: "override".into(),
            }]
        } else {
            Vec::new()
        };
    }
    if o.unified || o.vram_gib.is_some() {
        hw.notes.retain(|n| {
            !matches!(
                n,
                Note::NvidiaSmiFailed { .. }
                    | Note::VramUnknown { .. }
                    | Note::NoGpuFound
                    | Note::IntegratedOnly { .. }
                    | Note::UnsupportedGpu { .. }
                    | Note::AppleGpuLimit { .. }
                    | Note::MultiGpu { .. }
                    | Note::GpuDetectionLimited { .. }
            )
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn gpu(vendor: Vendor, vram: Option<u64>) -> Gpu {
        Gpu {
            name: "x".into(),
            vendor,
            kind: GpuKind::Discrete,
            vram_bytes: vram,
            vram_used_bytes: None,
            driver: None,
            usable: false,
            source: "test".into(),
        }
        .classify()
    }

    #[test]
    fn classify_by_memory() {
        let g = 1024 * 1024 * 1024;
        assert!(gpu(Vendor::Nvidia, Some(8 * g)).usable);
        let igpu = gpu(Vendor::Amd, Some(g / 2));
        assert!(!igpu.usable);
        assert_eq!(igpu.kind, GpuKind::Integrated);
        let unknown = gpu(Vendor::Nvidia, None);
        assert_eq!(unknown.kind, GpuKind::Discrete);
        assert!(!unknown.usable);
        assert_eq!(gpu(Vendor::Intel, None).kind, GpuKind::Integrated);
    }

    #[test]
    fn overrides_replace_detected_values() {
        let mut hw = Hardware {
            ram: None,
            gpus: vec![gpu(Vendor::Nvidia, None)],
            notes: vec![Note::RamUnknown, Note::VramUnknown { gpu: "x".into() }],
            ..Hardware::default()
        };
        apply_overrides(
            &mut hw,
            &Overrides {
                ram_gib: Some(32.0),
                vram_gib: Some(12.0),
                unified: false,
            },
        );
        assert_eq!(
            hw.ram.as_ref().unwrap().total_bytes,
            32 * 1024 * 1024 * 1024
        );
        assert_eq!(hw.gpus.len(), 1);
        assert_eq!(hw.gpus[0].vram_bytes, Some(12 * 1024 * 1024 * 1024));
        assert!(hw.notes.is_empty(), "{:?}", hw.notes);

        apply_overrides(
            &mut hw,
            &Overrides {
                vram_gib: Some(0.0),
                ..Overrides::default()
            },
        );
        assert!(hw.gpus.is_empty());

        apply_overrides(
            &mut hw,
            &Overrides {
                unified: true,
                ..Overrides::default()
            },
        );
        assert_eq!(hw.gpus[0].kind, GpuKind::Unified);
        assert_eq!(
            hw.gpus[0].vram_bytes,
            Some(parse::apple_default_gpu_limit(32 << 30))
        );
    }

    #[test]
    fn finish_notes_explains_gaps() {
        let mut hw = Hardware {
            arch: "x86_64".into(),
            ..Hardware::default()
        };
        finish_notes(&mut hw);
        assert!(hw.notes.contains(&Note::RamUnknown));
        assert!(hw.notes.contains(&Note::NoGpuFound));
        assert!(hw.notes.contains(&Note::NoAvx2));
        assert!(hw.notes.contains(&Note::CpuModelUnknown));
    }
}
