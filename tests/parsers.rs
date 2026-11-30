//! Parsers for OS and tool output, checked against the sample files in
//! `tests/fixtures/`.
//!
//! Where the samples come from: `linux-meminfo.txt`, `linux-cpuinfo-xeon-2core.txt`
//! and `linux-lscpu-xeon.txt` were captured on the Linux machine fitcheck was
//! developed on. The others (nvidia-smi, sysfs-adjacent files, lspci, macOS
//! vm_stat and system_profiler, Windows reg.exe) were written by hand in the
//! documented output format of each tool, because no such machine was
//! available; real output that breaks a parser is a welcome bug report.

use fitcheck::hw::parse;
use fitcheck::hw::{GpuKind, Vendor};

const GIB: u64 = 1 << 30;
const MIB: u64 = 1 << 20;

fn fixture(name: &str) -> String {
    let path = format!("{}/tests/fixtures/{name}", env!("CARGO_MANIFEST_DIR"));
    std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{path}: {e}"))
}

#[test]
fn linux_meminfo() {
    let (total, avail) = parse::meminfo(&fixture("linux-meminfo.txt"));
    assert_eq!(total, Some(8_216_208 * 1024));
    assert_eq!(avail, Some(7_434_076 * 1024));
    // Older kernels have no MemAvailable.
    let (total, avail) = parse::meminfo("MemTotal: 1024 kB\nMemFree: 512 kB\n");
    assert_eq!(total, Some(1024 * 1024));
    assert_eq!(avail, None);
    assert_eq!(parse::meminfo("garbage"), (None, None));
}

#[test]
fn linux_cpuinfo_x86() {
    let (model, cores) = parse::cpuinfo(&fixture("linux-cpuinfo-xeon-2core.txt"));
    assert_eq!(
        model.as_deref(),
        Some("Intel(R) Xeon(R) Processor @ 2.30GHz")
    );
    assert_eq!(cores, Some(2));
}

#[test]
fn linux_cpuinfo_counts_physical_cores_not_threads() {
    // Two hyper-threads on one core, and a second core.
    let text = "processor : 0\nmodel name : Test CPU\nphysical id : 0\ncore id : 0\n\n\
                processor : 1\nmodel name : Test CPU\nphysical id : 0\ncore id : 0\n\n\
                processor : 2\nmodel name : Test CPU\nphysical id : 0\ncore id : 1\n";
    assert_eq!(parse::cpuinfo(text), (Some("Test CPU".into()), Some(2)));
}

#[test]
fn linux_cpuinfo_arm_has_no_model_or_cores() {
    let (model, cores) = parse::cpuinfo(&fixture("linux-cpuinfo-arm64.txt"));
    assert_eq!(model, None);
    assert_eq!(cores, None);
    assert_eq!(
        parse::lscpu_model(&fixture("linux-lscpu-arm64.txt")).as_deref(),
        Some("Cortex-A72")
    );
    assert_eq!(
        parse::lscpu_model(&fixture("linux-lscpu-xeon.txt")).as_deref(),
        Some("Intel(R) Xeon(R) Processor @ 2.30GHz")
    );
}

#[test]
fn nvidia_smi_two_gpus() {
    let gpus = parse::nvidia_smi(&fixture("nvidia-smi-two-gpus.csv"));
    assert_eq!(gpus.len(), 2);
    assert_eq!(gpus[0].name, "NVIDIA GeForce RTX 4090");
    assert_eq!(gpus[0].vram_bytes, Some(24564 * MIB));
    assert_eq!(gpus[0].vram_used_bytes, Some(1210 * MIB));
    assert_eq!(gpus[0].driver.as_deref(), Some("560.35.03"));
    assert_eq!(gpus[0].vendor, Vendor::Nvidia);
    assert!(gpus[0].usable);
    assert_eq!(gpus[1].vram_bytes, Some(12 * GIB));
    assert_eq!(gpus[1].source, "nvidia-smi");
}

#[test]
fn nvidia_smi_without_memory_numbers() {
    let gpus = parse::nvidia_smi(&fixture("nvidia-smi-not-supported.csv"));
    assert_eq!(gpus.len(), 1);
    assert_eq!(gpus[0].vram_bytes, None);
    assert_eq!(gpus[0].driver, None);
    assert_eq!(gpus[0].kind, GpuKind::Discrete);
    assert!(!gpus[0].usable, "unknown memory cannot be planned with");
    assert!(parse::nvidia_smi("").is_empty());
    assert!(parse::nvidia_smi("NVIDIA-SMI has failed because it couldn't communicate").is_empty());
}

#[test]
fn nvidia_proc_information() {
    assert_eq!(
        parse::nvidia_proc_model(&fixture("linux-proc-nvidia-information.txt")).as_deref(),
        Some("NVIDIA GeForce RTX 3060")
    );
}

#[test]
fn lspci_names() {
    assert_eq!(
        parse::lspci_mm_name(&fixture("linux-lspci-mm-amd.txt"), Vendor::Amd).as_deref(),
        Some("AMD Radeon RX 6800/6800 XT / 6900 XT")
    );
    assert_eq!(
        parse::lspci_mm_name(&fixture("linux-lspci-mm-intel.txt"), Vendor::Intel).as_deref(),
        Some("Intel Iris Xe Graphics")
    );
    assert_eq!(parse::lspci_mm_name("", Vendor::Amd), None);
}

#[test]
fn macos_vm_stat() {
    let avail = parse::vm_stat_available(&fixture("macos-vm_stat.txt")).unwrap();
    assert_eq!(avail, (5003 + 297_514 + 2468 + 9170) * 16384);
    assert_eq!(parse::vm_stat_available("nothing here"), None);
}

#[test]
fn macos_system_profiler_intel_mac() {
    let gpus = parse::system_profiler_displays(&fixture("macos-system-profiler-intel.json"));
    assert_eq!(gpus.len(), 2);
    assert_eq!(gpus[0].name, "Intel UHD Graphics 630");
    assert_eq!(gpus[0].kind, GpuKind::Integrated);
    assert_eq!(gpus[0].vram_bytes, None);
    assert_eq!(gpus[1].name, "AMD Radeon Pro 5500M");
    assert_eq!(gpus[1].vendor, Vendor::Amd);
    assert_eq!(gpus[1].vram_bytes, Some(8 * GIB));
    assert!(parse::system_profiler_displays("not json").is_empty());
}

#[test]
fn windows_reg_cpu_name() {
    assert_eq!(
        parse::reg_value(&fixture("windows-reg-cpu.txt"), "ProcessorNameString").as_deref(),
        Some("AMD Ryzen 7 5800X 8-Core Processor")
    );
    assert_eq!(parse::reg_value("", "ProcessorNameString"), None);
}

#[test]
fn windows_reg_display_adapters() {
    let gpus = parse::reg_display_adapters(&fixture("windows-reg-display-class.txt"));
    let names: Vec<&str> = gpus.iter().map(|g| g.name.as_str()).collect();
    assert_eq!(
        names,
        [
            "NVIDIA GeForce RTX 3060",
            "AMD Radeon RX 7800 XT",
            "Intel(R) UHD Graphics 770",
            "Radeon (TM) RX 580 Series"
        ]
    );
    // The 64-bit value wins over the legacy 32-bit one.
    assert_eq!(gpus[0].vram_bytes, Some(12 * GIB));
    assert_eq!(gpus[0].vendor, Vendor::Nvidia);
    assert_eq!(gpus[1].vram_bytes, Some(16 * GIB));
    assert!(gpus[1].usable);
    assert_eq!(gpus[2].kind, GpuKind::Integrated);
    assert!(!gpus[2].usable);
    assert_eq!(gpus[3].vram_bytes, Some(2 * GIB));
    assert_eq!(gpus[3].vendor, Vendor::Amd);
}
