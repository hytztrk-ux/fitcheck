//! Linux: /proc, /sys and nvidia-smi.

use super::{cmd, parse, Gpu, GpuKind, Hardware, Note, Ram, Vendor, CMD_TIMEOUT};
use std::fs;
use std::path::Path;

pub(super) fn detect(hw: &mut Hardware) {
    if let Ok(text) = fs::read_to_string("/proc/meminfo") {
        if let (Some(total), avail) = parse::meminfo(&text) {
            let limit = container_limit();
            if let Some(l) = limit.filter(|l| *l < total) {
                hw.notes.push(Note::ContainerLimit { limit_bytes: l });
            }
            hw.ram = Some(Ram {
                total_bytes: total,
                available_bytes: avail.map(|a| match limit {
                    Some(l) if l < a => l,
                    _ => a,
                }),
                limit_bytes: limit.filter(|l| *l < total),
                overridden: false,
            });
        }
    }

    if let Ok(text) = fs::read_to_string("/proc/cpuinfo") {
        let (model, cores) = parse::cpuinfo(&text);
        hw.cpu.model = model;
        hw.cpu.physical_cores = cores;
    }
    if hw.cpu.model.is_none() {
        if let Ok(out) = cmd::run("lscpu", &[], CMD_TIMEOUT) {
            hw.cpu.model = parse::lscpu_model(&out);
        }
    }

    let mut gpus = super::detect_nvidia(hw);
    let have_nvidia_smi = !gpus.is_empty();
    gpus.extend(sysfs_gpus(have_nvidia_smi));
    hw.gpus = gpus;
}

fn container_limit() -> Option<u64> {
    [
        "/sys/fs/cgroup/memory.max",
        "/sys/fs/cgroup/memory/memory.limit_in_bytes",
    ]
    .iter()
    .find_map(|p| {
        fs::read_to_string(p)
            .ok()
            .and_then(|t| parse::cgroup_limit(&t))
    })
}

/// GPUs from /sys/class/drm. NVIDIA cards are skipped when nvidia-smi has
/// already reported them.
fn sysfs_gpus(skip_nvidia: bool) -> Vec<Gpu> {
    let Ok(dir) = fs::read_dir("/sys/class/drm") else {
        return Vec::new();
    };
    let mut names: Vec<String> = dir
        .filter_map(|e| e.ok())
        .map(|e| e.file_name().to_string_lossy().into_owned())
        .filter(|n| n.starts_with("card") && n[4..].chars().all(|c| c.is_ascii_digit()))
        .collect();
    names.sort();
    let mut seen = Vec::new();
    let mut out = Vec::new();
    for name in names {
        let dev = Path::new("/sys/class/drm").join(&name).join("device");
        let real = fs::canonicalize(&dev).unwrap_or(dev.clone());
        if seen.contains(&real) {
            continue;
        }
        seen.push(real);
        let read = |f: &str| fs::read_to_string(dev.join(f)).ok();
        let Some(vendor_id) = read("vendor").and_then(|t| parse::sysfs_hex(&t)) else {
            continue;
        };
        let vendor = Vendor::from_pci_id(vendor_id);
        if vendor == Vendor::Nvidia && skip_nvidia {
            continue;
        }
        let device_id = read("device")
            .and_then(|t| parse::sysfs_hex(&t))
            .unwrap_or(0);
        let vram = read("mem_info_vram_total").and_then(|t| t.trim().parse::<u64>().ok());
        let used = read("mem_info_vram_used").and_then(|t| t.trim().parse::<u64>().ok());
        let name = gpu_name(vendor, vendor_id, device_id);
        let gpu = Gpu {
            name,
            vendor,
            kind: GpuKind::Discrete,
            vram_bytes: vram,
            vram_used_bytes: used,
            driver: fs::read_link(dev.join("driver"))
                .ok()
                .and_then(|p| p.file_name().map(|n| n.to_string_lossy().into_owned())),
            usable: false,
            source: "sysfs".into(),
        }
        .classify();
        out.push(gpu);
    }
    out
}

fn gpu_name(vendor: Vendor, vendor_id: u32, device_id: u32) -> String {
    if vendor == Vendor::Nvidia {
        if let Ok(dir) = fs::read_dir("/proc/driver/nvidia/gpus") {
            for e in dir.flatten() {
                if let Ok(t) = fs::read_to_string(e.path().join("information")) {
                    if let Some(m) = parse::nvidia_proc_model(&t) {
                        return m;
                    }
                }
            }
        }
    }
    let id = format!("{vendor_id:04x}:{device_id:04x}");
    if let Ok(out) = cmd::run("lspci", &["-mm", "-d", &id], CMD_TIMEOUT) {
        if let Some(n) = parse::lspci_mm_name(&out, vendor) {
            return n;
        }
    }
    let v = match vendor {
        Vendor::Nvidia => "NVIDIA",
        Vendor::Amd => "AMD",
        Vendor::Intel => "Intel",
        Vendor::Apple => "Apple",
        Vendor::Other => "Unknown",
    };
    format!("{v} GPU [{id}]")
}
