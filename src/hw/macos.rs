//! macOS: sysctl, vm_stat and system_profiler.

use super::{cmd, parse, Gpu, GpuKind, Hardware, Note, Ram, Vendor, CMD_TIMEOUT};

fn sysctl(name: &str) -> Option<String> {
    cmd::run("sysctl", &["-n", name], CMD_TIMEOUT)
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
}

pub(super) fn detect(hw: &mut Hardware) {
    if let Some(total) = sysctl("hw.memsize").and_then(|s| s.parse::<u64>().ok()) {
        let available = cmd::run("vm_stat", &[], CMD_TIMEOUT)
            .ok()
            .and_then(|t| parse::vm_stat_available(&t))
            .map(|a| a.min(total));
        hw.ram = Some(Ram {
            total_bytes: total,
            available_bytes: available,
            limit_bytes: None,
            overridden: false,
        });
    }
    hw.cpu.model = sysctl("machdep.cpu.brand_string");
    hw.cpu.physical_cores = sysctl("hw.physicalcpu").and_then(|s| s.parse().ok());
    if let Some(l) = sysctl("hw.logicalcpu").and_then(|s| s.parse().ok()) {
        hw.cpu.logical_cores = l;
    }

    let apple_silicon = sysctl("hw.optional.arm64").as_deref() == Some("1")
        || hw
            .cpu
            .model
            .as_deref()
            .is_some_and(|m| m.starts_with("Apple"));
    if apple_silicon {
        let total = hw.ram.as_ref().map(|r| r.total_bytes);
        let wired_mb = sysctl("iogpu.wired_limit_mb")
            .and_then(|s| s.parse::<u64>().ok())
            .filter(|v| *v > 0);
        let limit = match (wired_mb, total) {
            (Some(mb), _) => Some(mb * 1024 * 1024),
            (None, Some(t)) => Some(parse::apple_default_gpu_limit(t)),
            (None, None) => None,
        };
        if let Some(l) = limit {
            hw.notes.push(Note::AppleGpuLimit {
                limit_bytes: l,
                from_sysctl: wired_mb.is_some(),
            });
        }
        let chip = hw
            .cpu
            .model
            .clone()
            .unwrap_or_else(|| "Apple Silicon".into());
        hw.gpus.push(
            Gpu {
                name: format!("{chip} GPU"),
                vendor: Vendor::Apple,
                kind: GpuKind::Unified,
                vram_bytes: limit,
                vram_used_bytes: None,
                driver: Some("Metal".into()),
                usable: false,
                source: "sysctl".into(),
            }
            .classify(),
        );
    } else {
        // Intel Macs: list the GPUs, but common local runtimes do not
        // accelerate on them, so the estimate assumes CPU.
        if let Ok(json) = cmd::run(
            "system_profiler",
            &["SPDisplaysDataType", "-json"],
            std::time::Duration::from_secs(20),
        ) {
            for mut g in parse::system_profiler_displays(&json) {
                if g.kind == GpuKind::Discrete {
                    hw.notes.push(Note::UnsupportedGpu {
                        gpu: g.name.clone(),
                    });
                }
                g.usable = false;
                hw.gpus.push(g);
            }
        }
    }
}
