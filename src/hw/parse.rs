//! Parsers for the text that operating systems and tools print.
//!
//! They are pure functions and compiled on every platform, so the test suite
//! checks all of them everywhere against sample outputs in `tests/fixtures/`.

use super::{Gpu, GpuKind, Vendor};

const KIB: u64 = 1024;
const MIB: u64 = 1024 * 1024;
const GIB: u64 = 1024 * 1024 * 1024;

/// `/proc/meminfo`: returns (MemTotal, MemAvailable) in bytes.
pub fn meminfo(text: &str) -> (Option<u64>, Option<u64>) {
    let field = |name: &str| {
        text.lines().find_map(|l| {
            let rest = l.strip_prefix(name)?.strip_prefix(':')?;
            let mut it = rest.split_whitespace();
            let n: u64 = it.next()?.parse().ok()?;
            let mult = match it.next() {
                Some("kB") | Some("KB") => KIB,
                Some("mB") | Some("MB") => MIB,
                None => 1,
                _ => return None,
            };
            Some(n * mult)
        })
    };
    (field("MemTotal"), field("MemAvailable"))
}

/// `/proc/cpuinfo`: returns (model name, physical cores).
///
/// Physical cores are counted as distinct (physical id, core id) pairs; ARM
/// kernels usually print neither, and then the count is unknown.
pub fn cpuinfo(text: &str) -> (Option<String>, Option<u32>) {
    let mut model = None;
    let mut pairs = std::collections::HashSet::new();
    let mut phys = String::new();
    let mut core: Option<String> = None;
    let mut flush = |phys: &mut String, core: &mut Option<String>| {
        if let Some(c) = core.take() {
            pairs.insert((std::mem::take(phys), c));
        }
        phys.clear();
    };
    for line in text.lines() {
        if line.trim().is_empty() {
            flush(&mut phys, &mut core);
            continue;
        }
        let Some((k, v)) = line.split_once(':') else {
            continue;
        };
        let (k, v) = (k.trim(), v.trim());
        match k {
            "model name" | "Model Name" if model.is_none() && !v.is_empty() => {
                model = Some(squash_spaces(v))
            }
            "physical id" => phys = v.to_string(),
            "core id" => core = Some(v.to_string()),
            _ => {}
        }
    }
    flush(&mut phys, &mut core);
    let cores = if pairs.is_empty() {
        None
    } else {
        Some(pairs.len() as u32)
    };
    (model, cores)
}

/// `lscpu` output: the "Model name" line (useful on ARM Linux).
pub fn lscpu_model(text: &str) -> Option<String> {
    text.lines().find_map(|l| {
        let (k, v) = l.split_once(':')?;
        let v = v.trim();
        (k.trim() == "Model name" && !v.is_empty() && v != "-").then(|| squash_spaces(v))
    })
}

/// cgroup v2 `memory.max` or v1 `memory.limit_in_bytes`. `None` = no limit.
pub fn cgroup_limit(text: &str) -> Option<u64> {
    let n: u64 = text.trim().parse().ok()?;
    // cgroup v1 reports "unlimited" as a value close to i64::MAX.
    (n > 0 && n < (1u64 << 60)).then_some(n)
}

/// `nvidia-smi --query-gpu=index,name,memory.total,memory.used,driver_version
/// --format=csv,noheader,nounits`. Memory is in MiB.
pub fn nvidia_smi(text: &str) -> Vec<Gpu> {
    let num = |s: &str| s.trim().parse::<u64>().ok().map(|v| v * MIB);
    text.lines()
        .filter_map(|line| {
            let parts: Vec<&str> = line.split(',').map(str::trim).collect();
            if parts.len() < 5 {
                return None;
            }
            // A name containing commas ends up split; join it back.
            let n = parts.len();
            let name = parts[1..n - 3].join(", ");
            if name.is_empty() {
                return None;
            }
            let driver = parts[n - 1];
            let driver =
                (!driver.is_empty() && !driver.starts_with('[')).then(|| driver.to_string());
            Some(
                Gpu {
                    name,
                    vendor: Vendor::Nvidia,
                    kind: GpuKind::Discrete,
                    vram_bytes: num(parts[n - 3]),
                    vram_used_bytes: num(parts[n - 2]),
                    driver,
                    usable: false,
                    source: "nvidia-smi".into(),
                }
                .classify(),
            )
        })
        .collect()
}

/// `/proc/driver/nvidia/gpus/*/information`: the "Model" line.
pub fn nvidia_proc_model(text: &str) -> Option<String> {
    text.lines().find_map(|l| {
        let (k, v) = l.split_once(':')?;
        (k.trim() == "Model").then(|| squash_spaces(v.trim()))
    })
}

/// A sysfs hex id such as `0x1002`.
pub fn sysfs_hex(text: &str) -> Option<u32> {
    let t = text.trim();
    u32::from_str_radix(t.strip_prefix("0x").unwrap_or(t), 16).ok()
}

/// One line of `lspci -mm -d VVVV:DDDD`: returns a readable device name.
pub fn lspci_mm_name(text: &str, vendor: Vendor) -> Option<String> {
    let line = text.lines().find(|l| !l.trim().is_empty())?;
    let mut fields = Vec::new();
    let mut chars = line.chars().peekable();
    while let Some(&c) = chars.peek() {
        if c.is_whitespace() {
            chars.next();
        } else if c == '"' {
            chars.next();
            let s: String = chars.by_ref().take_while(|&c| c != '"').collect();
            fields.push(s);
        } else {
            let s: String = std::iter::from_fn(|| chars.next_if(|c| !c.is_whitespace())).collect();
            fields.push(s);
        }
    }
    let device = fields.get(3)?.trim();
    if device.is_empty() {
        return None;
    }
    // "Navi 21 [Radeon RX 6800/6800 XT / 6900 XT]" -> the bracketed part.
    let friendly = match (device.rfind('['), device.ends_with(']')) {
        (Some(i), true) => &device[i + 1..device.len() - 1],
        _ => device,
    };
    let prefix = match vendor {
        Vendor::Amd => "AMD ",
        Vendor::Intel => "Intel ",
        Vendor::Nvidia => "NVIDIA ",
        _ => "",
    };
    if friendly
        .to_ascii_lowercase()
        .starts_with(prefix.trim().to_ascii_lowercase().as_str())
        && !prefix.is_empty()
    {
        Some(friendly.to_string())
    } else {
        Some(format!("{prefix}{friendly}"))
    }
}

/// macOS `vm_stat`: memory that can be handed to a program without swapping,
/// approximated as free + inactive + speculative + purgeable pages.
pub fn vm_stat_available(text: &str) -> Option<u64> {
    let page: u64 = text
        .lines()
        .next()?
        .split("page size of ")
        .nth(1)?
        .split_whitespace()
        .next()?
        .parse()
        .ok()?;
    let pages = |name: &str| -> Option<u64> {
        text.lines().find_map(|l| {
            let (k, v) = l.split_once(':')?;
            (k.trim() == name).then(|| v.trim().trim_end_matches('.').parse().ok())?
        })
    };
    let free = pages("Pages free")?;
    let sum = free
        + pages("Pages inactive").unwrap_or(0)
        + pages("Pages speculative").unwrap_or(0)
        + pages("Pages purgeable").unwrap_or(0);
    Some(sum * page)
}

/// How much of the unified memory macOS lets the GPU use by default:
/// about two thirds on machines with up to 36 GiB, three quarters above.
/// This approximates Metal's recommended working-set size; the
/// `iogpu.wired_limit_mb` sysctl changes it.
pub fn apple_default_gpu_limit(total_bytes: u64) -> u64 {
    if total_bytes <= 36 * GIB {
        total_bytes / 3 * 2
    } else {
        total_bytes / 4 * 3
    }
}

/// Sizes as macOS prints them: "8 GB", "1536 MB".
pub fn mac_size(text: &str) -> Option<u64> {
    let mut it = text.split_whitespace();
    let n: f64 = it.next()?.replace(',', ".").parse().ok()?;
    let mult = match it.next()?.to_ascii_uppercase().as_str() {
        "TB" => 1024 * GIB,
        "GB" => GIB,
        "MB" => MIB,
        "KB" => KIB,
        _ => return None,
    };
    Some((n * mult as f64) as u64)
}

/// `system_profiler SPDisplaysDataType -json` on Intel Macs.
pub fn system_profiler_displays(json: &str) -> Vec<Gpu> {
    let Ok(v) = serde_json::from_str::<serde_json::Value>(json) else {
        return Vec::new();
    };
    let Some(list) = v.get("SPDisplaysDataType").and_then(|l| l.as_array()) else {
        return Vec::new();
    };
    list.iter()
        .filter_map(|g| {
            let name = g
                .get("sppci_model")
                .or_else(|| g.get("_name"))
                .and_then(|n| n.as_str())?
                .to_string();
            let s = |k: &str| g.get(k).and_then(|x| x.as_str());
            let dedicated = s("spdisplays_vram").and_then(mac_size);
            let vendor_field = s("spdisplays_vendor").or(s("sppci_vendor")).unwrap_or("");
            let mut vendor = Vendor::from_name(&name);
            if vendor == Vendor::Other {
                vendor = Vendor::from_name(vendor_field.trim_start_matches("sppci_vendor_"));
            }
            Some(
                Gpu {
                    name,
                    vendor,
                    kind: GpuKind::Discrete,
                    vram_bytes: dedicated,
                    vram_used_bytes: None,
                    driver: None,
                    usable: false,
                    source: "system_profiler".into(),
                }
                .classify(),
            )
        })
        .collect()
}

/// A single value from `reg query KEY /v NAME`.
pub fn reg_value(text: &str, name: &str) -> Option<String> {
    reg_entries(text).into_iter().find_map(|(_, n, _, data)| {
        n.eq_ignore_ascii_case(name)
            .then(|| squash_spaces(data.trim()))
    })
}

/// Splits `reg query` output into (key, value name, type, data).
fn reg_entries(text: &str) -> Vec<(String, String, String, String)> {
    let mut out = Vec::new();
    let mut key = String::new();
    for line in text.lines() {
        let line = line.trim_end_matches('\r');
        if line.starts_with("HKEY_") {
            key = line.trim().to_string();
            continue;
        }
        let t = line.trim_start();
        let Some(i) = t.find("    REG_") else {
            continue;
        };
        let name = t[..i].trim().to_string();
        let rest = &t[i + 4..];
        let (ty, data) = match rest.find("    ") {
            Some(j) => (&rest[..j], rest[j + 4..].to_string()),
            None => (rest.trim(), String::new()),
        };
        out.push((key.clone(), name, ty.trim().to_string(), data));
    }
    out
}

/// `reg query HKLM\SYSTEM\CurrentControlSet\Control\Class\{4d36e968-...} /s`:
/// display adapters with their dedicated memory.
pub fn reg_display_adapters(text: &str) -> Vec<Gpu> {
    struct Adapter {
        desc: Option<String>,
        qw: Option<u64>,
        legacy: Option<u64>,
    }
    let mut adapters: Vec<(String, Adapter)> = Vec::new();
    for (key, name, ty, data) in reg_entries(text) {
        let last = key.rsplit('\\').next().unwrap_or("");
        if last.len() != 4 || !last.chars().all(|c| c.is_ascii_digit()) {
            continue;
        }
        let idx = match adapters.iter().position(|(k, _)| *k == key) {
            Some(i) => i,
            None => {
                adapters.push((
                    key.clone(),
                    Adapter {
                        desc: None,
                        qw: None,
                        legacy: None,
                    },
                ));
                adapters.len() - 1
            }
        };
        let a = &mut adapters[idx].1;
        match name.as_str() {
            "DriverDesc" => a.desc = Some(squash_spaces(data.trim())),
            "HardwareInformation.qwMemorySize" => a.qw = reg_number(&ty, &data),
            "HardwareInformation.MemorySize" => a.legacy = reg_number(&ty, &data),
            _ => {}
        }
    }
    adapters
        .into_iter()
        .filter_map(|(_, a)| {
            let name = a.desc?;
            let lower = name.to_ascii_lowercase();
            if lower.starts_with("microsoft") || lower.contains("remote display") {
                return None;
            }
            Some(
                Gpu {
                    vendor: Vendor::from_name(&name),
                    name,
                    kind: GpuKind::Discrete,
                    vram_bytes: a.qw.or(a.legacy).filter(|v| *v > 0),
                    vram_used_bytes: None,
                    driver: None,
                    usable: false,
                    source: "registry".into(),
                }
                .classify(),
            )
        })
        .collect()
}

/// REG_QWORD / REG_DWORD ("0x300000000") or REG_BINARY (little-endian hex).
fn reg_number(ty: &str, data: &str) -> Option<u64> {
    let d = data.trim();
    match ty {
        "REG_QWORD" | "REG_DWORD" => u64::from_str_radix(d.trim_start_matches("0x"), 16).ok(),
        "REG_BINARY" => {
            if !d.len().is_multiple_of(2) || d.len() > 16 || d.is_empty() {
                return None;
            }
            let mut v = 0u64;
            for (i, chunk) in d.as_bytes().chunks(2).enumerate() {
                let b = u8::from_str_radix(std::str::from_utf8(chunk).ok()?, 16).ok()?;
                v |= (b as u64) << (8 * i);
            }
            Some(v)
        }
        _ => None,
    }
}

fn squash_spaces(s: &str) -> String {
    s.split_whitespace().collect::<Vec<_>>().join(" ")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reg_numbers() {
        assert_eq!(reg_number("REG_QWORD", "0x300000000"), Some(12 * GIB));
        assert_eq!(reg_number("REG_DWORD", "0x80000000"), Some(2 * GIB));
        assert_eq!(reg_number("REG_BINARY", "00000080"), Some(2 * GIB));
        assert_eq!(reg_number("REG_BINARY", "zz"), None);
        assert_eq!(reg_number("REG_SZ", "1"), None);
    }

    #[test]
    fn sizes_and_ids() {
        assert_eq!(mac_size("8 GB"), Some(8 * GIB));
        assert_eq!(mac_size("1536 MB"), Some(1536 * MIB));
        assert_eq!(mac_size("lots"), None);
        assert_eq!(sysfs_hex("0x1002\n"), Some(0x1002));
        assert_eq!(cgroup_limit("max\n"), None);
        assert_eq!(cgroup_limit("8589934592\n"), Some(8 * GIB));
        assert_eq!(cgroup_limit("9223372036854771712"), None);
    }

    #[test]
    fn apple_limit() {
        assert_eq!(apple_default_gpu_limit(24 * GIB), 16 * GIB);
        assert_eq!(apple_default_gpu_limit(64 * GIB), 48 * GIB);
    }
}
