//! Windows: GlobalMemoryStatusEx, the registry (through reg.exe) and nvidia-smi.

use super::{cmd, parse, Hardware, Ram, Vendor, CMD_TIMEOUT};

const CPU_KEY: &str = r"HKLM\HARDWARE\DESCRIPTION\System\CentralProcessor\0";
const DISPLAY_CLASS_KEY: &str =
    r"HKLM\SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}";

pub(super) fn detect(hw: &mut Hardware) {
    if let Some((total, avail)) = memory_status() {
        hw.ram = Some(Ram {
            total_bytes: total,
            available_bytes: Some(avail),
            limit_bytes: None,
            overridden: false,
        });
    }
    if let Ok(out) = cmd::run(
        "reg",
        &["query", CPU_KEY, "/v", "ProcessorNameString"],
        CMD_TIMEOUT,
    ) {
        hw.cpu.model = parse::reg_value(&out, "ProcessorNameString");
    }

    let mut gpus = super::detect_nvidia(hw);
    let have_nvidia = !gpus.is_empty();
    if let Ok(out) = cmd::run("reg", &["query", DISPLAY_CLASS_KEY, "/s"], CMD_TIMEOUT) {
        for g in parse::reg_display_adapters(&out) {
            if have_nvidia && g.vendor == Vendor::Nvidia {
                continue;
            }
            gpus.push(g);
        }
    }
    hw.gpus = gpus;
}

#[cfg(windows)]
fn memory_status() -> Option<(u64, u64)> {
    #[repr(C)]
    #[allow(dead_code)]
    struct MemoryStatusEx {
        length: u32,
        memory_load: u32,
        total_phys: u64,
        avail_phys: u64,
        total_page_file: u64,
        avail_page_file: u64,
        total_virtual: u64,
        avail_virtual: u64,
        avail_extended_virtual: u64,
    }
    #[link(name = "kernel32")]
    extern "system" {
        fn GlobalMemoryStatusEx(buffer: *mut MemoryStatusEx) -> i32;
    }
    let mut s = MemoryStatusEx {
        length: std::mem::size_of::<MemoryStatusEx>() as u32,
        memory_load: 0,
        total_phys: 0,
        avail_phys: 0,
        total_page_file: 0,
        avail_page_file: 0,
        total_virtual: 0,
        avail_virtual: 0,
        avail_extended_virtual: 0,
    };
    // SAFETY: `s` is a properly sized and initialised MEMORYSTATUSEX with
    // dwLength set, as the API requires; the pointer is valid for the call.
    let ok = unsafe { GlobalMemoryStatusEx(&mut s) };
    (ok != 0 && s.total_phys > 0).then_some((s.total_phys, s.avail_phys))
}

#[cfg(not(windows))]
fn memory_status() -> Option<(u64, u64)> {
    None
}
