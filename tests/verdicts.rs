//! Verdicts for the built-in catalog on synthetic machines.

use fitcheck::catalog::Catalog;
use fitcheck::estimate::{self, Budget, KvCache, ModelFit, Settings, Tight, Verdict};
use fitcheck::hw::{self, Gpu, GpuKind, Hardware, Overrides, Ram, Vendor};

const G: u64 = 1 << 30;

fn machine(ram_gib: u64, gpus: &[(u64, GpuKind)]) -> Hardware {
    Hardware {
        os: "test".into(),
        arch: "x86_64".into(),
        ram: Some(Ram {
            total_bytes: ram_gib * G,
            available_bytes: None,
            limit_bytes: None,
            overridden: false,
        }),
        gpus: gpus
            .iter()
            .map(|&(v, kind)| {
                Gpu {
                    name: "test gpu".into(),
                    vendor: if kind == GpuKind::Unified {
                        Vendor::Apple
                    } else {
                        Vendor::Nvidia
                    },
                    kind,
                    vram_bytes: Some(v * G),
                    vram_used_bytes: None,
                    driver: None,
                    usable: false,
                    source: "test".into(),
                }
                .classify()
            })
            .collect(),
        ..Hardware::default()
    }
}

fn apple(ram_gib: u64) -> Hardware {
    let limit = hw::parse::apple_default_gpu_limit(ram_gib * G);
    let mut m = machine(ram_gib, &[]);
    m.gpus.push(
        Gpu {
            name: "Apple GPU".into(),
            vendor: Vendor::Apple,
            kind: GpuKind::Unified,
            vram_bytes: Some(limit),
            vram_used_bytes: None,
            driver: None,
            usable: false,
            source: "test".into(),
        }
        .classify(),
    );
    m
}

struct Eval {
    c: Catalog,
    b: Budget,
    s: Settings,
}

impl Eval {
    fn new(hw: &Hardware) -> Eval {
        let c = Catalog::builtin();
        let b = Budget::from_hardware(hw, &c.estimate).expect("RAM is known");
        Eval {
            c,
            b,
            s: Settings::default(),
        }
    }

    fn fit(&self, id: &str) -> ModelFit {
        let m = self
            .c
            .find(id)
            .unwrap_or_else(|| panic!("{id} not in catalog"));
        estimate::evaluate(&self.c, m, &self.s, &self.b)
    }

    fn verdict(&self, id: &str) -> Verdict {
        self.fit(id).verdict
    }

    fn best(&self, id: &str) -> String {
        self.fit(id).best.map(|e| e.quant).unwrap_or_default()
    }
}

#[test]
fn laptop_8gb_without_gpu() {
    let e = Eval::new(&machine(8, &[]));
    assert_eq!(e.b.ram_budget, 6 * G);
    assert_eq!(e.verdict("llama3.2-3b"), Verdict::Cpu);
    assert_eq!(e.best("llama3.2-3b"), "Q4_K_M");
    assert_eq!(e.verdict("qwen2.5-7b"), Verdict::Cpu);
    // An 8B model needs about 6.3 GiB at Q4_K_M: only a low-quality quant fits.
    let f = e.fit("llama3.1-8b");
    assert_eq!(f.verdict, Verdict::Cpu);
    assert_eq!(f.best.unwrap().quality, "low");
    assert_eq!(e.verdict("qwen2.5-14b"), Verdict::TooLarge);
    assert_eq!(e.verdict("llama3.3-70b"), Verdict::TooLarge);
}

#[test]
fn desktop_with_12gb_gpu_and_16gb_ram() {
    let e = Eval::new(&machine(16, &[(12, GpuKind::Discrete)]));
    assert_eq!(e.b.gpu_budget, 23 * G / 2);
    assert_eq!(e.b.ram_budget, 14 * G);
    // 8B at Q8_0 is about 9.9 GiB: on the GPU, comfortably.
    assert_eq!(e.verdict("llama3.1-8b"), Verdict::Gpu);
    assert_eq!(e.best("llama3.1-8b"), "Q8_0");
    // 14B at Q4_K_M is about 10.6 GiB, over 90 % of 11.5: GPU, but tight.
    let f = e.fit("qwen3-14b");
    assert_eq!(f.verdict, Verdict::Gpu);
    assert_eq!(f.best.as_ref().unwrap().quant, "Q4_K_M");
    assert_eq!(f.best.as_ref().unwrap().tight, Some(Tight::LittleHeadroom));
    // 32B needs about 22 GiB: split between GPU and RAM.
    let f = e.fit("qwen2.5-32b");
    assert_eq!(f.verdict, Verdict::Partial);
    let share = f.best.unwrap().gpu_share;
    assert!(share > 0.3 && share < 0.7, "{share}");
    // 70B does not fit in 11.5 + 14 GiB even at Q2_K.
    assert_eq!(e.verdict("llama3.3-70b"), Verdict::TooLarge);
}

#[test]
fn workstation_with_24gb_gpu_and_64gb_ram() {
    let e = Eval::new(&machine(64, &[(24, GpuKind::Discrete)]));
    let f = e.fit("qwen2.5-32b");
    assert_eq!(f.verdict, Verdict::Gpu);
    assert_eq!(f.best.unwrap().quant, "Q4_K_M");
    // Mixture of experts: 30.5B total fits on the GPU at Q5_K_M.
    assert_eq!(e.verdict("qwen3-30b-a3b"), Verdict::Gpu);
    // 70B at Q4_K_M (~45 GiB) runs partly from RAM.
    let f = e.fit("llama3.3-70b");
    assert_eq!(f.verdict, Verdict::Partial);
    assert_eq!(f.best.unwrap().quant, "Q4_K_M");
    assert_eq!(e.verdict("llama3.1-405b"), Verdict::TooLarge);
}

#[test]
fn two_gpus_add_up() {
    let e = Eval::new(&machine(
        64,
        &[(24, GpuKind::Discrete), (24, GpuKind::Discrete)],
    ));
    assert_eq!(e.b.gpu_budget, 47 * G);
    assert_eq!(e.b.gpu_count, 2);
    let f = e.fit("llama3.3-70b");
    assert_eq!(f.verdict, Verdict::Gpu);
    assert_eq!(f.best.unwrap().quant, "Q4_K_M");
}

#[test]
fn integrated_graphics_are_ignored() {
    let e = Eval::new(&machine(16, &[(1, GpuKind::Integrated)]));
    assert_eq!(e.b.gpu_budget, 0);
    assert_eq!(e.verdict("llama3.1-8b"), Verdict::Cpu);
}

#[test]
fn apple_silicon_16gb() {
    let e = Eval::new(&apple(16));
    assert!(e.b.unified);
    // About two thirds of 16 GiB.
    assert_eq!(e.b.gpu_budget, (16 * G) / 3 * 2);
    // Q8_0 (9.9 GiB) would be over 90 % of the GPU share, so Q6_K wins.
    let f = e.fit("llama3.1-8b");
    assert_eq!(f.verdict, Verdict::Gpu);
    assert_eq!(f.best.unwrap().quant, "Q6_K");
    // Beyond the GPU share but within RAM: partly on the CPU.
    assert_eq!(e.verdict("qwen2.5-14b"), Verdict::Partial);
    assert_eq!(e.verdict("qwen2.5-32b"), Verdict::TooLarge);
}

#[test]
fn apple_silicon_64gb() {
    let e = Eval::new(&apple(64));
    assert_eq!(e.b.gpu_budget, 48 * G);
    let f = e.fit("llama3.3-70b");
    assert_eq!(f.verdict, Verdict::Gpu);
    assert_eq!(f.best.unwrap().quant, "Q4_K_M");
    assert_eq!(e.verdict("gpt-oss-20b"), Verdict::Gpu);
    // 117B parameters at 4.25 bits is about 58 GiB, more than 64 GiB minus the reserve.
    assert_eq!(e.verdict("gpt-oss-120b"), Verdict::TooLarge);
}

#[test]
fn context_length_changes_the_verdict() {
    let hw = machine(16, &[(8, GpuKind::Discrete)]);
    let mut e = Eval::new(&hw);
    assert_eq!(e.verdict("llama3.1-8b"), Verdict::Gpu);
    // 128k tokens of f16 KV cache for Llama 3.1 8B is 16 GiB.
    e.s = Settings {
        ctx: 131_072,
        kv: KvCache::F16,
    };
    let f = e.fit("llama3.1-8b");
    assert_eq!(f.estimates[0].kv_bytes, 16 * G);
    assert_eq!(f.verdict, Verdict::TooLarge);
    // A quantized KV cache brings it back within reach.
    e.s.kv = KvCache::Q4_0;
    assert!(e.verdict("llama3.1-8b").runs());
}

#[test]
fn overrides_build_the_same_budget_as_detection() {
    let mut hw = Hardware::default();
    hw::apply_overrides(
        &mut hw,
        &Overrides {
            ram_gib: Some(16.0),
            vram_gib: Some(12.0),
            unified: false,
        },
    );
    let a = Budget::from_hardware(&hw, &Catalog::builtin().estimate).unwrap();
    let b = Eval::new(&machine(16, &[(12, GpuKind::Discrete)])).b;
    assert_eq!(a, b);
}

#[test]
fn every_model_gets_a_consistent_verdict_on_every_profile() {
    let profiles = [
        machine(4, &[]),
        machine(8, &[]),
        machine(16, &[(6, GpuKind::Discrete)]),
        machine(32, &[(16, GpuKind::Discrete)]),
        machine(128, &[(24, GpuKind::Discrete), (24, GpuKind::Discrete)]),
        apple(8),
        apple(36),
        apple(192),
    ];
    for hw in &profiles {
        let e = Eval::new(hw);
        for m in &e.c.models {
            let f = estimate::evaluate(&e.c, m, &e.s, &e.b);
            for x in &f.estimates {
                assert_eq!(
                    x.total_bytes,
                    x.weights_bytes + x.kv_bytes + x.overhead_bytes
                );
                assert!((0.0..=1.0).contains(&x.gpu_share));
                match x.verdict {
                    Verdict::Gpu => assert!(x.total_bytes <= e.b.gpu_budget, "{}", m.id),
                    Verdict::Cpu => assert!(x.ram_bytes <= e.b.ram_budget, "{}", m.id),
                    Verdict::Partial => {
                        assert!(x.gpu_share > 0.0 && x.gpu_share < 1.0, "{}", m.id);
                        assert!(x.ram_bytes <= e.b.ram_budget, "{}", m.id);
                    }
                    Verdict::TooLarge => {}
                }
            }
            // The recommendation is one of the estimates and runs.
            match &f.best {
                Some(b) => {
                    assert!(b.verdict.runs());
                    assert!(f.estimates.contains(b));
                }
                None => assert!(f.estimates.iter().all(|x| !x.verdict.runs()), "{}", m.id),
            }
            // A bigger quantization never gets a better verdict.
            let mut by_bits = f.estimates.clone();
            by_bits.sort_by(|a, b| a.bits.total_cmp(&b.bits));
            assert!(
                by_bits.windows(2).all(|w| w[0].verdict <= w[1].verdict),
                "{}",
                m.id
            );
        }
    }
}
