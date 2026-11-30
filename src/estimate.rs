//! The memory estimate and the verdicts.
//!
//! Everything here is plain arithmetic on the catalog and the hardware
//! report, with no I/O, so it can be tested with synthetic machines.

use crate::catalog::{Catalog, EstimateParams, Model, Quant};
use crate::hw::{GpuKind, Hardware, GIB};
use serde::Serialize;

/// Context length used when `--ctx` is not given.
pub const DEFAULT_CTX: u64 = 8192;

/// A verdict is "borderline" when it uses more than this share of the
/// memory it depends on.
pub const TIGHT_SHARE: f64 = 0.9;

/// Below this share of the weights on the GPU, a partial offload is
/// reported as CPU only: the speed would be close to CPU speed anyway.
pub const MIN_GPU_SHARE: f64 = 0.1;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum KvCache {
    F16,
    Q8_0,
    Q4_0,
}

impl KvCache {
    /// Bytes per stored K or V value (block layout of llama.cpp's cache types).
    pub fn bytes_per_value(self) -> f64 {
        match self {
            KvCache::F16 => 2.0,
            KvCache::Q8_0 => 34.0 / 32.0,
            KvCache::Q4_0 => 18.0 / 32.0,
        }
    }

    pub fn parse(s: &str) -> Option<KvCache> {
        match s.to_ascii_lowercase().as_str() {
            "f16" | "fp16" => Some(KvCache::F16),
            "q8_0" | "q8" => Some(KvCache::Q8_0),
            "q4_0" | "q4" => Some(KvCache::Q4_0),
            _ => None,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            KvCache::F16 => "f16",
            KvCache::Q8_0 => "q8_0",
            KvCache::Q4_0 => "q4_0",
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct Settings {
    pub ctx: u64,
    pub kv: KvCache,
}

impl Default for Settings {
    fn default() -> Self {
        Settings {
            ctx: DEFAULT_CTX,
            kv: KvCache::F16,
        }
    }
}

/// How much memory the estimate may use on this machine.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct Budget {
    /// System RAM (or the container limit if lower).
    pub ram_total: u64,
    pub ram_reserve: u64,
    /// RAM a model may use: total minus reserve.
    pub ram_budget: u64,
    /// RAM free right now, if known.
    pub ram_available: Option<u64>,
    /// Sum of the usable GPUs' memory (for unified memory: the GPU's share).
    pub gpu_total: u64,
    pub gpu_reserve: u64,
    /// GPU memory a model may use.
    pub gpu_budget: u64,
    pub gpu_count: usize,
    /// CPU and GPU share one memory pool (Apple Silicon).
    pub unified: bool,
}

impl Budget {
    /// `None` when RAM is unknown: nothing can be judged without it.
    pub fn from_hardware(hw: &Hardware, p: &EstimateParams) -> Option<Budget> {
        let ram = hw.ram.as_ref()?;
        let ram_total = ram.effective_total();
        let ram_reserve = ((p.os_reserve_gib * GIB) as u64)
            .max((ram_total as f64 * p.os_reserve_fraction) as u64);
        let ram_budget = ram_total.saturating_sub(ram_reserve);
        let usable: Vec<_> = hw.gpus.iter().filter(|g| g.usable).collect();
        let unified = usable.iter().any(|g| g.kind == GpuKind::Unified);
        let (gpu_total, gpu_reserve, gpu_count) = if unified {
            let share = usable
                .iter()
                .filter(|g| g.kind == GpuKind::Unified)
                .filter_map(|g| g.vram_bytes)
                .max()
                .unwrap_or(0);
            (share, 0, 1)
        } else {
            let total: u64 = usable.iter().filter_map(|g| g.vram_bytes).sum();
            let reserve = (p.vram_reserve_gib * GIB) as u64 * usable.len() as u64;
            (total, reserve.min(total), usable.len())
        };
        let mut gpu_budget = gpu_total.saturating_sub(gpu_reserve);
        if unified {
            gpu_budget = gpu_budget.min(ram_budget);
        }
        Some(Budget {
            ram_total,
            ram_reserve,
            ram_budget,
            ram_available: ram.available_bytes,
            gpu_total,
            gpu_reserve,
            gpu_budget,
            gpu_count,
            unified,
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Verdict {
    /// Everything fits in GPU memory.
    Gpu,
    /// Some layers on the GPU, the rest in system RAM.
    Partial,
    /// Runs from system RAM on the CPU.
    Cpu,
    /// Does not fit.
    TooLarge,
}

impl Verdict {
    pub fn runs(self) -> bool {
        self != Verdict::TooLarge
    }

    pub fn parse(s: &str) -> Option<Verdict> {
        match s.to_ascii_lowercase().replace('-', "_").as_str() {
            "gpu" => Some(Verdict::Gpu),
            "partial" => Some(Verdict::Partial),
            "cpu" => Some(Verdict::Cpu),
            "too_large" | "toolarge" | "no" => Some(Verdict::TooLarge),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Tight {
    /// Uses more than 90 % of the memory it depends on.
    LittleHeadroom,
    /// Needs more RAM than is free right now.
    ExceedsAvailable,
}

/// The estimate for one model at one quantization.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Estimate {
    pub quant: String,
    pub bits: f64,
    pub quality: String,
    pub ctx: u64,
    pub weights_bytes: u64,
    pub kv_bytes: u64,
    pub overhead_bytes: u64,
    pub total_bytes: u64,
    pub verdict: Verdict,
    /// Share of the weights that sit in GPU memory (0..=1).
    pub gpu_share: f64,
    /// Memory needed in VRAM and in system RAM.
    pub vram_bytes: u64,
    pub ram_bytes: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tight: Option<Tight>,
    /// Weight bytes read for each generated token (active parameters only).
    pub bytes_per_token: u64,
}

/// Weights at `bits` per parameter.
pub fn weights_bytes(params_b: f64, bits: f64) -> u64 {
    (params_b * 1e9 * bits / 8.0).round() as u64
}

/// K and V cache for `ctx` tokens.
pub fn kv_bytes(m: &Model, ctx: u64, kv: KvCache) -> u64 {
    (ctx as f64 * m.layers as f64 * m.kv_values() as f64 * kv.bytes_per_value()).round() as u64
}

/// Fixed overhead plus a share of weights + KV cache.
pub fn overhead_bytes(weights: u64, kv: u64, p: &EstimateParams) -> u64 {
    (p.overhead_gib * GIB + p.overhead_fraction * (weights + kv) as f64).round() as u64
}

/// Context actually used for a model: `--ctx`, capped at the model's maximum.
pub fn effective_ctx(m: &Model, s: &Settings) -> u64 {
    s.ctx.min(m.context)
}

pub fn estimate(m: &Model, q: &Quant, s: &Settings, p: &EstimateParams, b: &Budget) -> Estimate {
    let ctx = effective_ctx(m, s);
    let weights = weights_bytes(m.params_b, q.bits);
    let kv = kv_bytes(m, ctx, s.kv);
    let overhead = overhead_bytes(weights, kv, p);
    let total = weights + kv + overhead;
    let fixed = kv + overhead;

    let share_if_split = |gpu: u64| -> f64 {
        if gpu <= fixed || weights == 0 {
            0.0
        } else {
            ((gpu - fixed) as f64 / weights as f64).min(1.0)
        }
    };

    let (verdict, gpu_share, vram, ram) = if b.gpu_budget > 0 && total <= b.gpu_budget {
        // Unified memory: the GPU share is part of RAM.
        let ram = if b.unified { total } else { 0 };
        (Verdict::Gpu, 1.0, total, ram)
    } else if b.unified {
        if total <= b.ram_budget {
            let share = share_if_split(b.gpu_budget);
            let v = if share >= MIN_GPU_SHARE {
                Verdict::Partial
            } else {
                Verdict::Cpu
            };
            let vram = if v == Verdict::Partial {
                b.gpu_budget
            } else {
                0
            };
            (
                v,
                if v == Verdict::Partial { share } else { 0.0 },
                vram,
                total,
            )
        } else {
            (Verdict::TooLarge, 0.0, 0, total)
        }
    } else {
        let share = share_if_split(b.gpu_budget);
        let ram_part = (weights as f64 * (1.0 - share)).round() as u64;
        if share >= MIN_GPU_SHARE && ram_part <= b.ram_budget {
            (Verdict::Partial, share, b.gpu_budget, ram_part)
        } else if total <= b.ram_budget {
            (Verdict::Cpu, 0.0, 0, total)
        } else if share > 0.0 && ram_part <= b.ram_budget {
            (Verdict::Partial, share, b.gpu_budget, ram_part)
        } else {
            (Verdict::TooLarge, 0.0, 0, total)
        }
    };

    let tight = if !verdict.runs() {
        None
    } else {
        let limit_used = match verdict {
            Verdict::Gpu => total as f64 / b.gpu_budget.max(1) as f64,
            _ => ram as f64 / b.ram_budget.max(1) as f64,
        };
        if limit_used > TIGHT_SHARE {
            Some(Tight::LittleHeadroom)
        } else if b.ram_available.is_some_and(|a| ram > a) {
            Some(Tight::ExceedsAvailable)
        } else {
            None
        }
    };

    Estimate {
        quant: q.name.clone(),
        bits: q.bits,
        quality: q.quality.clone(),
        ctx,
        weights_bytes: weights,
        kv_bytes: kv,
        overhead_bytes: overhead,
        total_bytes: total,
        verdict,
        gpu_share,
        vram_bytes: vram,
        ram_bytes: ram,
        tight,
        bytes_per_token: weights_bytes(m.active_params(), q.bits),
    }
}

/// A model evaluated at every quantization that applies to it.
#[derive(Debug, Clone, Serialize)]
pub struct ModelFit {
    pub id: String,
    pub name: String,
    pub family: String,
    pub params_b: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub active_params_b: Option<f64>,
    pub max_context: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ollama: Option<String>,
    pub tags: Vec<String>,
    /// The verdict of the recommended quantization.
    pub verdict: Verdict,
    /// The recommended quantization; `None` if nothing fits.
    pub best: Option<Estimate>,
    pub estimates: Vec<Estimate>,
}

/// Picks the quantization to recommend from `estimates`:
///
/// 1. Only quantizations that run. Prefer "good"/"high"/"near-lossless"
///    quality; fall back to "ok"/"low", then to unquantized.
/// 2. The best verdict wins (GPU, then partial offload, then CPU), and a
///    comfortable fit beats a borderline one.
/// 3. On the GPU, the highest quality that fits. With partial offload or on
///    the CPU, the smallest of the preferred ones, because speed there falls
///    with every extra byte per token.
pub fn pick_best<'a>(estimates: &'a [Estimate], quants: &[&Quant]) -> Option<&'a Estimate> {
    let pref = |e: &Estimate| {
        quants
            .iter()
            .find(|q| q.name == e.quant)
            .map(|q| q.preference())
            .unwrap_or(2)
    };
    let runnable: Vec<&Estimate> = estimates.iter().filter(|e| e.verdict.runs()).collect();
    let best_pref = runnable.iter().map(|e| pref(e)).min()?;
    runnable
        .into_iter()
        .filter(|e| pref(e) == best_pref)
        .min_by(|a, b| {
            let key = |e: &Estimate| (e.verdict, e.tight.is_some());
            key(a).cmp(&key(b)).then_with(|| {
                let ord = a
                    .bits
                    .partial_cmp(&b.bits)
                    .unwrap_or(std::cmp::Ordering::Equal);
                if a.verdict == Verdict::Gpu {
                    ord.reverse()
                } else {
                    ord
                }
            })
        })
}

pub fn evaluate(c: &Catalog, m: &Model, s: &Settings, b: &Budget) -> ModelFit {
    let quants = c.quants_for(m);
    let estimates: Vec<Estimate> = quants
        .iter()
        .map(|q| estimate(m, q, s, &c.estimate, b))
        .collect();
    let best = pick_best(&estimates, &quants).cloned();
    ModelFit {
        id: m.id.clone(),
        name: m.name.clone(),
        family: m.family.clone(),
        params_b: m.params_b,
        active_params_b: m.active_params_b,
        max_context: m.context,
        ollama: m.ollama.clone(),
        tags: m.tags.clone(),
        verdict: best
            .as_ref()
            .map(|e| e.verdict)
            .unwrap_or(Verdict::TooLarge),
        best,
        estimates,
    }
}

/// Evaluates at one fixed quantization (`--quant`). `None` if the model
/// does not offer it.
pub fn evaluate_at(
    c: &Catalog,
    m: &Model,
    q: &Quant,
    s: &Settings,
    b: &Budget,
) -> Option<ModelFit> {
    if !c.quants_for(m).iter().any(|x| x.name == q.name) {
        return None;
    }
    let e = estimate(m, q, s, &c.estimate, b);
    let mut fit = evaluate(c, m, s, b);
    fit.verdict = e.verdict;
    fit.best = e.verdict.runs().then(|| e.clone());
    fit.estimates = vec![e];
    Some(fit)
}

/// The short list for the default view: for each family and main purpose
/// (first tag), one model. A better verdict wins, then a recommended
/// quality over a fallback quantization, then a comfortable fit over a
/// tight one, then the larger model. Sorted the same way.
pub fn recommend(fits: &[ModelFit]) -> Vec<&ModelFit> {
    let mut picked: Vec<&ModelFit> = Vec::new();
    for f in fits.iter().filter(|f| f.verdict.runs()) {
        let key = |x: &ModelFit| {
            (
                x.family.clone(),
                x.tags.first().cloned().unwrap_or_default(),
            )
        };
        match picked.iter().position(|p| key(p) == key(f)) {
            Some(i) => {
                if rank(f) < rank(picked[i]) {
                    picked[i] = f;
                }
            }
            None => picked.push(f),
        }
    }
    picked.sort_by(|a, b| rank(a).cmp(&rank(b)).then(a.id.cmp(&b.id)));
    picked
}

fn rank(f: &ModelFit) -> (Verdict, u8, bool, std::cmp::Reverse<u64>) {
    let (pref, tight) = match &f.best {
        Some(e) => (
            crate::catalog::quality_preference(&e.quality),
            e.tight.is_some(),
        ),
        None => (3, true),
    };
    (
        f.verdict,
        pref,
        tight,
        std::cmp::Reverse((f.params_b * 1000.0) as u64),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::catalog::Catalog;

    const G: u64 = 1 << 30;

    fn budget(ram: u64, gpu: u64, unified: bool) -> Budget {
        Budget {
            ram_total: ram,
            ram_reserve: 0,
            ram_budget: ram,
            ram_available: None,
            gpu_total: gpu,
            gpu_reserve: 0,
            gpu_budget: gpu,
            gpu_count: usize::from(gpu > 0),
            unified,
        }
    }

    #[test]
    fn weights_formula() {
        // 8.03 B parameters at 4.85 bits = 4.868 GB.
        assert_eq!(weights_bytes(8.03, 4.85), 4_868_187_500);
        assert_eq!(weights_bytes(7.0, 16.0), 14_000_000_000);
        assert_eq!(weights_bytes(1.0, 8.5), 1_062_500_000);
    }

    #[test]
    fn kv_formula_llama3_8b() {
        let c = Catalog::builtin();
        let m = c.find("llama3.1-8b").unwrap();
        // 2 (K,V) * 8 heads * 128 dims * 32 layers * 2 bytes = 128 KiB per token.
        assert_eq!(kv_bytes(m, 1, KvCache::F16), 131_072);
        assert_eq!(kv_bytes(m, 8192, KvCache::F16), G);
        assert_eq!(kv_bytes(m, 8192, KvCache::Q8_0), G / 32 * 17);
        assert_eq!(kv_bytes(m, 8192, KvCache::Q4_0), G / 32 * 9);
    }

    #[test]
    fn kv_formula_latent_attention() {
        let c = Catalog::builtin();
        let m = c.find("deepseek-r1-671b").unwrap();
        // 576 values * 61 layers * 2 bytes per token.
        assert_eq!(kv_bytes(m, 1, KvCache::F16), 576 * 61 * 2);
    }

    #[test]
    fn overhead_formula() {
        let p = EstimateParams::default();
        assert_eq!(overhead_bytes(0, 0, &p), G / 2);
        assert_eq!(overhead_bytes(10 * G, 0, &p), G / 2 + G / 2);
    }

    #[test]
    fn total_is_the_sum_and_context_is_capped() {
        let c = Catalog::builtin();
        let m = c.find("gemma2-9b").unwrap(); // 8k max context
        let q = c.quant("Q4_K_M").unwrap();
        let s = Settings {
            ctx: 32768,
            kv: KvCache::F16,
        };
        let e = estimate(m, q, &s, &c.estimate, &budget(64 * G, 0, false));
        assert_eq!(e.ctx, 8192);
        assert_eq!(
            e.total_bytes,
            e.weights_bytes + e.kv_bytes + e.overhead_bytes
        );
        assert_eq!(e.verdict, Verdict::Cpu);
    }

    #[test]
    fn moe_reads_only_active_weights_per_token() {
        let c = Catalog::builtin();
        let m = c.find("qwen3-30b-a3b").unwrap();
        let q = c.quant("Q4_K_M").unwrap();
        let e = estimate(
            m,
            q,
            &Settings::default(),
            &c.estimate,
            &budget(64 * G, 0, false),
        );
        assert_eq!(e.weights_bytes, weights_bytes(30.5, 4.85));
        assert_eq!(e.bytes_per_token, weights_bytes(3.3, 4.85));
    }

    #[test]
    fn verdict_boundaries() {
        let c = Catalog::builtin();
        let m = c.find("llama3.1-8b").unwrap();
        let q = c.quant("Q4_K_M").unwrap();
        let s = Settings::default();
        let total = estimate(m, q, &s, &c.estimate, &budget(64 * G, 0, false)).total_bytes;

        let at = |ram: u64, gpu: u64| estimate(m, q, &s, &c.estimate, &budget(ram, gpu, false));
        assert_eq!(at(64 * G, total).verdict, Verdict::Gpu);
        assert_eq!(at(64 * G, total).tight, Some(Tight::LittleHeadroom));
        assert_eq!(at(64 * G, total * 2).tight, None);
        let p = at(64 * G, total - 1);
        assert_eq!(p.verdict, Verdict::Partial);
        assert!(p.gpu_share > 0.99 && p.gpu_share < 1.0);
        assert_eq!(at(total, 0).verdict, Verdict::Cpu);
        assert_eq!(at(total - 1, 0).verdict, Verdict::TooLarge);
        // A GPU too small to hold even the KV cache and overhead: CPU.
        assert_eq!(at(64 * G, G).verdict, Verdict::Cpu);
    }

    #[test]
    fn unified_memory_counts_against_ram() {
        let c = Catalog::builtin();
        let m = c.find("llama3.1-8b").unwrap();
        let q = c.quant("Q4_K_M").unwrap();
        let s = Settings::default();
        let e = estimate(m, q, &s, &c.estimate, &budget(16 * G, 10 * G, true));
        assert_eq!(e.verdict, Verdict::Gpu);
        assert_eq!(e.ram_bytes, e.total_bytes);
        let e = estimate(m, q, &s, &c.estimate, &budget(16 * G, 5 * G, true));
        assert_eq!(e.verdict, Verdict::Partial);
        let e = estimate(m, q, &s, &c.estimate, &budget(6 * G, 3 * G, true));
        assert_eq!(e.verdict, Verdict::TooLarge);
    }

    #[test]
    fn tight_when_more_than_available() {
        let c = Catalog::builtin();
        let m = c.find("llama3.2-3b").unwrap();
        let q = c.quant("Q4_K_M").unwrap();
        let mut b = budget(32 * G, 0, false);
        b.ram_available = Some(G);
        let e = estimate(m, q, &Settings::default(), &c.estimate, &b);
        assert_eq!(e.verdict, Verdict::Cpu);
        assert_eq!(e.tight, Some(Tight::ExceedsAvailable));
    }

    #[test]
    fn best_quant_rules() {
        let c = Catalog::builtin();
        let m = c.find("llama3.1-8b").unwrap();
        let s = Settings::default();
        // Big GPU: the highest recommended quality, not F16.
        let f = evaluate(&c, m, &s, &budget(64 * G, 24 * G, false));
        assert_eq!(f.best.as_ref().unwrap().quant, "Q8_0");
        assert_eq!(f.verdict, Verdict::Gpu);
        // CPU only: the smallest preferred quantization.
        let f = evaluate(&c, m, &s, &budget(64 * G, 0, false));
        assert_eq!(f.best.as_ref().unwrap().quant, "Q4_K_M");
        assert_eq!(f.verdict, Verdict::Cpu);
        // An 8 GiB GPU: Q5_K_M fits fully; prefer that over a partial Q8_0.
        let f = evaluate(&c, m, &s, &budget(16 * G, 8 * G, false));
        assert_eq!(f.best.as_ref().unwrap().quant, "Q5_K_M");
        assert_eq!(f.verdict, Verdict::Gpu);
        // Only a low-quality quant fits: it is offered as a fallback.
        let f = evaluate(&c, m, &s, &budget(5 * G, 0, false));
        assert_eq!(f.best.as_ref().unwrap().quality, "low");
        // Nothing fits.
        let f = evaluate(&c, m, &s, &budget(2 * G, 0, false));
        assert!(f.best.is_none());
        assert_eq!(f.verdict, Verdict::TooLarge);
    }

    #[test]
    fn listed_quants_are_respected() {
        let c = Catalog::builtin();
        let m = c.find("gpt-oss-20b").unwrap();
        let f = evaluate(&c, m, &Settings::default(), &budget(32 * G, 16 * G, false));
        assert_eq!(f.best.as_ref().unwrap().quant, "MXFP4");
        assert_eq!(f.estimates.len(), 3);
        let q4 = c.quant("Q4_K_M").unwrap();
        assert!(evaluate_at(&c, m, q4, &Settings::default(), &budget(32 * G, 0, false)).is_none());
    }

    #[test]
    fn recommend_keeps_one_per_family_and_purpose() {
        let c = Catalog::builtin();
        let b = budget(32 * G, 12 * G, false);
        let fits: Vec<_> = c
            .models
            .iter()
            .map(|m| evaluate(&c, m, &Settings::default(), &b))
            .collect();
        let rec = recommend(&fits);
        assert!(!rec.is_empty());
        assert!(rec.windows(2).all(|w| w[0].verdict <= w[1].verdict));
        let mut keys: Vec<_> = rec
            .iter()
            .map(|f| (f.family.clone(), f.tags[0].clone()))
            .collect();
        let n = keys.len();
        keys.dedup();
        keys.sort();
        keys.dedup();
        assert_eq!(keys.len(), n);
        assert!(rec.iter().all(|f| f.verdict.runs()));
    }

    #[test]
    fn budget_from_hardware() {
        use crate::hw::{Gpu, Ram, Vendor};
        let p = EstimateParams::default();
        let gpu = |vram: u64, usable: bool, kind: GpuKind| Gpu {
            name: "g".into(),
            vendor: Vendor::Nvidia,
            kind,
            vram_bytes: Some(vram),
            vram_used_bytes: None,
            driver: None,
            usable,
            source: "t".into(),
        };
        let mut hw = Hardware {
            ram: Some(Ram {
                total_bytes: 32 * G,
                available_bytes: Some(20 * G),
                limit_bytes: None,
                overridden: false,
            }),
            gpus: vec![
                gpu(12 * G, true, GpuKind::Discrete),
                gpu(8 * G, true, GpuKind::Discrete),
                gpu(G / 2, false, GpuKind::Integrated),
            ],
            ..Hardware::default()
        };
        let b = Budget::from_hardware(&hw, &p).unwrap();
        // Reserve: max(2 GiB, 10 % of 32 GiB = 3.2 GiB).
        assert_eq!(b.ram_reserve, (32 * G) / 10);
        assert_eq!(b.gpu_total, 20 * G);
        assert_eq!(b.gpu_budget, 19 * G);
        assert_eq!(b.gpu_count, 2);
        assert!(!b.unified);

        // Small machine: the fixed 2 GiB reserve wins.
        hw.ram.as_mut().unwrap().total_bytes = 8 * G;
        hw.gpus = vec![gpu(6 * G, true, GpuKind::Unified)];
        let b = Budget::from_hardware(&hw, &p).unwrap();
        assert_eq!(b.ram_budget, 6 * G);
        assert!(b.unified);
        assert_eq!(b.gpu_budget, 6 * G);

        // Container limit lowers RAM.
        hw.ram.as_mut().unwrap().limit_bytes = Some(4 * G);
        let b = Budget::from_hardware(&hw, &p).unwrap();
        assert_eq!(b.ram_total, 4 * G);

        hw.ram = None;
        assert!(Budget::from_hardware(&hw, &p).is_none());
    }
}
