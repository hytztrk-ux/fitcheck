//! The model catalog: loading, merging and validation.

use serde::{Deserialize, Serialize};
use std::collections::HashSet;
use std::path::{Path, PathBuf};

/// The catalog compiled into the binary.
pub const BUILTIN: &str = include_str!("../catalog/models.toml");

/// Highest catalog schema this version understands.
pub const SCHEMA: u32 = 1;

#[derive(Debug, Clone, Serialize)]
pub struct Catalog {
    pub updated: Option<String>,
    pub estimate: EstimateParams,
    pub quants: Vec<Quant>,
    pub models: Vec<Model>,
}

/// Assumptions used by the memory estimate. Sizes in GiB.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct EstimateParams {
    pub overhead_gib: f64,
    pub overhead_fraction: f64,
    pub os_reserve_gib: f64,
    pub os_reserve_fraction: f64,
    pub vram_reserve_gib: f64,
}

impl Default for EstimateParams {
    fn default() -> Self {
        EstimateParams {
            overhead_gib: 0.5,
            overhead_fraction: 0.05,
            os_reserve_gib: 2.0,
            os_reserve_fraction: 0.1,
            vram_reserve_gib: 0.5,
        }
    }
}

/// Allowed values of `quality`, worst to best.
pub const QUALITIES: [&str; 6] = ["low", "ok", "good", "high", "near-lossless", "original"];

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Quant {
    pub name: String,
    pub bits: f64,
    pub quality: String,
    /// Only used by models that name it in their `quants` list.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub only_listed: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Model {
    pub id: String,
    pub name: String,
    pub family: String,
    #[serde(default)]
    pub vendor: String,
    /// Total parameters, in billions.
    pub params_b: f64,
    /// Parameters used per token (mixture-of-experts models), in billions.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub active_params_b: Option<f64>,
    /// Maximum context length in tokens.
    pub context: u64,
    pub layers: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kv_heads: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub head_dim: Option<u32>,
    /// K and V values stored per layer and token. Defaults to
    /// `2 * kv_heads * head_dim`; set it directly for other attention types.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kv_values_per_layer: Option<u32>,
    #[serde(default)]
    pub license: String,
    #[serde(default)]
    pub released: String,
    #[serde(default)]
    pub tags: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ollama: Option<String>,
    /// Restricts the quantizations considered for this model.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub quants: Option<Vec<String>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub note: Option<String>,
}

/// 0 = recommended, 1 = fallback, 2 = last resort.
pub fn quality_preference(quality: &str) -> u8 {
    match quality {
        "good" | "high" | "near-lossless" => 0,
        "low" | "ok" => 1,
        _ => 2,
    }
}

impl Quant {
    pub fn preference(&self) -> u8 {
        quality_preference(&self.quality)
    }
}

impl Model {
    /// K and V values per layer and token.
    pub fn kv_values(&self) -> u64 {
        match self.kv_values_per_layer {
            Some(v) => v as u64,
            None => 2 * self.kv_heads.unwrap_or(0) as u64 * self.head_dim.unwrap_or(0) as u64,
        }
    }

    pub fn is_moe(&self) -> bool {
        self.active_params_b.is_some()
    }

    /// Parameters read per generated token, in billions.
    pub fn active_params(&self) -> f64 {
        self.active_params_b.unwrap_or(self.params_b)
    }
}

/// The on-disk layout of a catalog file. Every section is optional so that
/// a user file can contain only the models it adds.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct CatalogFile {
    #[serde(default)]
    schema: Option<u32>,
    #[serde(default)]
    updated: Option<String>,
    #[serde(default)]
    estimate: Option<PartialEstimate>,
    #[serde(default)]
    quant: Vec<Quant>,
    #[serde(default)]
    model: Vec<Model>,
}

#[derive(Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
struct PartialEstimate {
    overhead_gib: Option<f64>,
    overhead_fraction: Option<f64>,
    os_reserve_gib: Option<f64>,
    os_reserve_fraction: Option<f64>,
    vram_reserve_gib: Option<f64>,
}

#[derive(Debug)]
pub struct CatalogError {
    pub source: String,
    pub problems: Vec<String>,
}

impl std::fmt::Display for CatalogError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}:", self.source)?;
        for p in &self.problems {
            write!(f, "\n  - {p}")?;
        }
        Ok(())
    }
}

impl std::error::Error for CatalogError {}

impl Catalog {
    /// The built-in catalog. It is validated by the test suite.
    pub fn builtin() -> Catalog {
        Catalog::parse(BUILTIN, "built-in catalog").expect("the built-in catalog is valid")
    }

    /// Parses and validates a complete catalog.
    pub fn parse(text: &str, source: &str) -> Result<Catalog, CatalogError> {
        let empty = Catalog {
            updated: None,
            estimate: EstimateParams::default(),
            quants: Vec::new(),
            models: Vec::new(),
        };
        let merged = empty.merged(text, source)?;
        merged.validate(source)?;
        Ok(merged)
    }

    /// Returns this catalog with the contents of `text` layered on top:
    /// quantizations and models with an existing name or id are replaced,
    /// new ones are added, and estimate keys that are present override.
    pub fn merged(&self, text: &str, source: &str) -> Result<Catalog, CatalogError> {
        let err = |problems: Vec<String>| CatalogError {
            source: source.to_string(),
            problems,
        };
        let file: CatalogFile = toml::from_str(text).map_err(|e| err(vec![e.to_string()]))?;
        if let Some(s) = file.schema {
            if s > SCHEMA {
                return Err(err(vec![format!(
                    "schema {s} is newer than this fitcheck understands ({SCHEMA}); update fitcheck"
                )]));
            }
        }
        let mut dups = Vec::new();
        let mut seen = HashSet::new();
        for m in &file.model {
            if !seen.insert(m.id.to_ascii_lowercase()) {
                dups.push(format!("model {} is listed twice in this file", m.id));
            }
        }
        let mut seen = HashSet::new();
        for q in &file.quant {
            if !seen.insert(q.name.to_ascii_lowercase()) {
                dups.push(format!("quant {} is listed twice in this file", q.name));
            }
        }
        if !dups.is_empty() {
            return Err(err(dups));
        }
        let mut out = self.clone();
        if file.updated.is_some() && self.models.is_empty() {
            out.updated = file.updated;
        }
        if let Some(e) = file.estimate {
            let p = &mut out.estimate;
            macro_rules! set {
                ($($f:ident),*) => { $( if let Some(v) = e.$f { p.$f = v; } )* };
            }
            set!(
                overhead_gib,
                overhead_fraction,
                os_reserve_gib,
                os_reserve_fraction,
                vram_reserve_gib
            );
        }
        for q in file.quant {
            match out
                .quants
                .iter_mut()
                .find(|x| x.name.eq_ignore_ascii_case(&q.name))
            {
                Some(slot) => *slot = q,
                None => out.quants.push(q),
            }
        }
        out.quants.sort_by(|a, b| {
            a.bits
                .partial_cmp(&b.bits)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        for m in file.model {
            match out
                .models
                .iter_mut()
                .find(|x| x.id.eq_ignore_ascii_case(&m.id))
            {
                Some(slot) => *slot = m,
                None => out.models.push(m),
            }
        }
        Ok(out)
    }

    /// Merges a file from disk and validates the result.
    pub fn merge_file(&self, path: &Path) -> Result<Catalog, CatalogError> {
        let source = path.display().to_string();
        let text = std::fs::read_to_string(path).map_err(|e| CatalogError {
            source: source.clone(),
            problems: vec![e.to_string()],
        })?;
        let merged = self.merged(&text, &source)?;
        merged.validate(&source)?;
        Ok(merged)
    }

    /// Checks every entry and reports all problems at once.
    pub fn validate(&self, source: &str) -> Result<(), CatalogError> {
        let mut p = Vec::new();
        let e = &self.estimate;
        for (name, v, lo, hi) in [
            ("estimate.overhead_gib", e.overhead_gib, 0.0, 64.0),
            ("estimate.overhead_fraction", e.overhead_fraction, 0.0, 1.0),
            ("estimate.os_reserve_gib", e.os_reserve_gib, 0.0, 64.0),
            (
                "estimate.os_reserve_fraction",
                e.os_reserve_fraction,
                0.0,
                0.9,
            ),
            ("estimate.vram_reserve_gib", e.vram_reserve_gib, 0.0, 16.0),
        ] {
            if !(v.is_finite() && v >= lo && v <= hi) {
                p.push(format!("{name} = {v} is outside {lo}..={hi}"));
            }
        }
        if self.quants.is_empty() {
            p.push("no [[quant]] entries".into());
        }
        let mut qnames = HashSet::new();
        for q in &self.quants {
            if q.name.trim().is_empty() {
                p.push("a quant has an empty name".into());
            }
            if !qnames.insert(q.name.to_ascii_lowercase()) {
                p.push(format!("quant {} is listed twice", q.name));
            }
            if !(q.bits.is_finite() && q.bits > 0.5 && q.bits <= 32.0) {
                p.push(format!(
                    "quant {}: bits = {} is outside 0.5..=32",
                    q.name, q.bits
                ));
            }
            if !QUALITIES.contains(&q.quality.as_str()) {
                p.push(format!(
                    "quant {}: quality = {:?} must be one of {}",
                    q.name,
                    q.quality,
                    QUALITIES.join(", ")
                ));
            }
        }
        if self.models.is_empty() {
            p.push("no [[model]] entries".into());
        }
        let mut ids = HashSet::new();
        for m in &self.models {
            let id = if m.id.is_empty() { "(empty id)" } else { &m.id };
            if m.id.is_empty()
                || !m
                    .id
                    .chars()
                    .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || "-._".contains(c))
            {
                p.push(format!(
                    "model {id}: id must use lowercase letters, digits, '-', '.' or '_'"
                ));
            }
            if !ids.insert(m.id.to_ascii_lowercase()) {
                p.push(format!("model {id} is listed twice"));
            }
            if m.name.trim().is_empty() {
                p.push(format!("model {id}: name is empty"));
            }
            if m.family.trim().is_empty() {
                p.push(format!("model {id}: family is empty"));
            }
            if !(m.params_b.is_finite() && m.params_b > 0.0 && m.params_b <= 5000.0) {
                p.push(format!(
                    "model {id}: params_b = {} is not plausible",
                    m.params_b
                ));
            }
            if let Some(a) = m.active_params_b {
                if !(a.is_finite() && a > 0.0 && a <= m.params_b) {
                    p.push(format!(
                        "model {id}: active_params_b = {a} must be > 0 and <= params_b"
                    ));
                }
            }
            if m.context < 512 {
                p.push(format!("model {id}: context = {} is too small", m.context));
            }
            if m.layers == 0 || m.layers > 1000 {
                p.push(format!(
                    "model {id}: layers = {} is not plausible",
                    m.layers
                ));
            }
            match (m.kv_values_per_layer, m.kv_heads, m.head_dim) {
                (Some(0), _, _) => p.push(format!("model {id}: kv_values_per_layer must be > 0")),
                (Some(_), _, _) => {}
                (None, Some(h), Some(d)) if h > 0 && d > 0 => {}
                _ => p.push(format!(
                    "model {id}: needs kv_heads and head_dim (both > 0), or kv_values_per_layer"
                )),
            }
            if let Some(list) = &m.quants {
                if list.is_empty() {
                    p.push(format!("model {id}: quants is an empty list"));
                }
                for q in list {
                    if !qnames.contains(&q.to_ascii_lowercase()) {
                        p.push(format!("model {id}: unknown quant {q}"));
                    }
                }
            }
        }
        if p.is_empty() {
            Ok(())
        } else {
            Err(CatalogError {
                source: source.to_string(),
                problems: p,
            })
        }
    }

    /// The quantizations that apply to a model, lowest bits first.
    pub fn quants_for<'a>(&'a self, m: &Model) -> Vec<&'a Quant> {
        match &m.quants {
            Some(list) => self
                .quants
                .iter()
                .filter(|q| list.iter().any(|n| n.eq_ignore_ascii_case(&q.name)))
                .collect(),
            None => self.quants.iter().filter(|q| !q.only_listed).collect(),
        }
    }

    pub fn quant(&self, name: &str) -> Option<&Quant> {
        self.quants
            .iter()
            .find(|q| q.name.eq_ignore_ascii_case(name))
    }

    /// Finds a model by id, Ollama tag or name (case-insensitive).
    pub fn find(&self, query: &str) -> Option<&Model> {
        let q = query.trim().to_ascii_lowercase();
        let q_tag = q.strip_suffix(":latest").unwrap_or(&q);
        self.models
            .iter()
            .find(|m| m.id == q)
            .or_else(|| {
                self.models.iter().find(|m| {
                    m.ollama.as_deref().map(str::to_ascii_lowercase).as_deref() == Some(q_tag)
                })
            })
            .or_else(|| {
                self.models
                    .iter()
                    .find(|m| m.name.to_ascii_lowercase() == q)
            })
    }

    /// Up to `n` model ids that look similar to `query`.
    pub fn suggest(&self, query: &str, n: usize) -> Vec<&str> {
        let q = normalize(query);
        let mut scored: Vec<(usize, &str)> = self
            .models
            .iter()
            .map(|m| {
                let id = normalize(&m.id);
                let name = normalize(&m.name);
                let score = if !q.is_empty() && (id.contains(&q) || name.contains(&q)) {
                    0
                } else {
                    edit_distance(&q, &id)
                };
                (score, m.id.as_str())
            })
            .collect();
        scored.sort();
        let limit = (q.len() / 2).max(3);
        scored
            .into_iter()
            .filter(|(s, _)| *s <= limit)
            .take(n)
            .map(|(_, id)| id)
            .collect()
    }
}

fn normalize(s: &str) -> String {
    s.to_ascii_lowercase()
        .chars()
        .filter(|c| c.is_ascii_alphanumeric() || *c == '.')
        .collect()
}

fn edit_distance(a: &str, b: &str) -> usize {
    let a: Vec<char> = a.chars().collect();
    let b: Vec<char> = b.chars().collect();
    let mut prev: Vec<usize> = (0..=b.len()).collect();
    for i in 1..=a.len() {
        let mut cur = vec![i; b.len() + 1];
        for j in 1..=b.len() {
            let cost = usize::from(a[i - 1] != b[j - 1]);
            cur[j] = (prev[j] + 1).min(cur[j - 1] + 1).min(prev[j - 1] + cost);
        }
        prev = cur;
    }
    prev[b.len()]
}

/// Where fitcheck looks for a user catalog when `--catalog` is not given.
pub fn user_catalog_path() -> Option<PathBuf> {
    let env = |k: &str| {
        std::env::var_os(k)
            .filter(|v| !v.is_empty())
            .map(PathBuf::from)
    };
    let base = if cfg!(windows) {
        env("APPDATA")
    } else if cfg!(target_os = "macos") {
        env("HOME").map(|h| h.join("Library").join("Application Support"))
    } else {
        env("XDG_CONFIG_HOME").or_else(|| env("HOME").map(|h| h.join(".config")))
    };
    base.map(|b| b.join("fitcheck").join("catalog.toml"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn builtin_catalog_is_valid_and_complete() {
        let c = Catalog::parse(BUILTIN, "built-in").unwrap_or_else(|e| panic!("{e}"));
        assert!(c.models.len() >= 40, "{} models", c.models.len());
        assert!(c.quant("Q4_K_M").is_some());
        for m in &c.models {
            assert!(m.kv_values() > 0, "{}", m.id);
            assert!(!c.quants_for(m).is_empty(), "{}", m.id);
            assert!(
                m.released.len() == 7,
                "{}: released should be YYYY-MM",
                m.id
            );
            assert!(!m.license.is_empty(), "{}", m.id);
            if m.tags.iter().any(|t| t == "moe") {
                assert!(m.is_moe(), "{} is tagged moe without active_params_b", m.id);
            }
        }
        // Ollama tags are unique.
        let mut tags = HashSet::new();
        for t in c.models.iter().filter_map(|m| m.ollama.as_deref()) {
            assert!(tags.insert(t), "duplicate ollama tag {t}");
        }
    }

    #[test]
    fn quants_are_sorted_and_only_listed_ones_are_hidden() {
        let c = Catalog::builtin();
        assert!(c.quants.windows(2).all(|w| w[0].bits <= w[1].bits));
        let llama = c.find("llama3.1-8b").unwrap();
        assert!(c.quants_for(llama).iter().all(|q| q.name != "MXFP4"));
        let oss = c.find("gpt-oss:20b").unwrap();
        let names: Vec<_> = c.quants_for(oss).iter().map(|q| q.name.as_str()).collect();
        assert_eq!(names, ["MXFP4", "Q8_0", "F16"]);
    }

    #[test]
    fn find_by_id_tag_and_name() {
        let c = Catalog::builtin();
        assert_eq!(c.find("LLAMA3.1-8B").unwrap().id, "llama3.1-8b");
        assert_eq!(c.find("qwen3:30b").unwrap().id, "qwen3-30b-a3b");
        assert_eq!(c.find("Gemma 3 12B Instruct").unwrap().id, "gemma3-12b");
        assert!(c.find("no-such-model").is_none());
        assert!(c.suggest("llama3-8b", 3).contains(&"llama3.1-8b"));
        for id in c.suggest("qwen", 5) {
            let m = c.find(id).unwrap();
            assert!(m.id.contains("qwen") || m.name.contains("Qwen"), "{id}");
        }
    }

    #[test]
    fn user_file_overrides_and_adds() {
        let c = Catalog::builtin();
        let n = c.models.len();
        let user = r#"
            [estimate]
            overhead_gib = 1.0

            [[quant]]
            name = "IQ4_XS"
            bits = 4.3
            quality = "good"

            [[model]]
            id = "llama3.1-8b"
            name = "Llama 3.1 8B (my notes)"
            family = "llama"
            params_b = 8.03
            context = 131072
            layers = 32
            kv_heads = 8
            head_dim = 128

            [[model]]
            id = "my-model-3b"
            name = "My model 3B"
            family = "custom"
            params_b = 3.0
            context = 8192
            layers = 26
            kv_values_per_layer = 2048
        "#;
        let m = c.merged(user, "user").unwrap();
        m.validate("user").unwrap();
        assert_eq!(m.models.len(), n + 1);
        assert_eq!(
            m.find("llama3.1-8b").unwrap().name,
            "Llama 3.1 8B (my notes)"
        );
        assert_eq!(m.estimate.overhead_gib, 1.0);
        assert_eq!(m.estimate.os_reserve_gib, c.estimate.os_reserve_gib);
        assert!(m.quant("iq4_xs").is_some());
        assert_eq!(m.find("my-model-3b").unwrap().kv_values(), 2048);
    }

    #[test]
    fn example_user_catalog_is_valid() {
        let c = Catalog::builtin();
        let m = c
            .merged(include_str!("../catalog.example.toml"), "example")
            .unwrap_or_else(|e| panic!("{e}"));
        m.validate("example").unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(m.models.len(), c.models.len() + 1);
        assert!(m.find("my-finetune:8b").is_some());
    }

    #[test]
    fn validation_reports_every_problem() {
        let bad = r#"
            [[quant]]
            name = "Q4"
            bits = 40
            quality = "fine"

            [[model]]
            id = "Bad Id"
            name = ""
            family = "x"
            params_b = -1
            active_params_b = 5
            context = 100
            layers = 0
            quants = ["Q9"]

            [[model]]
            id = "dup"
            name = "a"
            family = "x"
            params_b = 1
            context = 4096
            layers = 4
            kv_heads = 1
            head_dim = 64

            [[model]]
            id = "dup"
            name = "b"
            family = "x"
            params_b = 1
            context = 4096
            layers = 4
            kv_heads = 1
            head_dim = 64
        "#;
        let e = Catalog::parse(bad, "bad.toml").unwrap_err();
        assert_eq!(e.problems, ["model dup is listed twice in this file"]);
        let bad = bad.replacen("id = \"dup\"", "id = \"dup2\"", 1);
        let e = Catalog::parse(&bad, "bad.toml").unwrap_err();
        let all = e.problems.join("\n");
        for needle in [
            "bits = 40",
            "quality = \"fine\"",
            "id must use",
            "name is empty",
            "params_b = -1",
            "active_params_b",
            "context = 100",
            "layers = 0",
            "needs kv_heads",
            "unknown quant Q9",
        ] {
            assert!(all.contains(needle), "missing {needle:?} in\n{all}");
        }
    }

    #[test]
    fn unknown_keys_and_newer_schema_are_rejected() {
        let e = Catalog::parse("schema = 99\n", "x").unwrap_err();
        assert!(e.problems[0].contains("newer"));
        let e = Catalog::parse("[[model]]\nid = \"a\"\nsize = 3\n", "x").unwrap_err();
        assert!(e.problems[0].contains("unknown field"), "{e}");
    }
}
