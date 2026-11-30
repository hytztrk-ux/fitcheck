//! `fitcheck bench`: measures generation speed against a running local
//! runtime (Ollama, or any server with an OpenAI-compatible
//! `/v1/chat/completions` endpoint such as llama.cpp's server or LM Studio).

use serde::Serialize;
use serde_json::{json, Value};
use std::io::{BufRead, BufReader};
use std::time::{Duration, Instant};

/// Where fitcheck looks when `--url` is not given, in this order.
pub const DEFAULT_URLS: [(&str, &str); 3] = [
    ("http://127.0.0.1:11434", "Ollama"),
    ("http://127.0.0.1:8080", "llama.cpp server"),
    ("http://127.0.0.1:1234", "LM Studio"),
];

pub const DEFAULT_PROMPT: &str =
    "Write a detailed, multi-paragraph description of how a lighthouse \
works, from the light source and the lens to the daily routine of its keeper.";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Api {
    Ollama,
    Openai,
}

impl Api {
    pub fn parse(s: &str) -> Option<Api> {
        match s.to_ascii_lowercase().as_str() {
            "ollama" => Some(Api::Ollama),
            "openai" | "openai-compatible" | "llamacpp" | "llama.cpp" | "lmstudio" => {
                Some(Api::Openai)
            }
            _ => None,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Api::Ollama => "Ollama API",
            Api::Openai => "OpenAI-compatible API",
        }
    }
}

#[derive(Debug, Clone)]
pub struct Config {
    /// Base URL; `None` tries [`DEFAULT_URLS`].
    pub url: Option<String>,
    pub api: Option<Api>,
    pub model: Option<String>,
    pub prompt: String,
    pub max_tokens: u32,
    pub runs: u32,
    pub warmup: bool,
    pub timeout: Duration,
    pub api_key: Option<String>,
}

impl Default for Config {
    fn default() -> Self {
        Config {
            url: None,
            api: None,
            model: None,
            prompt: DEFAULT_PROMPT.to_string(),
            max_tokens: 128,
            runs: 3,
            warmup: true,
            timeout: Duration::from_secs(300),
            api_key: None,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum BenchError {
    Https,
    Unreachable {
        url: String,
        detail: String,
    },
    NoServer,
    NotRecognized {
        url: String,
    },
    Http {
        status: u16,
        message: String,
    },
    NoModels,
    PickModel {
        available: Vec<String>,
    },
    ModelNotFound {
        model: String,
        available: Vec<String>,
    },
    Protocol(String),
    NoTokens,
}

impl std::fmt::Display for BenchError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            BenchError::Https => {
                f.write_str("https URLs are not supported; local runtimes listen on http")
            }
            BenchError::Unreachable { url, detail } => write!(f, "could not reach {url}: {detail}"),
            BenchError::NoServer => f.write_str("no local runtime found"),
            BenchError::NotRecognized { url } => write!(
                f,
                "{url} does not look like Ollama or an OpenAI-compatible server"
            ),
            BenchError::Http { status, message } => {
                write!(f, "server answered HTTP {status}: {message}")
            }
            BenchError::NoModels => f.write_str("the server has no models"),
            BenchError::PickModel { available } => {
                write!(f, "choose a model with --model: {}", available.join(", "))
            }
            BenchError::ModelNotFound { model, .. } => {
                write!(f, "model {model} not found on the server")
            }
            BenchError::Protocol(s) => write!(f, "unexpected response: {s}"),
            BenchError::NoTokens => f.write_str("the server returned no tokens"),
        }
    }
}

impl std::error::Error for BenchError {}

/// Where the token count of a run comes from.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum TokenSource {
    /// Reported by the server (Ollama eval_count, OpenAI usage, llama.cpp timings).
    Server,
    /// Counted streamed chunks; usually one token each, not guaranteed.
    Chunks,
}

/// Where a generation rate comes from.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum RateSource {
    /// The server's own timing (Ollama eval_duration, llama.cpp timings).
    Server,
    /// Measured by fitcheck between the first and the last streamed token.
    Stream,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct RunResult {
    /// Time from sending the request to the first generated text.
    pub ttft_ms: f64,
    /// Time from sending the request to the end of the response.
    pub total_ms: f64,
    pub prompt_tokens: Option<u64>,
    pub completion_tokens: u64,
    pub token_source: TokenSource,
    /// Generation speed, tokens per second. From server timings when
    /// available, otherwise measured from the stream.
    pub gen_tps: f64,
    pub gen_tps_source: RateSource,
    /// Generation speed measured by fitcheck from the stream.
    pub client_gen_tps: Option<f64>,
    /// Prompt processing speed reported by the server.
    pub prompt_tps: Option<f64>,
    /// Model load time reported by the server (Ollama).
    pub load_ms: Option<f64>,
}

#[derive(Debug, Clone, Serialize)]
pub struct Report {
    pub url: String,
    pub api: Api,
    pub model: String,
    pub prompt_chars: usize,
    pub max_tokens: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub warmup: Option<RunResult>,
    pub runs: Vec<RunResult>,
    pub median_gen_tps: f64,
    pub median_ttft_ms: f64,
    pub median_prompt_tps: Option<f64>,
}

/// Progress events, so the caller can print as results come in.
pub enum Event<'a> {
    Connected {
        url: &'a str,
        api: Api,
        model: &'a str,
    },
    WarmupDone(&'a RunResult),
    RunDone {
        index: u32,
        result: &'a RunResult,
    },
}

pub fn agent(timeout: Duration) -> ureq::Agent {
    ureq::Agent::config_builder()
        // Local runtimes are never behind a proxy; ignore HTTP(S)_PROXY.
        .proxy(None)
        .http_status_as_error(false)
        .timeout_connect(Some(Duration::from_secs(3)))
        .timeout_global(Some(timeout))
        .max_redirects(0)
        .user_agent(concat!("fitcheck/", env!("CARGO_PKG_VERSION")))
        .build()
        .into()
}

/// Strips a trailing slash and `/v1`, adds `http://` if missing.
pub fn normalize_url(url: &str) -> Result<String, BenchError> {
    let u = url.trim();
    if u.to_ascii_lowercase().starts_with("https://") {
        return Err(BenchError::Https);
    }
    let mut u = if u.contains("://") {
        u.to_string()
    } else {
        format!("http://{u}")
    };
    while u.ends_with('/') {
        u.pop();
    }
    if let Some(s) = u.strip_suffix("/v1") {
        u = s.to_string();
    }
    Ok(u)
}

fn get_json(agent: &ureq::Agent, url: &str, key: Option<&str>) -> Result<(u16, Value), BenchError> {
    let mut req = agent.get(url);
    if let Some(k) = key {
        req = req.header("Authorization", &format!("Bearer {k}"));
    }
    let resp = req.call().map_err(|e| unreachable(url, e))?;
    let status = resp.status().as_u16();
    let text = resp
        .into_body()
        .read_to_string()
        .map_err(|e| BenchError::Protocol(e.to_string()))?;
    Ok((status, serde_json::from_str(&text).unwrap_or(Value::Null)))
}

fn unreachable(url: &str, e: ureq::Error) -> BenchError {
    let detail = match &e {
        ureq::Error::Io(io) if io.kind() == std::io::ErrorKind::ConnectionRefused => {
            "connection refused".to_string()
        }
        ureq::Error::ConnectionFailed => "connection failed".to_string(),
        ureq::Error::HostNotFound => "host not found".to_string(),
        ureq::Error::Timeout(_) => "timed out".to_string(),
        other => other.to_string(),
    };
    BenchError::Unreachable {
        url: url.to_string(),
        detail,
    }
}

/// Models offered by an Ollama server.
fn ollama_models(v: &Value) -> Option<Vec<String>> {
    let list = v.get("models")?.as_array()?;
    Some(
        list.iter()
            .filter_map(|m| m.get("name").or_else(|| m.get("model"))?.as_str())
            .map(String::from)
            .collect(),
    )
}

/// Models offered by an OpenAI-compatible server.
fn openai_models(v: &Value) -> Option<Vec<String>> {
    let list = v.get("data")?.as_array()?;
    Some(
        list.iter()
            .filter_map(|m| m.get("id")?.as_str())
            .map(String::from)
            .collect(),
    )
}

/// Finds out which API a server speaks and which models it has.
pub fn probe(
    agent: &ureq::Agent,
    base: &str,
    api: Option<Api>,
    key: Option<&str>,
) -> Result<(Api, Vec<String>), BenchError> {
    if api != Some(Api::Openai) {
        let url = format!("{base}/api/tags");
        let (status, v) = get_json(agent, &url, key)?;
        if status == 200 {
            if let Some(m) = ollama_models(&v) {
                return Ok((Api::Ollama, m));
            }
        }
        if api == Some(Api::Ollama) {
            return Err(BenchError::NotRecognized { url: base.into() });
        }
    }
    let url = format!("{base}/v1/models");
    let (status, v) = get_json(agent, &url, key)?;
    if status == 401 || status == 403 {
        return Err(BenchError::Http {
            status,
            message: error_message(&v).unwrap_or_else(|| "unauthorized; use --api-key".into()),
        });
    }
    match openai_models(&v) {
        Some(m) if status == 200 => Ok((Api::Openai, m)),
        _ => Err(BenchError::NotRecognized { url: base.into() }),
    }
}

fn error_message(v: &Value) -> Option<String> {
    let e = v.get("error")?;
    e.as_str()
        .map(String::from)
        .or_else(|| e.get("message")?.as_str().map(String::from))
}

/// Matches the requested model against the server's list. Ollama names
/// without a tag mean `:latest`.
pub fn resolve_model(wanted: Option<&str>, available: &[String]) -> Result<String, BenchError> {
    match wanted {
        None => match available {
            [] => Err(BenchError::NoModels),
            [one] => Ok(one.clone()),
            _ => Err(BenchError::PickModel {
                available: available.to_vec(),
            }),
        },
        Some(w) => {
            let found = available.iter().find(|a| *a == w).or_else(|| {
                available.iter().find(|a| {
                    a.eq_ignore_ascii_case(w)
                        || a.strip_suffix(":latest")
                            .is_some_and(|s| s.eq_ignore_ascii_case(w))
                })
            });
            match found {
                Some(f) => Ok(f.clone()),
                // Some servers list nothing useful (or one alias) but accept any
                // name; let the server decide when the list is empty.
                None if available.is_empty() => Ok(w.to_string()),
                None => Err(BenchError::ModelNotFound {
                    model: w.to_string(),
                    available: available.to_vec(),
                }),
            }
        }
    }
}

/// One timed request.
pub fn run_once(
    agent: &ureq::Agent,
    base: &str,
    api: Api,
    model: &str,
    prompt: &str,
    max_tokens: u32,
    key: Option<&str>,
) -> Result<RunResult, BenchError> {
    let (url, body) = match api {
        Api::Ollama => (
            format!("{base}/api/generate"),
            json!({
                "model": model,
                "prompt": prompt,
                "stream": true,
                "options": { "num_predict": max_tokens },
            }),
        ),
        Api::Openai => (
            format!("{base}/v1/chat/completions"),
            json!({
                "model": model,
                "messages": [{ "role": "user", "content": prompt }],
                "stream": true,
                "max_tokens": max_tokens,
                "stream_options": { "include_usage": true },
            }),
        ),
    };
    let mut req = agent.post(&url).header("Content-Type", "application/json");
    if let Some(k) = key {
        req = req.header("Authorization", &format!("Bearer {k}"));
    }
    let start = Instant::now();
    let resp = req
        .send(body.to_string())
        .map_err(|e| unreachable(&url, e))?;
    let status = resp.status().as_u16();
    if status != 200 {
        let text = resp.into_body().read_to_string().unwrap_or_default();
        let v: Value = serde_json::from_str(&text).unwrap_or(Value::Null);
        let message = error_message(&v).unwrap_or_else(|| text.trim().chars().take(300).collect());
        if status == 404 && message.to_ascii_lowercase().contains("not found") {
            return Err(BenchError::ModelNotFound {
                model: model.to_string(),
                available: Vec::new(),
            });
        }
        return Err(BenchError::Http { status, message });
    }
    let reader = BufReader::new(resp.into_body().into_reader());
    let mut acc = Accumulator::new(start);
    for line in reader.lines() {
        let line = line.map_err(|e| BenchError::Protocol(e.to_string()))?;
        let done = match api {
            Api::Ollama => acc.ollama_line(&line)?,
            Api::Openai => acc.sse_line(&line)?,
        };
        if done {
            break;
        }
    }
    acc.finish()
}

/// Collects timings while a response streams in.
struct Accumulator {
    start: Instant,
    first: Option<Instant>,
    last: Option<Instant>,
    chunks: u64,
    server_tokens: Option<u64>,
    prompt_tokens: Option<u64>,
    server_gen_tps: Option<f64>,
    prompt_tps: Option<f64>,
    load_ms: Option<f64>,
}

impl Accumulator {
    fn new(start: Instant) -> Self {
        Accumulator {
            start,
            first: None,
            last: None,
            chunks: 0,
            server_tokens: None,
            prompt_tokens: None,
            server_gen_tps: None,
            prompt_tps: None,
            load_ms: None,
        }
    }

    fn text_arrived(&mut self) {
        let now = Instant::now();
        self.first.get_or_insert(now);
        self.last = Some(now);
        self.chunks += 1;
    }

    /// One NDJSON line from Ollama's /api/generate. Returns true when done.
    fn ollama_line(&mut self, line: &str) -> Result<bool, BenchError> {
        let line = line.trim();
        if line.is_empty() {
            return Ok(false);
        }
        let v: Value = serde_json::from_str(line)
            .map_err(|_| BenchError::Protocol(line.chars().take(200).collect()))?;
        if let Some(e) = error_message(&v) {
            return Err(BenchError::Http {
                status: 200,
                message: e,
            });
        }
        let text = |k: &str| {
            v.get(k)
                .and_then(Value::as_str)
                .is_some_and(|s| !s.is_empty())
        };
        if text("response") || text("thinking") {
            self.text_arrived();
        }
        if v.get("done").and_then(Value::as_bool) == Some(true) {
            let num = |k: &str| v.get(k).and_then(Value::as_f64);
            if let Some(n) = num("eval_count") {
                self.server_tokens = Some(n as u64);
                if let Some(d) = num("eval_duration").filter(|d| *d > 0.0) {
                    self.server_gen_tps = Some(n / (d / 1e9));
                }
            }
            if let Some(n) = num("prompt_eval_count") {
                self.prompt_tokens = Some(n as u64);
                if let Some(d) = num("prompt_eval_duration").filter(|d| *d > 0.0) {
                    self.prompt_tps = Some(n / (d / 1e9));
                }
            }
            self.load_ms = num("load_duration").map(|d| d / 1e6);
            return Ok(true);
        }
        Ok(false)
    }

    /// One server-sent-events line from /v1/chat/completions.
    fn sse_line(&mut self, line: &str) -> Result<bool, BenchError> {
        let Some(data) = line.strip_prefix("data:") else {
            return Ok(false);
        };
        let data = data.trim();
        if data == "[DONE]" {
            return Ok(true);
        }
        let v: Value = serde_json::from_str(data)
            .map_err(|_| BenchError::Protocol(data.chars().take(200).collect()))?;
        if let Some(e) = error_message(&v) {
            return Err(BenchError::Http {
                status: 200,
                message: e,
            });
        }
        if let Some(delta) = v.pointer("/choices/0/delta") {
            let has = |k: &str| {
                delta
                    .get(k)
                    .and_then(Value::as_str)
                    .is_some_and(|s| !s.is_empty())
            };
            if has("content") || has("reasoning_content") || has("reasoning") {
                self.text_arrived();
            }
        }
        if let Some(u) = v.get("usage").filter(|u| u.is_object()) {
            if let Some(n) = u.get("completion_tokens").and_then(Value::as_u64) {
                self.server_tokens = Some(n);
            }
            if let Some(n) = u.get("prompt_tokens").and_then(Value::as_u64) {
                self.prompt_tokens = Some(n);
            }
        }
        // llama.cpp's server adds its own timings to the last chunk.
        if let Some(t) = v.get("timings").filter(|t| t.is_object()) {
            if let Some(x) = t.get("predicted_per_second").and_then(Value::as_f64) {
                self.server_gen_tps = Some(x);
            }
            if let Some(x) = t.get("prompt_per_second").and_then(Value::as_f64) {
                self.prompt_tps = Some(x);
            }
            if let Some(n) = t.get("predicted_n").and_then(Value::as_u64) {
                self.server_tokens.get_or_insert(n);
            }
            if let Some(n) = t.get("prompt_n").and_then(Value::as_u64) {
                self.prompt_tokens.get_or_insert(n);
            }
        }
        Ok(false)
    }

    fn finish(self) -> Result<RunResult, BenchError> {
        let end = Instant::now();
        let (Some(first), Some(last)) = (self.first, self.last) else {
            return Err(BenchError::NoTokens);
        };
        let ms = |d: Duration| d.as_secs_f64() * 1000.0;
        let (tokens, source) = match self.server_tokens {
            Some(n) if n > 0 => (n, TokenSource::Server),
            _ => (self.chunks, TokenSource::Chunks),
        };
        let span = last.duration_since(first).as_secs_f64();
        // The first token is the end of the time-to-first-token phase; the
        // rate covers the tokens after it.
        let client = (tokens > 1 && span > 0.0).then(|| (tokens - 1) as f64 / span);
        let (gen_tps, gen_src) = match (self.server_gen_tps, client) {
            (Some(s), _) => (s, RateSource::Server),
            (None, Some(c)) => (c, RateSource::Stream),
            (None, None) => (0.0, RateSource::Stream),
        };
        Ok(RunResult {
            ttft_ms: ms(first.duration_since(self.start)),
            total_ms: ms(end.duration_since(self.start)),
            prompt_tokens: self.prompt_tokens,
            completion_tokens: tokens,
            token_source: source,
            gen_tps,
            gen_tps_source: gen_src,
            client_gen_tps: client,
            prompt_tps: self.prompt_tps,
            load_ms: self.load_ms,
        })
    }
}

pub fn median(values: &mut [f64]) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    values.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let n = values.len();
    if n % 2 == 1 {
        values[n / 2]
    } else {
        (values[n / 2 - 1] + values[n / 2]) / 2.0
    }
}

/// Finds the server, resolves the model and runs the benchmark.
pub fn run(cfg: &Config, mut on: impl FnMut(Event)) -> Result<Report, BenchError> {
    let agent = agent(cfg.timeout);
    let key = cfg.api_key.as_deref();
    let (base, api, models) = match &cfg.url {
        Some(u) => {
            let base = normalize_url(u)?;
            let (api, models) = probe(&agent, &base, cfg.api, key)?;
            (base, api, models)
        }
        None => {
            let quick = self::agent(Duration::from_secs(5));
            let mut found = None;
            for (u, _) in DEFAULT_URLS {
                if let Ok((api, models)) = probe(&quick, u, cfg.api, key) {
                    found = Some((u.to_string(), api, models));
                    break;
                }
            }
            found.ok_or(BenchError::NoServer)?
        }
    };
    let model = resolve_model(cfg.model.as_deref(), &models)?;
    on(Event::Connected {
        url: &base,
        api,
        model: &model,
    });

    let warmup = if cfg.warmup {
        let r = run_once(&agent, &base, api, &model, "Hello", 8, key)?;
        on(Event::WarmupDone(&r));
        Some(r)
    } else {
        None
    };

    let mut runs = Vec::new();
    for i in 0..cfg.runs.max(1) {
        let r = run_once(&agent, &base, api, &model, &cfg.prompt, cfg.max_tokens, key)?;
        on(Event::RunDone {
            index: i + 1,
            result: &r,
        });
        runs.push(r);
    }
    let mut gen: Vec<f64> = runs.iter().map(|r| r.gen_tps).collect();
    let mut ttft: Vec<f64> = runs.iter().map(|r| r.ttft_ms).collect();
    let mut ptps: Vec<f64> = runs.iter().filter_map(|r| r.prompt_tps).collect();
    Ok(Report {
        url: base,
        api,
        model,
        prompt_chars: cfg.prompt.chars().count(),
        max_tokens: cfg.max_tokens,
        warmup,
        median_gen_tps: median(&mut gen),
        median_ttft_ms: median(&mut ttft),
        median_prompt_tps: (!ptps.is_empty()).then(|| median(&mut ptps)),
        runs,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn urls_are_normalized() {
        assert_eq!(
            normalize_url("localhost:1234/v1/").unwrap(),
            "http://localhost:1234"
        );
        assert_eq!(
            normalize_url("http://127.0.0.1:11434").unwrap(),
            "http://127.0.0.1:11434"
        );
        assert_eq!(normalize_url("https://x").unwrap_err(), BenchError::Https);
    }

    #[test]
    fn model_resolution() {
        let list = vec!["llama3.2:latest".to_string(), "qwen3:8b".to_string()];
        assert_eq!(
            resolve_model(Some("llama3.2"), &list).unwrap(),
            "llama3.2:latest"
        );
        assert_eq!(resolve_model(Some("QWEN3:8B"), &list).unwrap(), "qwen3:8b");
        assert!(matches!(
            resolve_model(Some("phi4"), &list),
            Err(BenchError::ModelNotFound { .. })
        ));
        assert!(matches!(
            resolve_model(None, &list),
            Err(BenchError::PickModel { .. })
        ));
        assert_eq!(resolve_model(None, &list[..1]).unwrap(), "llama3.2:latest");
        assert_eq!(resolve_model(None, &[]).unwrap_err(), BenchError::NoModels);
        assert_eq!(resolve_model(Some("x"), &[]).unwrap(), "x");
    }

    #[test]
    fn medians() {
        assert_eq!(median(&mut [3.0, 1.0, 2.0]), 2.0);
        assert_eq!(median(&mut [4.0, 1.0, 2.0, 3.0]), 2.5);
        assert_eq!(median(&mut []), 0.0);
    }

    #[test]
    fn ollama_final_line_gives_server_numbers() {
        let mut a = Accumulator::new(Instant::now());
        assert!(!a.ollama_line(r#"{"response":"Hi","done":false}"#).unwrap());
        assert!(!a
            .ollama_line(r#"{"response":" there","done":false}"#)
            .unwrap());
        let done = r#"{"response":"","done":true,"eval_count":50,"eval_duration":2000000000,
            "prompt_eval_count":20,"prompt_eval_duration":100000000,"load_duration":1500000000}"#
            .replace('\n', "");
        assert!(a.ollama_line(&done).unwrap());
        let r = a.finish().unwrap();
        assert_eq!(r.completion_tokens, 50);
        assert_eq!(r.token_source, TokenSource::Server);
        assert!((r.gen_tps - 25.0).abs() < 1e-9);
        assert!((r.prompt_tps.unwrap() - 200.0).abs() < 1e-9);
        assert!((r.load_ms.unwrap() - 1500.0).abs() < 1e-9);
    }

    #[test]
    fn sse_without_usage_counts_chunks() {
        let mut a = Accumulator::new(Instant::now());
        for _ in 0..3 {
            a.sse_line(r#"data: {"choices":[{"delta":{"content":"a"}}]}"#)
                .unwrap();
        }
        a.sse_line(r#"data: {"choices":[{"delta":{}}]}"#).unwrap();
        a.sse_line(": keep-alive").unwrap();
        assert!(a.sse_line("data: [DONE]").unwrap());
        let r = a.finish().unwrap();
        assert_eq!(r.completion_tokens, 3);
        assert_eq!(r.token_source, TokenSource::Chunks);
    }

    #[test]
    fn errors_inside_the_stream_are_reported() {
        let mut a = Accumulator::new(Instant::now());
        let e = a
            .sse_line(r#"data: {"error":{"message":"out of memory"}}"#)
            .unwrap_err();
        assert_eq!(
            e,
            BenchError::Http {
                status: 200,
                message: "out of memory".into()
            }
        );
        let a = Accumulator::new(Instant::now());
        assert_eq!(a.finish().unwrap_err(), BenchError::NoTokens);
    }
}
