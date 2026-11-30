//! A small HTTP server that imitates local runtimes, for the bench tests.

#![allow(dead_code)]

use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::{Arc, Mutex};
use std::time::Duration;

/// One request as the mock saw it.
#[derive(Debug, Clone)]
pub struct Seen {
    pub method: String,
    pub path: String,
    pub headers: Vec<(String, String)>,
    pub body: String,
}

/// What the mock sends back.
pub enum Reply {
    /// A complete JSON (or text) body.
    Full { status: u16, body: String },
    /// A chunked body: (delay before the piece, piece).
    Stream {
        content_type: &'static str,
        pieces: Vec<(Duration, String)>,
    },
}

pub type Handler = dyn Fn(&Seen) -> Reply + Send + Sync;

pub struct Mock {
    pub url: String,
    pub seen: Arc<Mutex<Vec<Seen>>>,
}

impl Mock {
    pub fn start(handler: impl Fn(&Seen) -> Reply + Send + Sync + 'static) -> Mock {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        let seen = Arc::new(Mutex::new(Vec::new()));
        let seen2 = seen.clone();
        let handler: Arc<Handler> = Arc::new(handler);
        std::thread::spawn(move || {
            for stream in listener.incoming().flatten() {
                let seen = seen2.clone();
                let handler = handler.clone();
                std::thread::spawn(move || serve(stream, &*handler, &seen));
            }
        });
        Mock { url, seen }
    }

    pub fn requests(&self) -> Vec<Seen> {
        self.seen.lock().unwrap().clone()
    }
}

fn serve(stream: TcpStream, handler: &Handler, seen: &Mutex<Vec<Seen>>) {
    let mut reader = BufReader::new(stream.try_clone().unwrap());
    let mut out = stream;
    loop {
        let mut line = String::new();
        if reader.read_line(&mut line).unwrap_or(0) == 0 {
            return;
        }
        let mut parts = line.split_whitespace();
        let method = parts.next().unwrap_or("").to_string();
        let path = parts.next().unwrap_or("").to_string();
        let mut headers = Vec::new();
        let mut len = 0usize;
        loop {
            let mut h = String::new();
            if reader.read_line(&mut h).unwrap_or(0) == 0 {
                return;
            }
            let h = h.trim_end();
            if h.is_empty() {
                break;
            }
            if let Some((k, v)) = h.split_once(':') {
                let (k, v) = (k.trim().to_ascii_lowercase(), v.trim().to_string());
                if k == "content-length" {
                    len = v.parse().unwrap_or(0);
                }
                headers.push((k, v));
            }
        }
        let mut body = vec![0u8; len];
        if len > 0 && reader.read_exact(&mut body).is_err() {
            return;
        }
        let req = Seen {
            method,
            path,
            headers,
            body: String::from_utf8_lossy(&body).into_owned(),
        };
        seen.lock().unwrap().push(req.clone());
        let ok = match handler(&req) {
            Reply::Full { status, body } => {
                let head = format!(
                    "HTTP/1.1 {status} X\r\ncontent-type: application/json\r\ncontent-length: {}\r\n\r\n",
                    body.len()
                );
                out.write_all(head.as_bytes()).is_ok() && out.write_all(body.as_bytes()).is_ok()
            }
            Reply::Stream {
                content_type,
                pieces,
            } => {
                let head = format!(
                    "HTTP/1.1 200 OK\r\ncontent-type: {content_type}\r\ntransfer-encoding: chunked\r\n\r\n"
                );
                let mut ok = out.write_all(head.as_bytes()).is_ok();
                for (delay, piece) in pieces {
                    std::thread::sleep(delay);
                    let chunk = format!("{:x}\r\n{piece}\r\n", piece.len());
                    ok &= out.write_all(chunk.as_bytes()).is_ok() && out.flush().is_ok();
                }
                ok && out.write_all(b"0\r\n\r\n").is_ok()
            }
        };
        if !ok {
            return;
        }
    }
}

pub fn ms(n: u64) -> Duration {
    Duration::from_millis(n)
}

/// An Ollama look-alike with one model. Generation sends `tokens` pieces,
/// the first after `first_ms`, then one every `gap_ms`.
pub fn ollama(model: &'static str, tokens: usize, first_ms: u64, gap_ms: u64) -> Mock {
    Mock::start(move |r| match (r.method.as_str(), r.path.as_str()) {
        ("GET", "/api/tags") => Reply::Full {
            status: 200,
            body: format!(
                r#"{{"models":[{{"name":"{model}","model":"{model}","size":2019393189}}]}}"#
            ),
        },
        ("POST", "/api/generate") => {
            let v: serde_json::Value = serde_json::from_str(&r.body).unwrap();
            if v["model"] != model {
                return Reply::Full {
                    status: 404,
                    body: format!(
                        r#"{{"error":"model '{}' not found"}}"#,
                        v["model"].as_str().unwrap_or("")
                    ),
                };
            }
            let n = v["options"]["num_predict"]
                .as_u64()
                .unwrap_or(tokens as u64) as usize;
            let n = n.min(tokens);
            let mut pieces = Vec::new();
            for i in 0..n {
                let d = if i == 0 { ms(first_ms) } else { ms(gap_ms) };
                pieces.push((
                    d,
                    format!("{{\"model\":\"{model}\",\"response\":\"t{i} \",\"done\":false}}\n"),
                ));
            }
            // The server-side numbers: n tokens in n * 20 ms, 10 prompt tokens in 5 ms.
            pieces.push((
                ms(1),
                format!(
                    "{{\"model\":\"{model}\",\"response\":\"\",\"done\":true,\"done_reason\":\"length\",\
                     \"total_duration\":900000000,\"load_duration\":250000000,\
                     \"prompt_eval_count\":10,\"prompt_eval_duration\":5000000,\
                     \"eval_count\":{n},\"eval_duration\":{}}}\n",
                    n as u64 * 20_000_000
                ),
            ));
            Reply::Stream {
                content_type: "application/x-ndjson",
                pieces,
            }
        }
        _ => Reply::Full {
            status: 404,
            body: "404 page not found".into(),
        },
    })
}

#[derive(Clone, Copy, PartialEq)]
pub enum OpenAiFlavor {
    /// Sends usage with the last chunk.
    Usage,
    /// Sends llama.cpp-style timings with the last chunk.
    LlamaCpp,
    /// Sends neither: tokens have to be counted.
    Bare,
}

/// An OpenAI-compatible server (llama.cpp server, LM Studio).
pub fn openai(
    model: &'static str,
    tokens: usize,
    first_ms: u64,
    gap_ms: u64,
    flavor: OpenAiFlavor,
) -> Mock {
    Mock::start(move |r| match (r.method.as_str(), r.path.as_str()) {
        ("GET", "/v1/models") => Reply::Full {
            status: 200,
            body: format!(
                r#"{{"object":"list","data":[{{"id":"{model}","object":"model","owned_by":"me"}}]}}"#
            ),
        },
        ("POST", "/v1/chat/completions") => {
            let v: serde_json::Value = serde_json::from_str(&r.body).unwrap();
            let n = (v["max_tokens"].as_u64().unwrap_or(tokens as u64) as usize).min(tokens);
            let mut pieces = Vec::new();
            pieces.push((
                ms(first_ms / 2),
                format!("data: {{\"choices\":[{{\"index\":0,\"delta\":{{\"role\":\"assistant\"}}}}],\"model\":\"{model}\"}}\n\n"),
            ));
            for i in 0..n {
                let d = if i == 0 {
                    ms(first_ms - first_ms / 2)
                } else {
                    ms(gap_ms)
                };
                pieces.push((
                    d,
                    format!("data: {{\"choices\":[{{\"index\":0,\"delta\":{{\"content\":\"t{i} \"}}}}]}}\n\n"),
                ));
            }
            let last = match flavor {
                OpenAiFlavor::Usage => format!(
                    "data: {{\"choices\":[],\"usage\":{{\"prompt_tokens\":12,\"completion_tokens\":{n},\"total_tokens\":{}}}}}\n\n",
                    n + 12
                ),
                OpenAiFlavor::LlamaCpp => format!(
                    "data: {{\"choices\":[{{\"index\":0,\"delta\":{{}},\"finish_reason\":\"length\"}}],\
                     \"timings\":{{\"prompt_n\":12,\"prompt_ms\":10.0,\"prompt_per_second\":1200.0,\
                     \"predicted_n\":{n},\"predicted_ms\":400.0,\"predicted_per_second\":42.5}}}}\n\n"
                ),
                OpenAiFlavor::Bare => "data: {\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"length\"}]}\n\n".to_string(),
            };
            pieces.push((ms(1), last));
            pieces.push((ms(1), "data: [DONE]\n\n".to_string()));
            Reply::Stream {
                content_type: "text/event-stream",
                pieces,
            }
        }
        _ => Reply::Full {
            status: 404,
            body: r#"{"error":{"message":"not found","type":"not_found_error"}}"#.into(),
        },
    })
}

/// A local port with nothing listening on it.
pub fn closed_port_url() -> String {
    let l = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = l.local_addr().unwrap().port();
    drop(l);
    format!("http://127.0.0.1:{port}")
}
