//! `fitcheck bench` against local mock servers that imitate Ollama and
//! OpenAI-compatible runtimes. No real runtime is involved.

mod common;

use common::{closed_port_url, ms, ollama, openai, Mock, OpenAiFlavor, Reply};
use fitcheck::bench::{self, Api, BenchError, Config, RateSource, TokenSource};
use std::process::Command;

fn cfg(url: &str) -> Config {
    Config {
        url: Some(url.to_string()),
        runs: 2,
        max_tokens: 16,
        ..Config::default()
    }
}

#[test]
fn ollama_uses_server_statistics_and_measures_first_token() {
    let mock = ollama("llama3.2:3b", 16, 120, 5);
    let mut c = cfg(&mock.url);
    c.model = Some("llama3.2:3b".into());
    let mut events = Vec::new();
    let r = bench::run(&c, |e| {
        events.push(match e {
            bench::Event::Connected { .. } => "connected",
            bench::Event::WarmupDone(_) => "warmup",
            bench::Event::RunDone { .. } => "run",
        })
    })
    .unwrap();
    assert_eq!(events, ["connected", "warmup", "run", "run"]);
    assert_eq!(r.api, Api::Ollama);
    assert_eq!(r.model, "llama3.2:3b");
    assert_eq!(r.runs.len(), 2);
    let run = &r.runs[0];
    assert_eq!(run.completion_tokens, 16);
    assert_eq!(run.token_source, TokenSource::Server);
    // eval_count 16 in 16 * 20 ms = 50 tokens/s, as the server reported.
    assert!((run.gen_tps - 50.0).abs() < 1e-6, "{}", run.gen_tps);
    assert_eq!(run.gen_tps_source, RateSource::Server);
    assert!((run.prompt_tps.unwrap() - 2000.0).abs() < 1e-6);
    assert!(run.ttft_ms >= 110.0, "ttft {}", run.ttft_ms);
    assert!(run.client_gen_tps.unwrap() > 0.0);
    // The warm-up reports the model load time.
    assert!((r.warmup.as_ref().unwrap().load_ms.unwrap() - 250.0).abs() < 1e-6);

    // The request asked for the right model and token count, streaming.
    let reqs = mock.requests();
    let gen: Vec<_> = reqs.iter().filter(|q| q.path == "/api/generate").collect();
    assert_eq!(gen.len(), 3);
    let body: serde_json::Value = serde_json::from_str(&gen[1].body).unwrap();
    assert_eq!(body["model"], "llama3.2:3b");
    assert_eq!(body["stream"], true);
    assert_eq!(body["options"]["num_predict"], 16);
}

#[test]
fn ollama_model_name_without_tag_means_latest() {
    let mock = ollama("phi4-mini:latest", 4, 5, 1);
    let mut c = cfg(&mock.url);
    c.model = Some("phi4-mini".into());
    c.warmup = false;
    let r = bench::run(&c, |_| {}).unwrap();
    assert_eq!(r.model, "phi4-mini:latest");
    assert!(r.warmup.is_none());
}

#[test]
fn openai_with_usage() {
    let mock = openai("local-model", 12, 80, 10, OpenAiFlavor::Usage);
    let r = bench::run(&cfg(&format!("{}/v1/", mock.url)), |_| {}).unwrap();
    assert_eq!(r.api, Api::Openai);
    // Only one model on the server: no --model needed.
    assert_eq!(r.model, "local-model");
    let run = &r.runs[0];
    assert_eq!(run.completion_tokens, 12);
    assert_eq!(run.token_source, TokenSource::Server);
    assert_eq!(run.prompt_tokens, Some(12));
    // No server timings: the rate is measured from the stream, 11 gaps of ~10 ms.
    assert_eq!(run.gen_tps_source, RateSource::Stream);
    assert!(run.gen_tps > 20.0 && run.gen_tps < 120.0, "{}", run.gen_tps);
    assert!(run.ttft_ms >= 70.0, "ttft {}", run.ttft_ms);
    let body: serde_json::Value = serde_json::from_str(
        &mock
            .requests()
            .iter()
            .rfind(|q| q.path == "/v1/chat/completions")
            .unwrap()
            .body,
    )
    .unwrap();
    assert_eq!(body["max_tokens"], 16);
    assert_eq!(body["stream"], true);
    assert_eq!(body["messages"][0]["role"], "user");
}

#[test]
fn llama_cpp_timings_are_preferred() {
    let mock = openai("qwen", 8, 20, 5, OpenAiFlavor::LlamaCpp);
    let mut c = cfg(&mock.url);
    c.api = Some(Api::Openai);
    let r = bench::run(&c, |_| {}).unwrap();
    let run = &r.runs[0];
    assert!((run.gen_tps - 42.5).abs() < 1e-9);
    assert_eq!(run.gen_tps_source, RateSource::Server);
    assert_eq!(run.prompt_tps, Some(1200.0));
    assert_eq!(run.completion_tokens, 8);
    assert_eq!(r.median_prompt_tps, Some(1200.0));
}

#[test]
fn bare_stream_counts_chunks() {
    let mock = openai("m", 6, 10, 15, OpenAiFlavor::Bare);
    let r = bench::run(&cfg(&mock.url), |_| {}).unwrap();
    let run = &r.runs[0];
    assert_eq!(run.completion_tokens, 6);
    assert_eq!(run.token_source, TokenSource::Chunks);
    assert_eq!(run.gen_tps_source, RateSource::Stream);
    // 5 gaps of ~15 ms: about 66 tokens/s; allow for a slow test machine.
    assert!(run.gen_tps > 10.0 && run.gen_tps < 80.0, "{}", run.gen_tps);
}

#[test]
fn missing_model_lists_what_is_there() {
    let mock = ollama("llama3.2:3b", 4, 1, 1);
    let mut c = cfg(&mock.url);
    c.model = Some("qwen3:8b".into());
    match bench::run(&c, |_| {}) {
        Err(BenchError::ModelNotFound { model, available }) => {
            assert_eq!(model, "qwen3:8b");
            assert_eq!(available, ["llama3.2:3b"]);
        }
        other => panic!("{other:?}"),
    }
}

#[test]
fn several_models_need_a_choice() {
    let mock = Mock::start(|r| match r.path.as_str() {
        "/api/tags" => Reply::Full {
            status: 200,
            body: r#"{"models":[{"name":"a:1b"},{"name":"b:2b"}]}"#.into(),
        },
        _ => Reply::Full {
            status: 404,
            body: String::new(),
        },
    });
    match bench::run(&cfg(&mock.url), |_| {}) {
        Err(BenchError::PickModel { available }) => assert_eq!(available, ["a:1b", "b:2b"]),
        other => panic!("{other:?}"),
    }
}

#[test]
fn server_errors_are_passed_on() {
    let mock = Mock::start(|r| match r.path.as_str() {
        "/v1/models" => Reply::Full {
            status: 200,
            body: r#"{"data":[{"id":"m"}]}"#.into(),
        },
        "/v1/chat/completions" => Reply::Full {
            status: 500,
            body: r#"{"error":{"message":"failed to allocate KV cache"}}"#.into(),
        },
        _ => Reply::Full {
            status: 404,
            body: String::new(),
        },
    });
    match bench::run(&cfg(&mock.url), |_| {}) {
        Err(BenchError::Http { status, message }) => {
            assert_eq!(status, 500);
            assert_eq!(message, "failed to allocate KV cache");
        }
        other => panic!("{other:?}"),
    }
}

#[test]
fn something_else_on_the_port_is_not_mistaken_for_a_runtime() {
    let mock = Mock::start(|_| Reply::Full {
        status: 200,
        body: "<html>hello</html>".into(),
    });
    assert!(matches!(
        bench::run(&cfg(&mock.url), |_| {}),
        Err(BenchError::NotRecognized { .. })
    ));
}

#[test]
fn unreachable_and_https() {
    let e = bench::run(&cfg(&closed_port_url()), |_| {}).unwrap_err();
    assert!(matches!(e, BenchError::Unreachable { .. }), "{e:?}");
    assert_eq!(
        bench::run(&cfg("https://127.0.0.1:1"), |_| {}).unwrap_err(),
        BenchError::Https
    );
}

#[test]
fn stream_that_breaks_off_without_text() {
    let mock = Mock::start(|r| match r.path.as_str() {
        "/api/tags" => Reply::Full {
            status: 200,
            body: r#"{"models":[{"name":"m"}]}"#.into(),
        },
        _ => Reply::Stream {
            content_type: "application/x-ndjson",
            pieces: vec![(ms(1), "{\"response\":\"\",\"done\":true}\n".into())],
        },
    });
    assert_eq!(
        bench::run(&cfg(&mock.url), |_| {}).unwrap_err(),
        BenchError::NoTokens
    );
}

// ------------------------------------------------------- through the binary

fn fitcheck() -> Command {
    let mut c = Command::new(env!("CARGO_BIN_EXE_fitcheck"));
    c.env("NO_COLOR", "1")
        .env("FITCHECK_LANG", "en")
        .env_remove("FITCHECK_API_KEY")
        .env("HTTP_PROXY", "http://127.0.0.1:9")
        .env("http_proxy", "http://127.0.0.1:9");
    c
}

#[test]
fn binary_prints_a_summary_and_ignores_proxy_settings() {
    let mock = ollama("llama3.2:3b", 10, 30, 2);
    let out = fitcheck()
        .args([
            "bench",
            "--url",
            &mock.url,
            "-m",
            "llama3.2:3b",
            "--runs",
            "2",
            "--max-tokens",
            "10",
        ])
        .output()
        .unwrap();
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(out.status.success(), "{out:?}");
    assert!(stdout.contains("Benchmarking llama3.2:3b at"), "{stdout}");
    assert!(stdout.contains("(Ollama API)"));
    assert!(
        stdout.contains("warm-up done, model load took 250 ms"),
        "{stdout}"
    );
    assert!(stdout.contains("run 2: 50.0 tokens/s"), "{stdout}");
    assert!(stdout.contains("Result, median of 2 runs"));
    assert!(
        stdout.contains("generation           50.0 tokens/s"),
        "{stdout}"
    );
    assert!(stdout.contains("statistics"), "{stdout}");
}

#[test]
fn binary_json_output_and_turkish_text() {
    let mock = openai("local-model", 5, 10, 2, OpenAiFlavor::LlamaCpp);
    let out = fitcheck()
        .args(["bench", "--url", &mock.url, "--runs", "1", "--json"])
        .output()
        .unwrap();
    assert!(out.status.success(), "{out:?}");
    let v: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(v["api"], "openai");
    assert_eq!(v["model"], "local-model");
    assert_eq!(v["median_gen_tps"], 42.5);
    assert_eq!(v["runs"].as_array().unwrap().len(), 1);
    // Progress went to stderr.
    assert!(String::from_utf8_lossy(&out.stderr).contains("Benchmarking"));

    let out = fitcheck()
        .args([
            "bench",
            "--url",
            &mock.url,
            "--runs",
            "1",
            "--lang",
            "tr",
            "--no-warmup",
        ])
        .output()
        .unwrap();
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(stdout.contains("local-model ölçülüyor"), "{stdout}");
    assert!(stdout.contains("42,5 token/sn"), "{stdout}");
}

#[test]
fn binary_exit_codes_for_failures() {
    let out = fitcheck()
        .args(["bench", "--url", &closed_port_url(), "-m", "x"])
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(1));
    assert!(String::from_utf8_lossy(&out.stderr).contains("could not reach"));

    let mock = ollama("llama3.2:3b", 4, 1, 1);
    let out = fitcheck()
        .args(["bench", "--url", &mock.url, "-m", "qwen3:8b"])
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(1));
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(
        err.contains("model \"qwen3:8b\" is not on the server"),
        "{err}"
    );
    assert!(err.contains("available: llama3.2:3b"), "{err}");
    assert!(err.contains("ollama pull qwen3:8b"), "{err}");

    let out = fitcheck()
        .args(["bench", "--url", &mock.url, "--runs", "0"])
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(2));
}
