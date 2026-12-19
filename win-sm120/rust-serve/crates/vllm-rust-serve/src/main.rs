//! Native Rust low-latency OpenAI/Anthropic HTTP/1.1 + SSE serving frontend
//! for `vllm-win-sm120` on Windows SM120a (RTX PRO 6000 / RTX 5080).
//!
//! Features:
//! - Persistent pooled HTTP/1.1 keep-alive transport with `TCP_NODELAY`
//! - Zero-copy streaming SSE chunk forwarding (no token-burst buffering)
//! - Live Rust `D3DKMT` WDDM Dedicated/Shared VRAM + GPU VA + NVML overclock
//!   telemetry at `GET /v1/rust/status`
//! - Optional integrated GPU engine supervisor (`--launch-python`, `--launch-script`)

use bytes::Bytes;
use http_body_util::{combinators::BoxBody, BodyExt, Empty, Full};
use hyper::body::Incoming;
use hyper::server::conn::http1;
use hyper::service::service_fn;
use hyper::{Method, Request, Response, StatusCode, Uri};
use hyper_util::client::legacy::connect::HttpConnector;
use hyper_util::client::legacy::Client;
use hyper_util::rt::{TokioExecutor, TokioIo};
use serde::Serialize;
use std::collections::VecDeque;
use std::net::SocketAddr;
use std::process::{Child, Command};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tokio::net::TcpListener;
use vllm_cuda_rt::{query_nvml_clocks, query_wddm_memory};

type RespBody = BoxBody<Bytes, hyper::Error>;

struct Metrics {
    started_at: Instant,
    total_requests: AtomicU64,
    active_requests: AtomicU64,
    total_errors: AtomicU64,
    recent_ttft_ms: Mutex<VecDeque<f64>>,
}

impl Metrics {
    fn new() -> Self {
        Self {
            started_at: Instant::now(),
            total_requests: AtomicU64::new(0),
            active_requests: AtomicU64::new(0),
            total_errors: AtomicU64::new(0),
            recent_ttft_ms: Mutex::new(VecDeque::with_capacity(256)),
        }
    }

    fn record_ttft(&self, ms: f64) {
        if let Ok(mut q) = self.recent_ttft_ms.lock() {
            if q.len() >= 256 {
                q.pop_front();
            }
            q.push_back(ms);
        }
    }

    fn ttft_stats(&self) -> (Option<f64>, Option<f64>, Option<f64>) {
        let Ok(q) = self.recent_ttft_ms.lock() else {
            return (None, None, None);
        };
        if q.is_empty() {
            return (None, None, None);
        }
        let last = q.back().copied();
        let mut v: Vec<f64> = q.iter().copied().collect();
        v.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let p50 = v.get(v.len() / 2).copied();
        let p95 = v.get(((v.len() as f64) * 0.95) as usize).or_else(|| v.last()).copied();
        (last, p50, p95)
    }
}

struct AppState {
    backend_host: String,
    backend_port: u16,
    gpu_index: i32,
    client: Client<HttpConnector, Incoming>,
    metrics: Metrics,
}

#[derive(Serialize)]
struct RustStatusResponse {
    server: &'static str,
    uptime_secs: f64,
    backend: String,
    total_requests: u64,
    active_requests: u64,
    total_errors: u64,
    ttft_ms_last: Option<f64>,
    ttft_ms_p50: Option<f64>,
    ttft_ms_p95: Option<f64>,
    wddm: WddmJson,
    nvml: NvmlJson,
}

#[derive(Serialize)]
struct WddmJson {
    status: i32,
    local_budget_gib: f64,
    local_usage_gib: f64,
    shared_sysmem_budget_gib: f64,
    shared_sysmem_usage_gib: f64,
    gpu_va_bits: u32,
}

#[derive(Serialize)]
struct NvmlJson {
    status: i32,
    graphics_mhz: u32,
    sm_mhz: u32,
    mem_mhz: u32,
    max_graphics_mhz: u32,
    max_mem_mhz: u32,
    pstate: u32,
    power_watts: f64,
    temp_c: u32,
    graphics_offset_mhz: i32,
    mem_offset_mhz: i32,
}

fn full_json(status: StatusCode, body: String) -> Response<RespBody> {
    Response::builder()
        .status(status)
        .header("content-type", "application/json")
        .header("x-served-by", "vllm-rust-serve")
        .body(Full::new(Bytes::from(body)).map_err(|never| match never {}).boxed())
        .unwrap()
}

fn empty_resp(status: StatusCode) -> Response<RespBody> {
    Response::builder()
        .status(status)
        .header("x-served-by", "vllm-rust-serve")
        .body(Empty::new().map_err(|never| match never {}).boxed())
        .unwrap()
}

struct ActiveGuard<'a>(&'a AtomicU64);

impl Drop for ActiveGuard<'_> {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::Relaxed);
    }
}

async fn handle_request(
    req: Request<Incoming>,
    state: Arc<AppState>,
) -> Result<Response<RespBody>, hyper::Error> {
    let path = req.uri().path();

    if req.method() == Method::GET && (path == "/v1/rust/status" || path == "/rust/status") {
        let w = query_wddm_memory(state.gpu_index);
        let n = query_nvml_clocks(state.gpu_index.max(0) as u32);
        let (last, p50, p95) = state.metrics.ttft_stats();
        let gib = (1024.0_f64).powi(3);
        let payload = RustStatusResponse {
            server: "vllm-rust-serve/0.1.0",
            uptime_secs: state.metrics.started_at.elapsed().as_secs_f64(),
            backend: format!("http://{}:{}", state.backend_host, state.backend_port),
            total_requests: state.metrics.total_requests.load(Ordering::Relaxed),
            active_requests: state.metrics.active_requests.load(Ordering::Relaxed),
            total_errors: state.metrics.total_errors.load(Ordering::Relaxed),
            ttft_ms_last: last,
            ttft_ms_p50: p50,
            ttft_ms_p95: p95,
            wddm: WddmJson {
                status: w.status,
                local_budget_gib: w.local_budget_bytes as f64 / gib,
                local_usage_gib: w.local_usage_bytes as f64 / gib,
                shared_sysmem_budget_gib: w.non_local_budget_bytes as f64 / gib,
                shared_sysmem_usage_gib: w.non_local_usage_bytes as f64 / gib,
                gpu_va_bits: w.gpu_va_bits,
            },
            nvml: NvmlJson {
                status: n.status,
                graphics_mhz: n.graphics_mhz,
                sm_mhz: n.sm_mhz,
                mem_mhz: n.mem_mhz,
                max_graphics_mhz: n.max_graphics_mhz,
                max_mem_mhz: n.max_mem_mhz,
                pstate: n.pstate,
                power_watts: n.power_mw as f64 / 1000.0,
                temp_c: n.temp_c,
                graphics_offset_mhz: n.graphics_offset_mhz,
                mem_offset_mhz: n.mem_offset_mhz,
            },
        };
        let json = serde_json::to_string_pretty(&payload).unwrap_or_else(|_| "{}".to_string());
        return Ok(full_json(StatusCode::OK, json));
    }

    let is_inference = path.starts_with("/v1/chat/completions")
        || path.starts_with("/v1/completions")
        || path.starts_with("/v1/messages")
        || path.starts_with("/v1/responses");

    let t0 = Instant::now();
    state.metrics.total_requests.fetch_add(1, Ordering::Relaxed);
    state.metrics.active_requests.fetch_add(1, Ordering::Relaxed);
    let _active_guard = ActiveGuard(&state.metrics.active_requests);

    let path_and_query = req
        .uri()
        .path_and_query()
        .map(|pq| pq.as_str())
        .unwrap_or("/");
    let uri_str = format!("http://{}:{}{}", state.backend_host, state.backend_port, path_and_query);
    let uri: Uri = match uri_str.parse() {
        Ok(u) => u,
        Err(_) => {
            state.metrics.total_errors.fetch_add(1, Ordering::Relaxed);
            return Ok(empty_resp(StatusCode::BAD_REQUEST));
        }
    };

    let (mut parts, body) = req.into_parts();
    parts.uri = uri;
    parts.headers.remove(hyper::header::HOST);
    let upstream_req = Request::from_parts(parts, body);

    let resp = match state.client.request(upstream_req).await {
        Ok(r) => r,
        Err(e) => {
            state.metrics.total_errors.fetch_add(1, Ordering::Relaxed);
            let msg = serde_json::json!({
                "error": {
                    "message": format!("Rust frontend backend error: {e}"),
                    "type": "backend_unavailable"
                }
            })
            .to_string();
            return Ok(full_json(StatusCode::BAD_GATEWAY, msg));
        }
    };

    if is_inference {
        state.metrics.record_ttft(t0.elapsed().as_secs_f64() * 1000.0);
    }

    let (mut resp_parts, resp_body) = resp.into_parts();
    resp_parts
        .headers
        .insert("x-served-by", hyper::header::HeaderValue::from_static("vllm-rust-serve"));
    Ok(Response::from_parts(resp_parts, resp_body.boxed()))
}

struct CliConfig {
    host: String,
    port: u16,
    backend_host: String,
    backend_port: u16,
    gpu_index: i32,
    launch_python: Option<String>,
    launch_script: Option<String>,
    extra_backend_args: Vec<String>,
}

fn parse_args() -> CliConfig {
    let mut cfg = CliConfig {
        host: "127.0.0.1".to_string(),
        port: 8105,
        backend_host: "127.0.0.1".to_string(),
        backend_port: 8106,
        gpu_index: 0,
        launch_python: None,
        launch_script: None,
        extra_backend_args: Vec::new(),
    };
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--host" => {
                if let Some(v) = args.next() {
                    cfg.host = v;
                }
            }
            "--port" => {
                if let Some(v) = args.next() {
                    cfg.port = v.parse().expect("invalid --port");
                }
            }
            "--backend-host" => {
                if let Some(v) = args.next() {
                    cfg.backend_host = v;
                }
            }
            "--backend-port" => {
                if let Some(v) = args.next() {
                    cfg.backend_port = v.parse().expect("invalid --backend-port");
                }
            }
            "--gpu" => {
                if let Some(v) = args.next() {
                    cfg.gpu_index = v.parse().expect("invalid --gpu");
                }
            }
            "--launch-python" => {
                cfg.launch_python = args.next();
            }
            "--launch-script" => {
                cfg.launch_script = args.next();
            }
            "--" => {
                cfg.extra_backend_args.extend(args);
                break;
            }
            other => {
                eprintln!("Unknown arg ignored: {other}");
            }
        }
    }
    cfg
}

struct ChildGuard(Option<Child>);

impl Drop for ChildGuard {
    fn drop(&mut self) {
        if let Some(mut c) = self.0.take() {
            let _ = c.kill();
            let _ = c.wait();
        }
    }
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    let cfg = parse_args();

    let _child_guard = if let (Some(py), Some(script)) = (&cfg.launch_python, &cfg.launch_script) {
        eprintln!(
            "[vllm-rust-serve] Launching GPU backend on {}:{} via {} {}",
            cfg.backend_host, cfg.backend_port, py, script
        );
        let mut cmd = Command::new(py);
        cmd.arg(script)
            .arg("--host")
            .arg(&cfg.backend_host)
            .arg("--port")
            .arg(cfg.backend_port.to_string())
            .args(&cfg.extra_backend_args);
        let child = cmd.spawn()?;
        ChildGuard(Some(child))
    } else {
        ChildGuard(None)
    };

    let mut connector = HttpConnector::new();
    connector.set_nodelay(true);
    connector.set_keepalive(Some(Duration::from_secs(60)));
    connector.set_connect_timeout(Some(Duration::from_secs(10)));

    let client: Client<HttpConnector, Incoming> = Client::builder(TokioExecutor::new())
        .pool_idle_timeout(Duration::from_secs(120))
        .pool_max_idle_per_host(32)
        .http1_title_case_headers(false)
        .build(connector);

    let state = Arc::new(AppState {
        backend_host: cfg.backend_host.clone(),
        backend_port: cfg.backend_port,
        gpu_index: cfg.gpu_index,
        client,
        metrics: Metrics::new(),
    });

    let addr: SocketAddr = format!("{}:{}", cfg.host, cfg.port).parse()?;
    let listener = TcpListener::bind(addr).await?;
    let nvml = query_nvml_clocks(cfg.gpu_index.max(0) as u32);
    let wddm = query_wddm_memory(cfg.gpu_index);
    let gib = (1024.0_f64).powi(3);
    eprintln!(
        "[vllm-rust-serve] Listening on http://{} -> backend http://{}:{} | GPU {}: {} MHz core ({:+} MHz), {} MHz mem ({:+} MHz), WDDM local={:.2}/{:.2} GiB, shared={:.3} GiB, VA={}b",
        addr,
        cfg.backend_host,
        cfg.backend_port,
        cfg.gpu_index,
        nvml.graphics_mhz,
        nvml.graphics_offset_mhz,
        nvml.mem_mhz,
        nvml.mem_offset_mhz,
        wddm.local_usage_bytes as f64 / gib,
        wddm.local_budget_bytes as f64 / gib,
        wddm.non_local_usage_bytes as f64 / gib,
        wddm.gpu_va_bits,
    );

    loop {
        let (stream, _) = listener.accept().await?;
        let _ = stream.set_nodelay(true);
        let io = TokioIo::new(stream);
        let st = Arc::clone(&state);
        tokio::spawn(async move {
            let svc = service_fn(move |req| handle_request(req, Arc::clone(&st)));
            if let Err(err) = http1::Builder::new()
                .keep_alive(true)
                .pipeline_flush(true)
                .serve_connection(io, svc)
                .await
            {
                let msg = err.to_string();
                if !msg.contains("connection closed") && !msg.contains("aborted") {
                    eprintln!("[vllm-rust-serve] connection error: {msg}");
                }
            }
        });
    }
}
