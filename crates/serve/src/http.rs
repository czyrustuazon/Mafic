//! Minimal HTTP/1.1: one request per connection (`Connection: close`), Content-Length
//! bodies, and server-sent events written and flushed one event at a time.

use anyhow::{bail, Context, Result};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpStream;

const MAX_HEADER_BYTES: usize = 64 << 10;
const MAX_BODY_BYTES: usize = 64 << 20;

pub struct Request {
    pub method: String,
    /// Path without the query string.
    pub path: String,
    pub body: Vec<u8>,
}

pub fn read_request(stream: &TcpStream) -> Result<Request> {
    let mut r = BufReader::new(stream);
    let mut line = String::new();
    r.read_line(&mut line)?;
    let mut parts = line.split_whitespace();
    let (Some(method), Some(target)) = (parts.next(), parts.next()) else { bail!("bad request line {line:?}") };
    let (method, path) = (method.to_owned(), target.split('?').next().unwrap_or("").to_owned());
    let mut len = 0usize;
    let mut header_bytes = line.len();
    loop {
        line.clear();
        if r.read_line(&mut line)? == 0 {
            bail!("connection closed in headers");
        }
        header_bytes += line.len();
        if header_bytes > MAX_HEADER_BYTES {
            bail!("headers too large");
        }
        let l = line.trim_end();
        if l.is_empty() {
            break;
        }
        if let Some((k, v)) = l.split_once(':') {
            let k = k.trim().to_ascii_lowercase();
            if k == "content-length" {
                len = v.trim().parse().context("bad content-length")?;
            } else if k == "transfer-encoding" && !v.trim().eq_ignore_ascii_case("identity") {
                bail!("chunked request bodies are not supported");
            }
        }
    }
    if len > MAX_BODY_BYTES {
        bail!("body too large ({len} bytes)");
    }
    let mut body = vec![0u8; len];
    r.read_exact(&mut body)?;
    Ok(Request { method, path, body })
}

fn reason(status: u16) -> &'static str {
    match status {
        200 => "OK",
        204 => "No Content",
        400 => "Bad Request",
        404 => "Not Found",
        405 => "Method Not Allowed",
        500 => "Internal Server Error",
        503 => "Service Unavailable",
        _ => "",
    }
}

const COMMON: &str = "Connection: close\r\nAccess-Control-Allow-Origin: *\r\n\
                      Access-Control-Allow-Headers: *\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\n";

pub fn respond(mut stream: &TcpStream, status: u16, content_type: &str, body: &[u8]) -> std::io::Result<()> {
    write!(stream, "HTTP/1.1 {status} {}\r\n{COMMON}Content-Type: {content_type}\r\nContent-Length: {}\r\n\r\n", reason(status), body.len())?;
    stream.write_all(body)?;
    stream.flush()
}

pub fn respond_json(stream: &TcpStream, status: u16, v: &serde_json::Value) -> std::io::Result<()> {
    respond(stream, status, "application/json", v.to_string().as_bytes())
}

/// Start an event stream (the body runs until the connection closes).
pub fn start_events(mut stream: &TcpStream) -> std::io::Result<()> {
    write!(stream, "HTTP/1.1 200 OK\r\n{COMMON}Content-Type: text/event-stream\r\nCache-Control: no-cache\r\n\r\n")?;
    stream.flush()
}

pub fn event(mut stream: &TcpStream, data: &str) -> std::io::Result<()> {
    write!(stream, "data: {data}\n\n")?;
    stream.flush()
}
